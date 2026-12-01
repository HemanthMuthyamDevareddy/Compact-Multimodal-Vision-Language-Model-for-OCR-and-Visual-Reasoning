"""
PyTorch IterableDataset Classes (Streaming from Hugging Face)

Provides streaming dataset classes for all three training stages to prevent 
disk overflow and allow instant training:
  Stage 1: liuhaotian/LLaVA-Pretrain
  Stage 2: liuhaotian/LLaVA-Instruct-150K
  Stage 3: nielsr/docvqa_12000_examples
"""

import logging
import random
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.data import IterableDataset
from PIL import Image

from model.tiling import dynamic_tile

try:
    from datasets import load_dataset
except ImportError:
    raise ImportError("Please install datasets: `pip install datasets`")

logger = logging.getLogger(__name__)

def _get_subset_data_files(dataset_repo: str, max_samples: int) -> Optional[List[str]]:
    """Helper to avoid downloading entire datasets when we only need a small subset."""
    try:
        from huggingface_hub import HfFileSystem
        fs = HfFileSystem()
        
        # Look for parquet files in the repo
        files = fs.glob(f"datasets/{dataset_repo}/**/*.parquet")
        if not files:
            return None
            
        # Estimate: approx 8000 samples per parquet file on average
        num_files_needed = max(1, (max_samples // 8000) + 1)
        
        # Take the first N files and format them as relative paths
        prefix = f"datasets/{dataset_repo}/"
        subset_files = [f.replace(prefix, "") for f in files[:num_files_needed]]
        return subset_files
    except Exception as e:
        logger.warning(f"Could not calculate subset data files: {e}")
        return None


def extract_pil_image(item: Dict) -> Optional[Image.Image]:
    """Extract a valid RGB PIL Image from various dataset schemas."""
    image = item.get("image")
    if image is None and "images" in item and item["images"]:
        image = item["images"][0]
    if image is None:
        return None
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, dict):
        if "bytes" in image and image["bytes"]:
            import io
            try:
                return Image.open(io.BytesIO(image["bytes"])).convert("RGB")
            except Exception:
                pass
        if "path" in image and image["path"]:
            try:
                return Image.open(image["path"]).convert("RGB")
            except Exception:
                pass
    if isinstance(image, (bytes, bytearray)):
        import io
        try:
            return Image.open(io.BytesIO(image)).convert("RGB")
        except Exception:
            pass
    if isinstance(image, str):
        try:
            return Image.open(image).convert("RGB")
        except Exception:
            pass
    return None


def extract_qa_or_conversations(item: Dict) -> Tuple[str, str]:
    """Extract prompt (question) and response (answer) from various dataset formats."""
    # 1. The Cauldron format: texts = [{"user": "...", "assistant": "..."}]
    if "texts" in item and isinstance(item["texts"], list):
        user_parts = []
        asst_parts = []
        for turn in item["texts"]:
            if isinstance(turn, dict):
                if "user" in turn:
                    user_parts.append(str(turn["user"]))
                if "assistant" in turn:
                    asst_parts.append(str(turn["assistant"]))
        return "\n".join(user_parts), "\n".join(asst_parts)

    # 2. Standard conversations: [{"from": "human"/"gpt", "value": "..."}]
    conversations = item.get("conversations") or item.get("conversation")
    if isinstance(conversations, str):
        import json
        try:
            conversations = json.loads(conversations)
        except Exception:
            conversations = []
    if isinstance(conversations, list) and len(conversations) > 0:
        user_parts = []
        asst_parts = []
        for conv in conversations:
            if isinstance(conv, dict):
                role = conv.get("from", conv.get("role", "")).lower()
                text = conv.get("value", conv.get("content", ""))
                if role in ("human", "user"):
                    user_parts.append(str(text))
                elif role in ("gpt", "assistant"):
                    asst_parts.append(str(text))
        return "\n".join(user_parts), "\n".join(asst_parts)

    # 3. Direct question / query and answer / answers (DocVQA, ChartQA, PixMo-Docs)
    question = item.get("question") or item.get("query") or ""
    answers = item.get("answers") or item.get("answer") or item.get("label") or ""
    if isinstance(answers, list) and answers:
        answer = str(answers[0])
    else:
        answer = str(answers) if answers else ""

    if question or answer:
        return str(question), answer

    # 4. Fallback caption / text
    caption = item.get("caption") or item.get("text") or ""
    return "", str(caption)


def format_and_tokenize_pair(
    tokenizer: Any,
    user_prompt: str,
    assistant_response: str,
    max_length: int = 2048,
) -> Dict[str, torch.Tensor]:
    """
    Wrap (user_prompt, assistant_response) in Qwen ChatML format when supported by the
    tokenizer and mask all prompt tokens with -100 so loss applies only to assistant tokens.
    """
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    if "<|im_start|>" in vocab and "<|im_end|>" in vocab:
        prompt_text = f"<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"
        full_text = f"{prompt_text}{assistant_response}<|im_end|>"
    else:
        prompt_text = f"{user_prompt}\n"
        full_text = f"{prompt_text}{assistant_response}"

    tokens = tokenizer(
        full_text, return_tensors="pt", padding=False, truncation=True, max_length=max_length,
    )
    input_ids = tokens["input_ids"].squeeze(0)
    attention_mask = tokens["attention_mask"].squeeze(0)

    prompt_tokens = tokenizer(prompt_text, return_tensors="pt", padding=False)
    prompt_len = min(prompt_tokens["input_ids"].shape[1], input_ids.shape[0])
    labels = input_ids.clone()
    labels[:prompt_len] = -100

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


# =============================================================================
# Stage 1: Alignment Dataset
# =============================================================================

class AlignmentDataset(IterableDataset):
    """
    Stage 1 dataset: simple image-caption pairs for vision-language alignment.
    Streams from Hugging Face (e.g., FreedomIntelligence/ALLaVA-4V).
    """

    def __init__(
        self,
        dataset_repo: str,
        tokenizer: Any,
        image_token: str = "<image>",
        streaming: bool = True,
        max_samples: Optional[int] = None,
        config_name: Optional[str] = None,
        split_name: str = "train",
    ):
        self.tokenizer = tokenizer
        self.image_token = image_token
        
        data_files = None
        if max_samples and not streaming:
            data_files = _get_subset_data_files(dataset_repo, max_samples)
            if data_files:
                logger.info(f"Targeting {len(data_files)} specific files to avoid full download.")
        
        split = f"{split_name}[:{max_samples}]" if max_samples and not streaming else split_name
        logger.info(f"Loading dataset: {dataset_repo} (split={split}, streaming={streaming})")
        dataset = load_dataset(
            dataset_repo, 
            name=config_name,
            split=split, 
            streaming=streaming, 
            data_files=data_files,
            verification_mode="no_checks"
        )
        
        if streaming and max_samples:
            dataset = dataset.take(max_samples)
        
        import torch.distributed as dist
        if dist.is_initialized():
            rank = dist.get_rank()
            world_size = dist.get_world_size()
            if streaming:
                from datasets.distributed import split_dataset_by_node
                dataset = split_dataset_by_node(dataset, rank=rank, world_size=world_size)
            else:
                dataset = dataset.shard(num_shards=world_size, index=rank)
        if streaming:
            dataset = dataset.shuffle(seed=42, buffer_size=1000)
        else:
            dataset = dataset.shuffle(seed=42)
        self.dataset = dataset

    def _extract_caption(self, item: Dict) -> Optional[str]:
        """Extract caption text from conversation or text field."""
        conversations = item.get("conversations", [])
        if isinstance(conversations, str):
            import json
            try:
                conversations = json.loads(conversations)
            except json.JSONDecodeError:
                conversations = []
        for conv in conversations:
            if isinstance(conv, dict) and conv.get("from") in ("gpt", "assistant"):
                return conv.get("value", "")
        return item.get("caption", item.get("text", ""))

    def __iter__(self):
        import itertools
        dataset_iter = iter(self.dataset)
        
        try:
            from accelerate import PartialState
            state = PartialState()
            if state.num_processes > 1:
                dataset_iter = itertools.islice(dataset_iter, state.process_index, None, state.num_processes)
        except ImportError:
            pass

        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            dataset_iter = itertools.islice(dataset_iter, worker_info.id, None, worker_info.num_workers)

        for item in dataset_iter:
            caption = self._extract_caption(item)
            if not caption:
                _, caption = extract_qa_or_conversations(item)
            if not caption or len(caption.split()) < 3:
                continue

            image = extract_pil_image(item)
            if image is None:
                continue
                
            w, h = image.size
            if w < 32 or h < 32:
                continue

            user_prompt = f"{self.image_token}\nDescribe this image accurately."
            tok = format_and_tokenize_pair(self.tokenizer, user_prompt, caption)
            yield {"image": image, **tok}


# =============================================================================
# Stage 2: Instruction Tuning Dataset
# =============================================================================

class InstructionDataset(IterableDataset):
    """
    Stage 2 dataset: multi-turn instruction tuning.
    Streams from Hugging Face (e.g., liuhaotian/LLaVA-Instruct-150K).
    """

    def __init__(
        self,
        dataset_repo: str,
        tokenizer: Any,
        image_token: str = "<image>",
        streaming: bool = True,
        max_samples: Optional[int] = None,
        config_name: Optional[str] = None,
        split_name: str = "train",
    ):
        self.tokenizer = tokenizer
        self.image_token = image_token
        
        data_files = None
        if max_samples and not streaming:
            data_files = _get_subset_data_files(dataset_repo, max_samples)
            if data_files:
                logger.info(f"Targeting {len(data_files)} specific files to avoid full download.")
        
        split = f"{split_name}[:{max_samples}]" if max_samples and not streaming else split_name
        logger.info(f"Loading dataset: {dataset_repo} (split={split}, streaming={streaming})")
        dataset = load_dataset(
            dataset_repo, 
            name=config_name,
            split=split, 
            streaming=streaming, 
            data_files=data_files,
            verification_mode="no_checks"
        )
        
        if streaming and max_samples:
            dataset = dataset.take(max_samples)
        
        import torch.distributed as dist
        if dist.is_initialized():
            rank = dist.get_rank()
            world_size = dist.get_world_size()
            if streaming:
                from datasets.distributed import split_dataset_by_node
                dataset = split_dataset_by_node(dataset, rank=rank, world_size=world_size)
            else:
                dataset = dataset.shard(num_shards=world_size, index=rank)
        if streaming:
            dataset = dataset.shuffle(seed=42, buffer_size=1000)
        else:
            dataset = dataset.shuffle(seed=42)
        self.dataset = dataset

    def _format_conversations(self, conversations: List[Dict]) -> Tuple[str, str]:
        prompt_parts = []
        response_parts = []

        for conv in conversations:
            role = conv.get("from", conv.get("role", ""))
            text = conv.get("value", conv.get("content", ""))

            if role in ("human", "user"):
                prompt_parts.append(text)
            elif role in ("gpt", "assistant"):
                response_parts.append(text)

        return "\n".join(prompt_parts), "\n".join(response_parts)

    def __iter__(self):
        import itertools
        dataset_iter = iter(self.dataset)
        
        try:
            from accelerate import PartialState
            state = PartialState()
            if state.num_processes > 1:
                dataset_iter = itertools.islice(dataset_iter, state.process_index, None, state.num_processes)
        except ImportError:
            pass

        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            dataset_iter = itertools.islice(dataset_iter, worker_info.id, None, worker_info.num_workers)

        for item in dataset_iter:
            image = extract_pil_image(item)
            if image is None:
                continue

            prompt, response = extract_qa_or_conversations(item)
            if not prompt and not response:
                continue

            if self.image_token not in prompt:
                prompt = f"{self.image_token}\n{prompt}".strip()

            tok = format_and_tokenize_pair(self.tokenizer, prompt, response)
            yield {"image": image, **tok}


# =============================================================================
# Stage 3: OCR / Document QA Dataset
# =============================================================================

class OCRDocumentDataset(IterableDataset):
    """
    Stage 3 dataset: OCR and document understanding QA.
    Supports The Cauldron, DocVQA, ChartQA, and PixMo-Docs formats.
    """

    def __init__(
        self,
        dataset_repo: str,
        tokenizer: Any,
        image_token: str = "<image>",
        streaming: bool = True,
        max_samples: Optional[int] = None,
        config_name: Optional[str] = None,
        split_name: str = "train",
    ):
        self.tokenizer = tokenizer
        self.image_token = image_token
        
        data_files = None
        if max_samples and not streaming:
            data_files = _get_subset_data_files(dataset_repo, max_samples)
            if data_files:
                logger.info(f"Targeting {len(data_files)} specific files to avoid full download.")
        
        split = f"{split_name}[:{max_samples}]" if max_samples and not streaming else split_name
        logger.info(f"Loading dataset: {dataset_repo} (config={config_name}, split={split}, streaming={streaming})")
        
        load_kwargs = {
            "split": split,
            "streaming": streaming,
            "verification_mode": "no_checks",
        }
        if data_files:
            load_kwargs["data_files"] = data_files

        if config_name:
            dataset = load_dataset(dataset_repo, config_name, **load_kwargs)
        else:
            dataset = load_dataset(dataset_repo, **load_kwargs)
        
        if streaming and max_samples:
            dataset = dataset.take(max_samples)
        
        import torch.distributed as dist
        if dist.is_initialized():
            rank = dist.get_rank()
            world_size = dist.get_world_size()
            if streaming:
                from datasets.distributed import split_dataset_by_node
                dataset = split_dataset_by_node(dataset, rank=rank, world_size=world_size)
            else:
                dataset = dataset.shard(num_shards=world_size, index=rank)
        if streaming:
            dataset = dataset.shuffle(seed=42, buffer_size=1000)
        else:
            dataset = dataset.shuffle(seed=42)
        self.dataset = dataset

    def __iter__(self):
        import itertools
        dataset_iter = iter(self.dataset)
        
        try:
            from accelerate import PartialState
            state = PartialState()
            if state.num_processes > 1:
                dataset_iter = itertools.islice(dataset_iter, state.process_index, None, state.num_processes)
        except ImportError:
            pass

        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            dataset_iter = itertools.islice(dataset_iter, worker_info.id, None, worker_info.num_workers)

        for item in dataset_iter:
            image = extract_pil_image(item)
            if image is None:
                continue

            question, answer = extract_qa_or_conversations(item)
            if not answer:
                continue

            if question:
                prompt = f"{self.image_token}\nQuestion: {question}\nInstruction: Reason briefly and state your final answer at the end as 'Final Answer: [answer]'."
            else:
                prompt = f"{self.image_token}\nDescribe this image accurately."

            tok = format_and_tokenize_pair(self.tokenizer, prompt, answer)
            yield {"image": image, **tok}


class SyntheticMultimodalDataset(IterableDataset):
    """
    Synthetic dataset for fast 15-second end-to-end smoke testing.
    Generates dummy images and tokenized QA pairs to verify the full
    VLM forward and backward passes on the local GPU without network downloads.
    """
    def __init__(self, tokenizer: Any, image_token: str = "<image>", num_samples: int = 6):
        self.tokenizer = tokenizer
        self.image_token = image_token
        self.num_samples = num_samples

    def __iter__(self):
        for i in range(self.num_samples):
            color = ((i * 50) % 255, (i * 80) % 255, (i * 110) % 255)
            img = Image.new("RGB", (448, 448), color=color)

            prompt = f"{self.image_token}\nQuestion: What color is this test square?\nAnswer:"
            answer = f" This is a synthetic test square with RGB color {color}."
            full_text = f"{prompt}{answer}"

            tokens = self.tokenizer(
                full_text, return_tensors="pt", padding=False, truncation=True, max_length=512,
            )
            input_ids = tokens["input_ids"].squeeze(0)
            attention_mask = tokens["attention_mask"].squeeze(0)

            prompt_tokens = self.tokenizer(prompt, return_tensors="pt", padding=False)
            prompt_len = prompt_tokens["input_ids"].shape[1]
            labels = input_ids.clone()
            labels[:prompt_len] = -100

            yield {
                "image": img,
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
            }


class MixedDataset(IterableDataset):
    """
    A wrapper dataset that takes a list of dataset instances (which all yield
    the same dictionary format) and randomly samples from them to create a
    mixed training stream.
    """
    def __init__(self, datasets: List[IterableDataset]):
        super().__init__()
        self.datasets = datasets

    def __iter__(self):
        # Create an iterator for each dataset
        iterators = [iter(dataset) for dataset in self.datasets]
        
        while iterators:
            # Randomly pick an active iterator
            idx = random.randint(0, len(iterators) - 1)
            it = iterators[idx]
            
            try:
                yield next(it)
            except StopIteration:
                # If this dataset is exhausted, remove its iterator
                iterators.pop(idx)


# =============================================================================
# Collation
# =============================================================================

def get_vlm_collate_fn(
    max_tiles: int = 8,
    tile_size: int = 448,
    min_grid_dim: int = 1,
    max_grid_dim: int = 4,
):
    def vlm_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        max_len = max(item["input_ids"].shape[0] for item in batch)

        input_ids_list = []
        attention_mask_list = []
        labels_list = []
        images_data = []

        for item in batch:
            seq_len = item["input_ids"].shape[0]
            pad_len = max_len - seq_len

            input_ids = torch.nn.functional.pad(item["input_ids"], (0, pad_len), value=0)
            attention_mask = torch.nn.functional.pad(item["attention_mask"], (0, pad_len), value=0)
            labels = torch.nn.functional.pad(item["labels"], (0, pad_len), value=-100)

            input_ids_list.append(input_ids)
            attention_mask_list.append(attention_mask)
            labels_list.append(labels)
            
            images_data.append(dynamic_tile(
                item["image"],
                max_tiles=max_tiles,
                tile_size=tile_size,
                min_grid_dim=min_grid_dim,
                max_grid_dim=max_grid_dim,
            ))

        return {
            "images_data": images_data,
            "input_ids": torch.stack(input_ids_list),
            "attention_mask": torch.stack(attention_mask_list),
            "labels": torch.stack(labels_list),
        }
    return vlm_collate_fn
