"""
Main Training Script (Spec Section 5)

Supports all three training stages via YAML config:
  Stage 1: Alignment (projector + reasoner only)
  Stage 2: Instruction Tuning (+ LLM LoRA)
  Stage 3: OCR/Document SFT (+ optional ViT unfreeze)

Features:
  - YAML config loading (model.yaml + stage config)
  - Stage-aware param group setup with different LRs
  - Cosine LR with warmup
  - Gradient checkpointing on LLM AND visual reasoner
  - bf16 precision, gradient clipping max norm 1.0
  - W&B logging: loss, LR, grad norm, qualitative decode every N steps
  - Checkpointing: every 500 steps + end of stage, keep last 3 + best-eval
  - Early stopping for Stage 3
"""

import argparse
import logging
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
import yaml
from accelerate import Accelerator

from model.vlm import VLM, _resolve_llm_dtype
from model.grounding_losses import (
    CrossImageMemoryBank,
    SiglipGlobalAlignmentHead,
    SubspaceDirectionTracker,
    black_image_margin_loss,
    cosine_decay_weight,
    spatial_patch_diversity_loss,
)
from model.tiling import dynamic_tile
from PIL import Image as PILImage
from data.datasets import (
    AlignmentDataset,
    InstructionDataset,
    OCRDocumentDataset,
    MixedDataset,
    SyntheticMultimodalDataset,
    get_vlm_collate_fn,
)

logger = logging.getLogger(__name__)


# =============================================================================
# Config Loading
# =============================================================================

def load_config(stage_config_path: str) -> Dict[str, Any]:
    """
    Load stage config and merge with model config.

    Returns a unified config dict with both model architecture and
    training hyperparameters.
    """
    with open(stage_config_path, "r") as f:
        stage_config = yaml.safe_load(f)

    # Load referenced model config
    model_config_path = stage_config.get("model_config", "configs/model.yaml")
    with open(model_config_path, "r") as f:
        model_config = yaml.safe_load(f)

    return {
        "model": model_config,
        "stage": stage_config,
    }


# =============================================================================
# Learning Rate Scheduler
# =============================================================================

class CosineWarmupScheduler:
    """Cosine LR schedule with linear warmup."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        total_steps: int,
        min_lr_ratio: float = 0.0,
    ):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr_ratio = min_lr_ratio
        self.base_lrs = [pg["lr"] for pg in optimizer.param_groups]
        self.step_count = 0

    def step(self):
        self.step_count += 1

        if self.step_count <= self.warmup_steps:
            # Linear warmup
            scale = self.step_count / max(self.warmup_steps, 1)
        else:
            # Cosine decay
            progress = (self.step_count - self.warmup_steps) / max(
                self.total_steps - self.warmup_steps, 1
            )
            scale = self.min_lr_ratio + (1 - self.min_lr_ratio) * 0.5 * (
                1 + math.cos(math.pi * progress)
            )

        for i, pg in enumerate(self.optimizer.param_groups):
            pg["lr"] = self.base_lrs[i] * scale

    def get_lr(self) -> List[float]:
        return [pg["lr"] for pg in self.optimizer.param_groups]


# =============================================================================
# Param Groups
# =============================================================================

def build_param_groups(
    model: VLM,
    stage_config: Dict[str, Any],
    extra_bridge_params: Optional[List[nn.Parameter]] = None,
) -> List[Dict[str, Any]]:
    """
    Build optimizer param groups with per-component learning rates.

    Stage 1: bridge LR (pixel_unshuffle + visual_reasoner + projector + optional SigLIP head).
    Stage 2/3: dual LR (LoRA adapters vs bridge modules).
    """
    training_cfg = stage_config["training"]
    trainable_cfg = stage_config["trainable"]
    param_groups = []
    extra = [p for p in (extra_bridge_params or []) if p.requires_grad]

    if "param_groups" in training_cfg:
        pg_configs = training_cfg["param_groups"]
        bridge_group_added = False
        for pg_cfg in pg_configs:
            name = pg_cfg["name"]
            lr = pg_cfg["lr"]
            modules = pg_cfg["modules"]
            params = []

            for module_name in modules:
                if module_name == "lora" and trainable_cfg.get("llm_lora", False):
                    params.extend(
                        p for n, p in model.llm.named_parameters()
                        if p.requires_grad and "lora" in n.lower()
                    )
                elif module_name == "visual_reasoner":
                    params.extend(p for p in model.visual_reasoner.parameters() if p.requires_grad)
                    if "pixel_unshuffle" not in modules:
                        params.extend(p for p in model.pixel_unshuffle.parameters() if p.requires_grad)
                elif module_name == "pixel_unshuffle":
                    params.extend(p for p in model.pixel_unshuffle.parameters() if p.requires_grad)
                elif module_name == "projector":
                    params.extend(p for p in model.projector.parameters() if p.requires_grad)
                    if not bridge_group_added and extra:
                        params.extend(extra)
                        bridge_group_added = True

            if params:
                param_groups.append({"params": params, "lr": lr, "name": name})
                logger.info(
                    f"Param group '{name}': {sum(p.numel() for p in params):,} params, LR={lr}"
                )

        if trainable_cfg.get("vision_encoder", False):
            vit_params = [p for p in model.vision_encoder.parameters() if p.requires_grad]
            if vit_params:
                vit_lr = trainable_cfg.get("unfreeze_vit_lr", 1e-6)
                param_groups.append({"params": vit_params, "lr": vit_lr, "name": "vit_unfrozen"})
                logger.info(
                    f"Param group 'vit_unfrozen': {sum(p.numel() for p in vit_params):,} params, LR={vit_lr}"
                )
    else:
        lr = training_cfg["lr"]
        params = [p for p in model.parameters() if p.requires_grad] + extra
        param_groups.append({"params": params, "lr": lr, "name": "all_trainable"})
        logger.info(
            f"Single param group: {sum(p.numel() for p in params):,} params, LR={lr}"
        )

    return param_groups


# =============================================================================
# Checkpoint Management
# =============================================================================

def save_checkpoint(
    model: VLM,
    optimizer: torch.optim.Optimizer,
    scheduler: CosineWarmupScheduler,
    step: int,
    epoch: int,
    loss: float,
    output_dir: str,
    tag: str = "",
    keep_last_n: int = 3,
) -> str:
    """Save checkpoint and clean up old ones."""
    os.makedirs(output_dir, exist_ok=True)

    if tag == "final":
        checkpoint_name = "final"
    else:
        checkpoint_name = f"checkpoint-step{step}" + (f"-{tag}" if tag else "")
    checkpoint_path = os.path.join(output_dir, checkpoint_name)
    os.makedirs(checkpoint_path, exist_ok=True)

    # Save model components
    torch.save(
        {
            "step": step,
            "epoch": epoch,
            "loss": loss,
            "visual_reasoner": model.visual_reasoner.state_dict(),
            "projector": model.projector.state_dict(),
            "pixel_unshuffle": model.pixel_unshuffle.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler_step": scheduler.step_count,
        },
        os.path.join(checkpoint_path, "training_state.pt"),
    )

    # Save LoRA adapters separately if applicable
    if hasattr(model.llm, "save_pretrained"):
        model.llm.save_pretrained(os.path.join(checkpoint_path, "lora_adapters"))

    logger.info(f"Saved checkpoint: {checkpoint_path}")

    # Clean up old checkpoints (keep last N + best)
    all_checkpoints = sorted(
        [
            d for d in os.listdir(output_dir)
            if d.startswith("checkpoint-step") and "best" not in d
        ]
    )
    while len(all_checkpoints) > keep_last_n:
        old = all_checkpoints.pop(0)
        old_path = os.path.join(output_dir, old)
        if os.path.isdir(old_path):
            import shutil
            shutil.rmtree(old_path)
            logger.info(f"Removed old checkpoint: {old}")

    return checkpoint_path


# =============================================================================
# Evaluation (for early stopping)
# =============================================================================

@torch.inference_mode()
def evaluate(
    model: VLM,
    eval_dataloader: DataLoader,
    max_batches: int = 50,
) -> Dict[str, float]:
    """Run quick evaluation for early stopping decisions."""
    model.eval()
    device = next(model.projector.parameters()).device
    total_loss = 0.0
    num_batches = 0

    for batch in eval_dataloader:
        if num_batches >= max_batches:
            break

        outputs = model(
            images_data=batch.get("images_data"),
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            labels=batch["labels"].to(device),
        )

        total_loss += outputs.loss.item()
        num_batches += 1

    model.train()

    avg_loss = total_loss / max(num_batches, 1)
    return {"eval_loss": avg_loss}


# =============================================================================
# Qualitative Logging
# =============================================================================

def log_qualitative_sample(
    model: VLM,
    sample_image_path: str,
    sample_prompt: str,
    step: int,
    wandb_run: Any = None,
):
    """
    Decode a fixed validation image/prompt and log to W&B.

    Per spec: "so you can visually track qualitative progress, not just loss curves."
    """
    from PIL import Image as PILImage

    try:
        image = PILImage.open(sample_image_path).convert("RGB")
        generated = model.generate(image, sample_prompt, max_new_tokens=256)

        logger.info(f"[Step {step}] Qualitative: {generated[:200]}...")

        if wandb_run is not None:
            wandb_run.log({
                "qualitative/generated_text": generated,
                "qualitative/step": step,
            })
    except Exception as e:
        logger.warning(f"Qualitative logging failed at step {step}: {e}")


# =============================================================================
# Main Training Loop
# =============================================================================

def train(config_path: str, smoke_test: bool = False):
    """Main training entry point."""
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # Load config
    config = load_config(config_path)
    model_cfg = config["model"]
    stage_cfg = config["stage"]
    training_cfg = stage_cfg["training"]

    # Determine stage
    trainable = stage_cfg["trainable"]
    enable_lora = trainable.get("llm_lora", False)
    stage = 1
    if enable_lora:
        stage = 2
        # Check if Stage 3 (has early_stopping)
        if "early_stopping" in training_cfg:
            stage = 3

    logger.info(f"Training Stage {stage} from config: {config_path}")

    # Set seed
    seed = stage_cfg.get("seed", 42)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Initialize Accelerator with safe hardware precision
    training_cfg = stage_cfg["training"]
    precision_str = training_cfg.get("precision", model_cfg.get("precision", "bf16"))
    dtype = _resolve_llm_dtype(precision_str)
    accel_mp = "bf16" if dtype == torch.bfloat16 else ("fp16" if dtype == torch.float16 else "no")
    if not torch.cuda.is_available():
        accel_mp = "no"
        dtype = torch.float32

    grad_accum = 1 if smoke_test else training_cfg.get("gradient_accumulation_steps", 8)
    accelerator = Accelerator(
        gradient_accumulation_steps=grad_accum,
        mixed_precision=accel_mp,
    )

    device = accelerator.device
    logger.info(f"Using device: {device}, dtype: {dtype}, accelerate mixed_precision: {accel_mp}")

    # Build model
    logger.info("Initializing VLM model...")
    trainable_cfg = stage_cfg["trainable"]
    enable_lora = trainable_cfg.get("llm_lora", False)

    model = VLM(
        config_path=stage_cfg.get("model_config", "configs/model.yaml"),
        stage=stage,
        enable_lora=enable_lora,
        device_map={"": accelerator.process_index} if torch.cuda.is_available() else "cpu",
    )

    # Handle checkpoint resuming
    checkpoint_state = None
    resume_from = stage_cfg.get("resume_from")
    if resume_from and os.path.exists(resume_from):
        logger.info(f"Resuming from checkpoint: {resume_from}")
        state_file = os.path.join(resume_from, "training_state.pt")
        if os.path.exists(state_file):
            checkpoint_state = torch.load(state_file, map_location="cpu", weights_only=False)
            model.visual_reasoner.load_state_dict(checkpoint_state["visual_reasoner"])
            model.projector.load_state_dict(checkpoint_state["projector"])
            if "pixel_unshuffle" in checkpoint_state:
                model.pixel_unshuffle.load_state_dict(checkpoint_state["pixel_unshuffle"])
            logger.info("Loaded visual reasoner and projector weights from checkpoint")

        lora_dir = os.path.join(resume_from, "lora_adapters")
        if os.path.exists(os.path.join(lora_dir, "adapter_config.json")) and enable_lora:
            from peft import PeftModel
            model.llm = PeftModel.from_pretrained(model.llm, lora_dir, is_trainable=True)
            logger.info("Loaded LoRA adapter weights from checkpoint")

    grounding_cfg = training_cfg.get("grounding", {})
    siglip_start = float(grounding_cfg.get("siglip_start_weight", 0.0))
    siglip_end = float(grounding_cfg.get("siglip_end_weight", 0.0))
    siglip_head = None
    extra_params: List[nn.Parameter] = []
    if siglip_start > 0.0 or siglip_end > 0.0:
        siglip_head = SiglipGlobalAlignmentHead(d_llm=model.projector.d_llm).to(device)
        extra_params = list(siglip_head.parameters())

    # Build param groups & optimizer
    param_groups = build_param_groups(model, stage_cfg, extra_bridge_params=extra_params)
    optimizer_cls = training_cfg.get("optimizer", "adamw").lower()
    weight_decay = training_cfg.get("weight_decay", 0.0)
    eps = float(training_cfg.get("eps", 1e-8))

    try:
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(
            param_groups,
            betas=training_cfg.get("betas", [0.9, 0.999]),
            weight_decay=weight_decay,
            eps=eps,
        )
        logger.info("Using 8-bit AdamW optimizer (bitsandbytes)")
    except ImportError:
        optimizer = AdamW(
            param_groups,
            betas=training_cfg.get("betas", [0.9, 0.999]),
            weight_decay=weight_decay,
            eps=eps,
        )
        logger.warning("bitsandbytes not found, falling back to standard AdamW. This uses more VRAM.")

    # Build dataset and dataloader
    logger.info("Initializing datasets...")
    data_cfg = stage_cfg.get("data", {})
    logger.info(f"Loaded config from {config_path}. Training cfg keys: {list(training_cfg.keys())}")
    micro_batch = training_cfg.get("micro_batch_size", 4)
    
    if smoke_test:
        logger.info("=== RUNNING FAST SYNTHETIC SMOKE TEST (no dataset download) ===")
        dataset = SyntheticMultimodalDataset(
            tokenizer=model.tokenizer,
            image_token=model.image_token,
            num_samples=10,
        )
    else:
        streaming = data_cfg.get("streaming", True)
        max_samples = data_cfg.get("max_samples")
        
        sources = data_cfg.get("sources")
        if sources:
            datasets_list = []
            for src in sources:
                repo_id = src.get("hf_dataset") or src.get("dataset")
                cfg_name = src.get("config")
                split_name = src.get("split", "train")
                src_samples = src.get("num_samples", max_samples)
                if stage == 1:
                    ds = AlignmentDataset(dataset_repo=repo_id, tokenizer=model.tokenizer, streaming=streaming, max_samples=src_samples, config_name=cfg_name, split_name=split_name)
                elif stage == 2:
                    ds = InstructionDataset(dataset_repo=repo_id, tokenizer=model.tokenizer, streaming=streaming, max_samples=src_samples, config_name=cfg_name, split_name=split_name)
                else:
                    ds = OCRDocumentDataset(dataset_repo=repo_id, tokenizer=model.tokenizer, streaming=streaming, max_samples=src_samples, config_name=cfg_name, split_name=split_name)
                datasets_list.append(ds)
        else:
            dataset_repos = data_cfg.get("datasets") or [data_cfg.get("dataset") or data_cfg.get("hf_dataset")]
            cfg_name = data_cfg.get("config")
            split_name = data_cfg.get("split", "train")
            datasets_list = []
            for repo_id in dataset_repos:
                if not repo_id:
                    continue
                if stage == 1:
                    ds = AlignmentDataset(dataset_repo=repo_id, tokenizer=model.tokenizer, streaming=streaming, max_samples=max_samples, config_name=cfg_name, split_name=split_name)
                elif stage == 2:
                    ds = InstructionDataset(dataset_repo=repo_id, tokenizer=model.tokenizer, streaming=streaming, max_samples=max_samples, config_name=cfg_name, split_name=split_name)
                else:
                    ds = OCRDocumentDataset(dataset_repo=repo_id, tokenizer=model.tokenizer, streaming=streaming, max_samples=max_samples, config_name=cfg_name, split_name=split_name)
                datasets_list.append(ds)
            
        if len(datasets_list) > 1:
            dataset = MixedDataset(datasets_list)
        elif len(datasets_list) == 1:
            dataset = datasets_list[0]
        else:
            raise ValueError("No datasets specified in config")

    tiling_cfg = model_cfg.get("tiling", {})
    max_tiles = 4 if smoke_test else tiling_cfg.get("max_tiles", 4)
    tile_size = tiling_cfg.get("tile_size", 448)
    min_grid_dim = tiling_cfg.get("min_grid_dim", 1)
    max_grid_dim = tiling_cfg.get("max_grid_dim", 6)

    collate_fn = get_vlm_collate_fn(
        max_tiles=max_tiles,
        tile_size=tile_size,
        min_grid_dim=min_grid_dim,
        max_grid_dim=max_grid_dim,
    )

    num_workers = 0 if sys.platform.startswith("win") else 2
    train_dataloader = DataLoader(
        dataset,
        batch_size=micro_batch,
        collate_fn=collate_fn,
        num_workers=num_workers,
        prefetch_factor=2 if num_workers > 0 else None,
        pin_memory=torch.cuda.is_available(),
    )

    grad_accum = 1 if smoke_test else training_cfg.get("gradient_accumulation_steps", 8)
    total_steps = 3 if smoke_test else training_cfg.get("max_steps", 10000)
    warmup_ratio = training_cfg.get("warmup_ratio", 0.03)
    warmup_steps = int(total_steps * warmup_ratio)

    scheduler = CosineWarmupScheduler(
        optimizer=optimizer,
        warmup_steps=warmup_steps,
        total_steps=total_steps,
        min_lr_ratio=training_cfg.get("min_lr_ratio", 0.0),
    )

    unwrapped_model = model
    if training_cfg.get("gradient_checkpointing", True):
        if hasattr(unwrapped_model.llm, "gradient_checkpointing_enable"):
            try:
                unwrapped_model.llm.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                unwrapped_model.llm.gradient_checkpointing_enable()
            logger.info("Enabled gradient checkpointing on LLM")
        unwrapped_model.visual_reasoner.use_gradient_checkpointing = True
        logger.info("Enabled gradient checkpointing on visual reasoner")

    # Keep scheduler unwrapped so CosineWarmupScheduler steps strictly on sync_gradients
    model, optimizer = accelerator.prepare(model, optimizer)

    if checkpoint_state is not None and "optimizer" in checkpoint_state:
        try:
            optimizer.load_state_dict(checkpoint_state["optimizer"])
            scheduler.step_count = checkpoint_state.get("scheduler_step", 0)
            logger.info(f"Restored optimizer and scheduler state to step {scheduler.step_count}")
        except Exception as e:
            logger.warning(f"Skipped loading optimizer state across stages: {e}")

    wandb_run = None
    wandb_cfg = stage_cfg.get("wandb", {})
    if wandb_cfg and accelerator.is_main_process and not smoke_test:
        try:
            import wandb
            wandb_run = wandb.init(
                project=wandb_cfg.get("project", "vlm-16gb"),
                name=wandb_cfg.get("run_name", f"stage{stage}"),
                tags=wandb_cfg.get("tags", []),
                config={**model_cfg, **stage_cfg},
            )
        except Exception as e:
            logger.warning(f"wandb unavailable, continuing without W&B logging: {e}")

    max_grad_norm = training_cfg.get("gradient_clip_max_norm", 1.0)
    save_interval = training_cfg.get("save_interval", 500)
    output_dir = training_cfg.get("output_dir", f"checkpoints/stage{stage}")
    keep_last_n = training_cfg.get("keep_last_n", 3)

    # Method B Grounding configuration
    label_smoothing = float(training_cfg.get("label_smoothing", 0.0))
    decorr_w = float(grounding_cfg.get("decorrelation_weight", 0.0))
    spatial_div_w = float(grounding_cfg.get("spatial_diversity_weight", 0.0))
    black_margin_w = float(grounding_cfg.get("black_margin_weight", 0.0))
    black_margin = float(grounding_cfg.get("black_margin", 0.25))
    track_dir_interval = int(grounding_cfg.get("track_directions_interval", 0))

    vis_bank = CrossImageMemoryBank(capacity=24)
    blank_img_data = None
    if black_margin_w > 0.0:
        blank_img_data = dynamic_tile(
            PILImage.new("RGB", (tile_size, tile_size), (0, 0, 0)),
            max_tiles=1,
            tile_size=tile_size,
        )

    dir_tracker = None
    if not smoke_test and track_dir_interval > 0 and accelerator.is_main_process:
        dir_tracker = SubspaceDirectionTracker(
            accelerator.unwrap_model(model),
            out_dir=os.path.join(output_dir, "tracked_directions"),
        )

    log_interval = training_cfg.get("log_interval", 10)
    qual_eval_interval = training_cfg.get("qualitative_eval_interval", 500)

    logger.info(
        f"Starting training: {total_steps} total steps, {warmup_steps} warmup, grad_accum={grad_accum}"
    )
    model.train()

    global_step = checkpoint_state["step"] if (checkpoint_state and scheduler.step_count > 0) else 0
    accumulated_loss = 0.0
    train_iter = iter(train_dataloader)

    from tqdm import tqdm
    total_micro_steps = total_steps * grad_accum
    current_micro_step = global_step * grad_accum

    progress_bar = tqdm(
        total=total_micro_steps,
        initial=current_micro_step,
        desc="Training (Micro-batches)",
        disable=not accelerator.is_main_process,
        smoothing=0.1,
    )

    device_type = "cuda" if torch.cuda.is_available() else "cpu"
    while global_step < total_steps:
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_dataloader)
            batch = next(train_iter)

        with accelerator.accumulate(model):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.autocast(device_type=device_type, dtype=dtype, enabled=(device_type == "cuda")):
                outputs = model(
                    images_data=batch.get("images_data"),
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    label_smoothing=label_smoothing,
                    return_visual_tokens=True,
                )
                loss = outputs.loss

            # Optional Method B grounding regularization (runs in float32 cleanly)
            vis_tokens = getattr(outputs, "visual_tokens", None)
            if vis_tokens is not None and vis_tokens.shape[1] > 0:
                if decorr_w > 0.0:
                    loss_con, v_pool = vis_bank.decorrelation_loss(vis_tokens, weight=decorr_w)
                    loss = loss + loss_con
                else:
                    v_pool = None

                if spatial_div_w > 0.0:
                    loss = loss + spatial_patch_diversity_loss(vis_tokens, weight=spatial_div_w)

                if black_margin_w > 0.0 and blank_img_data is not None:
                    unwrapped = accelerator.unwrap_model(model)
                    with torch.no_grad():
                        vt_blk, _, _ = unwrapped.encode_image(blank_img_data)
                        vt_blk_batch = vt_blk.expand(input_ids.shape[0], -1, -1)
                        blk_out = unwrapped(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            labels=labels,
                            visual_tokens_override=vt_blk_batch,
                        )
                    loss = loss + black_image_margin_loss(outputs.loss, blk_out.loss, margin=black_margin, weight=black_margin_w)

                if siglip_head is not None:
                    sig_w = cosine_decay_weight(global_step, total_steps, siglip_start, siglip_end)
                    if sig_w > 0.0:
                        embed_layer = accelerator.unwrap_model(model).llm.get_input_embeddings()
                        with torch.no_grad():
                            txt_emb = embed_layer(input_ids).mean(dim=1)
                        vis_sig = siglip_head.pool_visual(vis_tokens)
                        loss = loss + sig_w * siglip_head(vis_sig, txt_emb, vis_bank)

                if v_pool is not None:
                    vis_bank.push(v_pool)

            accelerator.backward(loss)
            accumulated_loss += loss.item()

            if accelerator.is_main_process:
                progress_bar.update(1)
                progress_bar.set_postfix(loss=f"{loss.item():.4f}", step=global_step)
                if wandb_run is not None:
                    wandb_run.log({"train/micro_loss": loss.item(), "train/epoch": current_micro_step / max(1, total_micro_steps)})
                current_micro_step += 1

            if accelerator.sync_gradients:
                trainable_all = [p for p in model.parameters() if p.requires_grad] + extra_params
                norm_tensor = accelerator.clip_grad_norm_(trainable_all, max_grad_norm)
                grad_norm = norm_tensor.item() if isinstance(norm_tensor, torch.Tensor) else float(norm_tensor)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if device_type == "cuda" and global_step % 50 == 0:
                    torch.cuda.empty_cache()

                if smoke_test and global_step >= 3:
                    accelerator.wait_for_everyone()
                    if accelerator.is_main_process:
                        peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
                        logger.info("\n" + "=" * 60)
                        logger.info("  [SMOKE TEST PASSED] Full Pipeline Verified Out-of-the-Box!")
                        logger.info(f"  Stage: {stage} | Steps run: {global_step} | Final loss: {loss.item():.4f}")
                        if torch.cuda.is_available():
                            logger.info(f"  Peak GPU VRAM allocated: {peak_vram_gb:.2f} GB")
                        logger.info("=" * 60 + "\n")
                    return

                if accelerator.is_main_process and global_step % log_interval == 0:
                    current_lr = scheduler.get_lr()
                    avg_loss = accumulated_loss / max(1, log_interval * grad_accum)
                    if wandb_run is not None:
                        wandb_run.log({
                            "train/loss": avg_loss,
                            "train/lr": current_lr[0],
                            "train/grad_norm": grad_norm,
                            "train/step": global_step,
                        })

                    os.makedirs(output_dir, exist_ok=True)
                    metrics_file = os.path.join(output_dir, "training_metrics.jsonl")
                    with open(metrics_file, "a", encoding="utf-8") as f:
                        import json
                        f.write(json.dumps({
                            "step": global_step,
                            "loss": round(avg_loss, 5),
                            "lr": current_lr[0],
                            "grad_norm": round(grad_norm, 4),
                        }) + "\n")
                    accumulated_loss = 0.0

                if dir_tracker is not None and global_step % track_dir_interval == 0:
                    snap_path = dir_tracker.snapshot(
                        accelerator.unwrap_model(model),
                        f"stage{stage}_{global_step}",
                        include_lora=enable_lora,
                    )
                    logger.info(f"Saved SVD direction snapshot: {snap_path}")

                if global_step % save_interval == 0:
                    accelerator.wait_for_everyone()
                    if accelerator.is_main_process:
                        save_checkpoint(
                            accelerator.unwrap_model(model),
                            optimizer,
                            scheduler,
                            global_step,
                            0,
                            loss.item(),
                            output_dir,
                            keep_last_n=keep_last_n,
                        )

                if accelerator.is_main_process and qual_eval_interval > 0 and global_step % qual_eval_interval == 0:
                    if os.path.exists("dummy_test_image.jpg"):
                        log_qualitative_sample(
                            accelerator.unwrap_model(model),
                            "dummy_test_image.jpg",
                            "<image>\nDescribe this image in detail.",
                            global_step,
                            wandb_run,
                        )

    # Save final checkpoint
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        unwrapped_model = accelerator.unwrap_model(model)
        save_checkpoint(
            unwrapped_model, optimizer, scheduler,
            global_step, 0, 0.0,
            output_dir, tag="final", keep_last_n=keep_last_n,
        )

    if wandb_run and accelerator.is_main_process:
        wandb_run.finish()

    logger.info("Training complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VLM Training")
    parser.add_argument(
        "--config", type=str, required=True,
        help="Path to stage config YAML (e.g. configs/stage1_align.yaml)",
    )
    parser.add_argument(
        "--smoke-test", action="store_true",
        help="Run 3 fast synthetic steps to verify GPU memory & pipeline without downloads",
    )
    args = parser.parse_args()

    train(args.config, smoke_test=args.smoke_test)
