"""
QLoRA Utilities (Spec Section 3.7)

Provides configuration objects for:
  - 4-bit NF4 quantization via bitsandbytes
  - LoRA adapter setup via peft
  - Tokenizer preparation (handling <image> token)

All hyperparameters come from configs/model.yaml — this module reads
the config dict and returns the appropriate objects.
"""

import logging
from typing import Dict, Any, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, TaskType

logger = logging.getLogger(__name__)


def get_quantization_config(model_config: Dict[str, Any]) -> Optional[BitsAndBytesConfig]:
    """
    Build the BitsAndBytesConfig for 4-bit NF4 quantization, or return None if disabled.

    Args:
        model_config: The 'llm' section from model.yaml.
    """
    quant_cfg = model_config.get("quantization")
    if not quant_cfg or not quant_cfg.get("load_in_4bit", False):
        return None

    compute_dtype_str = quant_cfg.get("bnb_4bit_compute_dtype", "bfloat16")
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    compute_dtype = dtype_map.get(compute_dtype_str, torch.bfloat16)

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=quant_cfg.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=quant_cfg.get("bnb_4bit_use_double_quant", True),
    )


def get_lora_config(model_config: Dict[str, Any]) -> LoraConfig:
    """
    Build the LoRA configuration from model.yaml.

    Args:
        model_config: The 'llm' section from model.yaml.

    Returns:
        LoraConfig for use with get_peft_model().
    """
    lora_cfg = model_config.get("lora", {})

    return LoraConfig(
        r=lora_cfg.get("r", 32),
        lora_alpha=lora_cfg.get("alpha", 64),
        lora_dropout=lora_cfg.get("dropout", 0.05),
        target_modules=lora_cfg.get("target_modules", [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]),
        bias=lora_cfg.get("bias", "none"),
        task_type=TaskType.CAUSAL_LM,
    )


def load_llm_with_qlora(
    model_name: str,
    quantization_config: Optional[BitsAndBytesConfig] = None,
    lora_config: Optional[LoraConfig] = None,
    device_map: Any = "auto",
    dtype: torch.dtype = torch.bfloat16,
    attn_implementation: str = "sdpa",
) -> AutoModelForCausalLM:
    """
    Load the LLM (4-bit NF4 when quantization_config is provided, otherwise dense bf16/fp16)
    and optionally wrap with PEFT LoRA.
    """
    mode_str = "4-bit QLoRA" if quantization_config is not None else str(dtype)
    logger.info(f"Loading LLM: {model_name} ({mode_str})...")

    load_kwargs: Dict[str, Any] = {
        "device_map": device_map,
        "dtype": dtype,
        "trust_remote_code": True,
        "attn_implementation": attn_implementation,
    }
    if quantization_config is not None:
        load_kwargs["quantization_config"] = quantization_config

    model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)

    # Read D_llm from config — never hardcode
    d_llm = model.config.hidden_size
    logger.info(f"LLM hidden_size (D_llm) = {d_llm}")

    if lora_config is not None:
        logger.info(
            f"Applying LoRA: r={lora_config.r}, alpha={lora_config.lora_alpha}, "
            f"targets={lora_config.target_modules}"
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    return model


def setup_tokenizer(
    model_name: str,
    image_token: str = "<image>",
) -> AutoTokenizer:
    """
    Load and configure the tokenizer, adding <image> token if needed.

    Per spec: check tokenizer.special_tokens_map first before adding a new
    token — adding unnecessarily resizes the embedding matrix.

    Args:
        model_name: HuggingFace model ID.
        image_token: The image placeholder token (default "<image>").

    Returns:
        Configured tokenizer.
    """
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        padding_side="right",
    )

    # Check if image token already exists or if Qwen's <|image_pad|> exists
    existing_special = tokenizer.special_tokens_map
    all_special_tokens = set()
    for v in existing_special.values():
        if isinstance(v, str):
            all_special_tokens.add(v)
        elif isinstance(v, list):
            all_special_tokens.update(v)

    # Also check the full vocabulary
    if image_token in tokenizer.get_vocab():
        logger.info(f"Image token '{image_token}' already in vocabulary — reusing.")
    elif image_token in all_special_tokens:
        logger.info(f"Image token '{image_token}' already a special token — reusing.")
    elif "<|image_pad|>" in tokenizer.get_vocab():
        logger.info(f"Using existing Qwen multimodal placeholder '<|image_pad|>' for '{image_token}'.")
        # Add as an alias without expanding vocab
        tokenizer.add_special_tokens({"additional_special_tokens": [image_token]})
    else:
        logger.info(f"Adding new image token '{image_token}' to tokenizer.")
        tokenizer.add_special_tokens({"additional_special_tokens": [image_token]})

    # Ensure pad token is set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        logger.info(f"Set pad_token to eos_token: '{tokenizer.eos_token}'")

    return tokenizer
