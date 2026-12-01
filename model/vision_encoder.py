"""
Vision Encoder — InternViT-300M-448px with truncation (Spec Section 3.2)

Loads the pretrained InternViT, truncates the last N transformer layers,
and provides freeze/unfreeze control for staged training.

Key implementation details from the spec:
  - Extract ONLY .last_hidden_state (no pooled/CLS output)
  - Assert on model.config.hidden_size and patch grid size at load time
  - Batch macro+micro tiles together: [B*(1+N), 3, 448, 448] single forward pass
  - Truncation depth is configurable (default 2, sweep {1,2,4})
"""

import logging
from typing import Optional

import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig

# Protect against InternViT meta-tensor linspace crash
if not hasattr(torch, "_vlm_linspace_patched"):
    _orig_linspace = torch.linspace
    def _patched_linspace(*args, **kwargs):
        if "device" not in kwargs or kwargs.get("device") == "meta":
            kwargs["device"] = "cpu"
        return _orig_linspace(*args, **kwargs)
    torch.linspace = _patched_linspace
    torch._vlm_linspace_patched = True

# Protect against newer transformers all_tied_weights_keys attribute error on custom models
import transformers.modeling_utils
def _get_tied(self):
    return getattr(self, "_all_tied_weights_keys", {})
def _set_tied(self, val):
    self.__dict__["_all_tied_weights_keys"] = val
transformers.modeling_utils.PreTrainedModel.all_tied_weights_keys = property(_get_tied, _set_tied)

logger = logging.getLogger(__name__)


class VisionEncoder(nn.Module):
    """
    Truncated InternViT-300M-448px encoder.

    Args:
        model_name: HuggingFace model ID (default: OpenGVLab/InternViT-300M-448px).
        truncate_layers: Number of trailing transformer layers to remove
                         [TUNABLE: default 2, sweep {1, 2, 4}].
        expected_hidden_size: Expected D_vit for assertion (default 1024).
        expected_patch_grid: Expected patches per side for assertion (default 32).
    """

    def __init__(
        self,
        model_name: str = "OpenGVLab/InternViT-300M-448px",
        truncate_layers: int = 2,
        expected_hidden_size: int = 1024,
        expected_patch_grid: int = 32,
    ):
        super().__init__()
        self.model_name = model_name
        self.truncate_layers = truncate_layers
        self.expected_hidden_size = expected_hidden_size
        self.expected_patch_grid = expected_patch_grid

        # Load config first to validate
        config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
        
        # Disable flash attention to prevent ImportError on Kaggle/free tier
        if hasattr(config, "use_flash_attn"):
            config.use_flash_attn = False

        # --- Assertions: verify expected architecture ---
        assert config.hidden_size == expected_hidden_size, (
            f"Expected hidden_size={expected_hidden_size}, "
            f"got {config.hidden_size} from {model_name}"
        )

        # Patch grid: image_size / patch_size
        image_size = getattr(config, "image_size", 448)
        patch_size = getattr(config, "patch_size", 14)
        actual_grid = image_size // patch_size
        assert actual_grid == expected_patch_grid, (
            f"Expected patch grid {expected_patch_grid}x{expected_patch_grid}, "
            f"got {actual_grid}x{actual_grid} "
            f"(image_size={image_size}, patch_size={patch_size})"
        )
        self.num_patches = actual_grid * actual_grid  # 1024

        # Load full model
        # low_cpu_mem_usage=False prevents meta tensor init, which crashes
        # InternViT's __init__ (it calls torch.linspace().item() during init).
        # Use float16 instead of bfloat16 for T4 GPU compatibility.
        self.vit = AutoModel.from_pretrained(
            model_name,
            config=config,
            trust_remote_code=True,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=False,
        )

        # --- Truncation: remove last N layers ---
        if truncate_layers > 0:
            original_depth = len(self.vit.encoder.layers)
            assert truncate_layers < original_depth, (
                f"Cannot truncate {truncate_layers} layers from a "
                f"{original_depth}-layer model"
            )
            self.vit.encoder.layers = self.vit.encoder.layers[:-truncate_layers]
            logger.info(
                f"Truncated InternViT: {original_depth} -> "
                f"{len(self.vit.encoder.layers)} layers "
                f"(removed last {truncate_layers})"
            )

        self.hidden_size = config.hidden_size  # D_vit

    def freeze_all(self) -> None:
        """Freeze all parameters (Stage 1 default)."""
        for param in self.vit.parameters():
            param.requires_grad = False
        logger.info("Vision encoder: all parameters frozen")

    def unfreeze_last_n(self, n: int) -> None:
        """
        Unfreeze the last N transformer layers (for Stage 3 if OCR plateaus).

        Args:
            n: Number of last layers to unfreeze.
        """
        # First freeze everything
        self.freeze_all()

        # Then unfreeze last n layers
        total_layers = len(self.vit.encoder.layers)
        n = min(n, total_layers)
        for layer in self.vit.encoder.layers[-n:]:
            for param in layer.parameters():
                param.requires_grad = True

        unfrozen_count = sum(
            p.numel() for p in self.vit.parameters() if p.requires_grad
        )
        logger.info(
            f"Vision encoder: unfroze last {n}/{total_layers} layers "
            f"({unfrozen_count:,} params)"
        )

    def verify_frozen(self) -> bool:
        """Check that ALL parameters are frozen. Returns True if all frozen."""
        all_frozen = all(not p.requires_grad for p in self.vit.parameters())
        if not all_frozen:
            trainable = sum(
                p.numel() for p in self.vit.parameters() if p.requires_grad
            )
            logger.warning(
                f"Vision encoder NOT fully frozen: {trainable:,} trainable params"
            )
        return all_frozen

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the truncated InternViT.

        The caller should batch macro (1 tile) and micro (N tiles) together:
          [B, 1+N, 3, 448, 448] -> reshape to [B*(1+N), 3, 448, 448]
          before calling this method.

        Args:
            pixel_values: Tensor of shape [batch, 3, 448, 448]
                          (already batched macro+micro tiles).

        Returns:
            last_hidden_state: Tensor of shape [batch, num_patches, D_vit]
                               i.e. [batch, 1024, 1024] for InternViT-300M.
        """
        # Ensure pixel_values matches ViT weight dtype
        vit_dtype = next(self.vit.parameters()).dtype
        pixel_values = pixel_values.to(dtype=vit_dtype)

        outputs = self.vit(pixel_values=pixel_values)
        # Extract patch hidden states — strip CLS/register prefix tokens if present
        hidden_states = outputs.last_hidden_state
        if hidden_states.shape[1] > self.num_patches:
            hidden_states = hidden_states[:, -self.num_patches:, :]

        # Verify output shape
        B = pixel_values.shape[0]
        assert hidden_states.shape == (B, self.num_patches, self.hidden_size), (
            f"Unexpected ViT output shape: {hidden_states.shape}, "
            f"expected ({B}, {self.num_patches}, {self.hidden_size})"
        )

        return hidden_states
