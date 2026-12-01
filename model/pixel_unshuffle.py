"""
Pixel Unshuffle — Spatial Compression (Spec Section 3.3)

Compresses 1024 patches per tile down to 256 tokens by grouping 2x2 blocks
of adjacent patches into single tokens, then projecting back to D_vit.

Pipeline per tile:
  [1024, D_vit] -> reshape [32, 32, D_vit]
  -> pixel unshuffle 2x: [16, 16, 4*D_vit]
  -> flatten: [256, 4*D_vit]
  -> linear: [256, D_vit]

This is the standard InternVL compression approach.
"""

import torch
import torch.nn as nn


class PixelUnshuffleCompressor(nn.Module):
    """
    Spatial compression via pixel unshuffle + linear projection.

    Args:
        d_vit: Vision encoder hidden dimension (default 1024).
        patch_grid: Patches per side before unshuffle (default 32).
        downscale_factor: Unshuffle factor (default 2). Output grid = patch_grid / factor.
    """

    def __init__(
        self,
        d_vit: int = 1024,
        patch_grid: int = 32,
        downscale_factor: int = 2,
    ):
        super().__init__()
        self.d_vit = d_vit
        self.patch_grid = patch_grid
        self.downscale_factor = downscale_factor

        # After unshuffle: each 2x2 block -> 1 token with 4*D_vit channels
        self.expanded_dim = d_vit * (downscale_factor ** 2)  # 4 * D_vit
        self.output_grid = patch_grid // downscale_factor  # 16
        self.output_tokens = self.output_grid ** 2  # 256

        # Linear projection: 4*D_vit -> D_vit
        # (standard in InternVL — don't skip it, otherwise downstream dims balloon 4x)
        self.projection = nn.Linear(self.expanded_dim, d_vit)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply pixel unshuffle compression.

        Args:
            x: Tensor [batch, 1024, D_vit] — ViT output per tile
               (batch can be B*(1+N) for all tiles in a batch).

        Returns:
            Tensor [batch, 256, D_vit] — compressed tokens per tile.
        """
        B, num_patches, D = x.shape
        assert num_patches == self.patch_grid ** 2, (
            f"Expected {self.patch_grid**2} patches, got {num_patches}"
        )
        assert D == self.d_vit, f"Expected D_vit={self.d_vit}, got {D}"

        # Reshape to spatial grid: [B, 32, 32, D_vit]
        x = x.reshape(B, self.patch_grid, self.patch_grid, D)

        # Pixel unshuffle: [B, 32, 32, D] -> [B, 16, 16, 4*D]
        # Group each 2x2 block into one token by concatenating channels
        f = self.downscale_factor
        # Reshape: [B, H/f, f, W/f, f, D] then permute and flatten the f*f*D dims
        x = x.reshape(B, self.output_grid, f, self.output_grid, f, D)
        x = x.permute(0, 1, 3, 2, 4, 5)  # [B, H/f, W/f, f, f, D]
        x = x.reshape(B, self.output_grid, self.output_grid, self.expanded_dim)
        # -> [B, 16, 16, 4*D_vit]

        # Flatten spatial: [B, 256, 4*D_vit]
        x = x.reshape(B, self.output_tokens, self.expanded_dim)

        # Project: [B, 256, 4*D_vit] -> [B, 256, D_vit]
        x = x.to(self.projection.weight.dtype)
        x = self.projection(x)

        return x
