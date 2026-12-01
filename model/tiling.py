"""
Dynamic Aspect-Ratio Tiling (Spec Section 3.1)

Given a raw high-resolution image, computes the optimal tile grid that best
preserves the original aspect ratio, then produces:
  - A macro branch: the full image downscaled to 448x448
  - A micro branch: N non-overlapping 448x448 tiles from the resized image

All hyperparameters (max_tiles, tile_size) are read from config, not hardcoded
as module-level constants. The function signature accepts them as arguments with
spec defaults.
"""

import math
import logging
from typing import Dict, List, Tuple

import torch
from torchvision import transforms
from PIL import Image

logger = logging.getLogger(__name__)

# Standard ImageNet normalization (used by InternViT)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _build_candidate_grids(max_tiles: int, min_dim: int = 1, max_dim: int = 6) -> List[Tuple[int, int]]:
    """
    Build all valid (w, h) candidate tile grids where w*h <= max_tiles
    and w, h are in [min_dim, max_dim].

    Returns:
        Sorted list of (w, h) tuples.
    """
    candidates = []
    for w in range(min_dim, max_dim + 1):
        for h in range(min_dim, max_dim + 1):
            if w * h <= max_tiles:
                candidates.append((w, h))
    return candidates


def _find_best_grid(
    image_width: int,
    image_height: int,
    candidates: List[Tuple[int, int]],
    tile_size: int,
) -> Tuple[int, int]:
    """
    Select the candidate grid (w, h) that best matches the image's aspect ratio.

    Tiebreaker: among candidates with the same ratio distance, pick the one whose
    total tile count w*h is closest to (W*H) / (tile_size^2) — i.e., don't
    massively upscale tiny images or downscale huge ones needlessly.

    Args:
        image_width: Original image width in pixels.
        image_height: Original image height in pixels.
        candidates: List of (w, h) grid candidates.
        tile_size: Size of each tile (448).

    Returns:
        Best (w, h) grid tuple.
    """
    target_ratio = image_width / image_height
    # "Natural" tile count — how many tiles the image would occupy at native res
    natural_tiles = (image_width * image_height) / (tile_size * tile_size)

    best_grid = candidates[0]
    best_ratio_dist = float("inf")
    best_tile_dist = float("inf")

    for w, h in candidates:
        ratio_dist = abs(w / h - target_ratio)
        tile_dist = abs(w * h - natural_tiles)

        if (ratio_dist < best_ratio_dist) or (
            math.isclose(ratio_dist, best_ratio_dist, abs_tol=1e-6)
            and tile_dist < best_tile_dist
        ):
            best_grid = (w, h)
            best_ratio_dist = ratio_dist
            best_tile_dist = tile_dist

    return best_grid


def _get_transform(tile_size: int) -> transforms.Compose:
    """Standard preprocessing transform for each tile / macro image."""
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def dynamic_tile(
    image: Image.Image,
    max_tiles: int = 12,
    tile_size: int = 448,
    min_grid_dim: int = 1,
    max_grid_dim: int = 6,
) -> Dict:
    """
    Perform dynamic aspect-ratio tiling on a PIL image.

    Args:
        image: Input PIL Image (any size, any mode — will be converted to RGB).
        max_tiles: Maximum number of micro tiles [TUNABLE, default 12].
        tile_size: Tile resolution in pixels (default 448).
        min_grid_dim: Minimum grid dimension (default 1).
        max_grid_dim: Maximum grid dimension (default 6).

    Returns:
        dict with keys:
          "macro":      Tensor[3, tile_size, tile_size]
          "micro":      Tensor[N, 3, tile_size, tile_size]   (N = w*h)
          "coords":     List[Tuple[int, int]]                (len N, (row, col) per micro tile)
          "grid_shape": Tuple[int, int]                      (w, h)
    """
    # Ensure RGB
    if image.mode != "RGB":
        image = image.convert("RGB")

    W, H = image.size  # PIL uses (width, height)

    # --- Edge case: extreme aspect ratio (> max_grid_dim:1) ---
    aspect = W / H
    if aspect > max_grid_dim or aspect < 1.0 / max_grid_dim:
        logger.warning(
            f"Extreme aspect ratio {aspect:.2f} for image {W}x{H}. "
            f"Clipping to most extreme candidate in grid set."
        )

    # --- Step 1: Find best grid ---
    candidates = _build_candidate_grids(max_tiles, min_grid_dim, max_grid_dim)
    grid_w, grid_h = _find_best_grid(W, H, candidates, tile_size)

    # --- Step 2: Resize image to grid dimensions ---
    target_w = grid_w * tile_size
    target_h = grid_h * tile_size
    resized = image.resize((target_w, target_h), Image.BICUBIC)

    # --- Step 3: Slice into non-overlapping tiles (row-major) ---
    transform = _get_transform(tile_size)
    micro_tiles = []
    coords = []

    for row in range(grid_h):
        for col in range(grid_w):
            left = col * tile_size
            upper = row * tile_size
            right = left + tile_size
            lower = upper + tile_size
            tile = resized.crop((left, upper, right, lower))
            micro_tiles.append(transform(tile))
            coords.append((row, col))

    micro = torch.stack(micro_tiles, dim=0)  # [N, 3, tile_size, tile_size]

    # --- Step 4: Macro branch — resize ORIGINAL image independently ---
    # (not from the tiled version, to avoid compounding interpolation artifacts)
    macro_resized = image.resize((tile_size, tile_size), Image.BICUBIC)
    macro = transform(macro_resized)  # [3, tile_size, tile_size]

    return {
        "macro": macro,
        "micro": micro,
        "coords": coords,
        "grid_shape": (grid_w, grid_h),
    }
