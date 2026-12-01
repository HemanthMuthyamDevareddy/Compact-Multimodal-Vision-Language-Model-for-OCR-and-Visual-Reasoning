"""
Windowed Attention Mask Construction (Spec Section 3.5 — attention pattern)

Separated into its own module because the mask logic is fiddly enough
(boundary-clipping for edge/corner tiles, neighbor lookup, macro-global
connectivity) to deserve dedicated testing.

Attention pattern:
  - Micro tile i attends to: itself + 8 spatially-adjacent tiles (row±1, col±1,
    clipped at grid boundary) + ALL macro tokens
  - All macro tokens attend to every micro tile and to each other
  - This is NOT full dense attention — the window constraint saves significant
    compute for high tile counts

The mask is a [T, T] boolean tensor computed once per batch from coords.
True = can attend, False = masked out.
"""

import torch
from typing import List, Tuple


def build_windowed_attention_mask(
    coords: List[Tuple[int, int]],
    grid_shape: Tuple[int, int],
    num_macro_tokens: int = 256,
    tokens_per_tile: int = 256,
) -> torch.BoolTensor:
    """
    Build the windowed attention mask for the visual reasoning engine.

    The sequence layout is: [macro_tokens (256)] + [micro_tile_0 (256)] + ... + [micro_tile_N-1 (256)]

    Args:
        coords: List of (row, col) for each micro tile, len = num_micro_tiles.
        grid_shape: (grid_w, grid_h) — the tiling grid dimensions.
        num_macro_tokens: Number of macro branch tokens (default 256).
        tokens_per_tile: Number of tokens per tile after pixel unshuffle (default 256).

    Returns:
        BoolTensor of shape [T, T] where T = num_macro_tokens + len(coords) * tokens_per_tile.
        True means the position CAN attend, False means MASKED.
    """
    num_micro_tiles = len(coords)
    T_macro = num_macro_tokens
    T_micro_total = num_micro_tiles * tokens_per_tile
    T = T_macro + T_micro_total

    # Start with all-False mask (nothing can attend to anything)
    mask = torch.zeros(T, T, dtype=torch.bool)

    # --- Macro tokens: indices [0, T_macro) ---
    # Macro tokens attend to ALL tokens (macro + all micro) = global
    mask[:T_macro, :] = True
    # All tokens attend to macro tokens = global
    mask[:, :T_macro] = True

    # --- Micro tiles: windowed attention ---
    # Build a lookup: (row, col) -> tile index
    coord_to_idx = {}
    for idx, (r, c) in enumerate(coords):
        coord_to_idx[(r, c)] = idx

    for tile_idx, (r, c) in enumerate(coords):
        # Token range for this tile in the sequence
        tile_start = T_macro + tile_idx * tokens_per_tile
        tile_end = tile_start + tokens_per_tile

        # This tile attends to itself
        mask[tile_start:tile_end, tile_start:tile_end] = True

        # This tile attends to its 8 spatial neighbors (row±1, col±1)
        # Clipped at grid boundary — edge tiles have 5 neighbors, corners have 3
        for dr in [-1, 0, 1]:
            for dc in [-1, 0, 1]:
                if dr == 0 and dc == 0:
                    continue  # self-attention already handled

                nr, nc = r + dr, c + dc
                if (nr, nc) in coord_to_idx:
                    neighbor_idx = coord_to_idx[(nr, nc)]
                    neighbor_start = T_macro + neighbor_idx * tokens_per_tile
                    neighbor_end = neighbor_start + tokens_per_tile

                    # Bidirectional: tile attends to neighbor AND neighbor to tile
                    mask[tile_start:tile_end, neighbor_start:neighbor_end] = True
                    mask[neighbor_start:neighbor_end, tile_start:tile_end] = True

    return mask


def get_neighbor_count(
    row: int,
    col: int,
    grid_w: int,
    grid_h: int,
) -> int:
    """
    Get the number of spatial neighbors for a tile at (row, col) in a grid.
    Useful for testing: center=8, edge=5, corner=3.

    Args:
        row: Tile row (0-indexed).
        col: Tile column (0-indexed).
        grid_w: Grid width.
        grid_h: Grid height.

    Returns:
        Number of valid neighbors (excluding self).
    """
    count = 0
    for dr in [-1, 0, 1]:
        for dc in [-1, 0, 1]:
            if dr == 0 and dc == 0:
                continue
            nr, nc = row + dr, col + dc
            if 0 <= nr < grid_h and 0 <= nc < grid_w:
                count += 1
    return count
