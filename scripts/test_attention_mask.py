"""
Test: Attention Mask Construction (Gap fix #1 — dedicated tests)

Tests for model/attention_mask.py — the windowed attention mask builder.

Verifies:
  - Corner tiles: exactly 3 neighbors
  - Edge tiles: exactly 5 neighbors
  - Center tiles: exactly 8 neighbors
  - Macro tokens attend to ALL tiles (global)
  - ALL tiles attend to macro tokens (global)
  - Bidirectional symmetry within same tile type
  - Grid boundary clipping correctness
"""

import sys
sys.path.insert(0, ".")

import torch
from model.attention_mask import build_windowed_attention_mask, get_neighbor_count


def test_neighbor_counts():
    """Verify neighbor counts for corner, edge, and center tiles."""
    print("Test: Neighbor counts...")

    # 3x3 grid
    grid_w, grid_h = 3, 3

    # Corner tiles (should have 3 neighbors)
    assert get_neighbor_count(0, 0, grid_w, grid_h) == 3, "Top-left corner should have 3 neighbors"
    assert get_neighbor_count(0, 2, grid_w, grid_h) == 3, "Top-right corner should have 3 neighbors"
    assert get_neighbor_count(2, 0, grid_w, grid_h) == 3, "Bottom-left corner should have 3 neighbors"
    assert get_neighbor_count(2, 2, grid_w, grid_h) == 3, "Bottom-right corner should have 3 neighbors"

    # Edge tiles (should have 5 neighbors)
    assert get_neighbor_count(0, 1, grid_w, grid_h) == 5, "Top edge should have 5 neighbors"
    assert get_neighbor_count(1, 0, grid_w, grid_h) == 5, "Left edge should have 5 neighbors"
    assert get_neighbor_count(1, 2, grid_w, grid_h) == 5, "Right edge should have 5 neighbors"
    assert get_neighbor_count(2, 1, grid_w, grid_h) == 5, "Bottom edge should have 5 neighbors"

    # Center tile (should have 8 neighbors)
    assert get_neighbor_count(1, 1, grid_w, grid_h) == 8, "Center should have 8 neighbors"

    # 1x1 grid (degenerate — no neighbors)
    assert get_neighbor_count(0, 0, 1, 1) == 0, "1x1 grid should have 0 neighbors"

    # 2x2 grid (all corners — each has 3 neighbors)
    for r in range(2):
        for c in range(2):
            assert get_neighbor_count(r, c, 2, 2) == 3, f"2x2 tile ({r},{c}) should have 3 neighbors"

    print("  [OK] Neighbor counts correct")


def test_mask_macro_connectivity():
    """Verify macro tokens attend to ALL tiles and vice versa."""
    print("Test: Macro token connectivity...")

    # 2x2 grid = 4 micro tiles
    coords = [(0, 0), (0, 1), (1, 0), (1, 1)]
    grid_shape = (2, 2)
    num_macro = 256
    tokens_per_tile = 256

    mask = build_windowed_attention_mask(
        coords=coords,
        grid_shape=grid_shape,
        num_macro_tokens=num_macro,
        tokens_per_tile=tokens_per_tile,
    )

    T = num_macro + len(coords) * tokens_per_tile

    # Macro tokens should attend to EVERYTHING
    assert mask[:num_macro, :].all(), \
        "Macro tokens should attend to all positions"

    # ALL tokens should attend to macro tokens
    assert mask[:, :num_macro].all(), \
        "All tokens should attend to macro positions"

    print("  [OK] Macro tokens have global connectivity")


def test_mask_self_attention():
    """Verify each tile can attend to itself."""
    print("Test: Self-attention within tiles...")

    coords = [(0, 0), (0, 1), (1, 0), (1, 1)]
    grid_shape = (2, 2)
    num_macro = 4  # Small for easy testing
    tokens_per_tile = 4

    mask = build_windowed_attention_mask(
        coords=coords,
        grid_shape=grid_shape,
        num_macro_tokens=num_macro,
        tokens_per_tile=tokens_per_tile,
    )

    # Each tile's tokens should attend to each other
    for i in range(len(coords)):
        start = num_macro + i * tokens_per_tile
        end = start + tokens_per_tile
        assert mask[start:end, start:end].all(), \
            f"Tile {i} at {coords[i]} should have full self-attention"

    print("  [OK] Self-attention within tiles verified")


def test_mask_neighbor_attention():
    """Verify tiles attend to their spatial neighbors."""
    print("Test: Neighbor attention connectivity...")

    # 3x3 grid
    coords = [
        (0, 0), (0, 1), (0, 2),
        (1, 0), (1, 1), (1, 2),
        (2, 0), (2, 1), (2, 2),
    ]
    grid_shape = (3, 3)
    num_macro = 4
    tokens_per_tile = 4

    mask = build_windowed_attention_mask(
        coords=coords,
        grid_shape=grid_shape,
        num_macro_tokens=num_macro,
        tokens_per_tile=tokens_per_tile,
    )

    # Center tile (1,1) at index 4 should attend to all 8 neighbors
    center_idx = 4
    center_start = num_macro + center_idx * tokens_per_tile
    center_end = center_start + tokens_per_tile

    for neighbor_idx in range(9):  # All 9 tiles (including self)
        neighbor_start = num_macro + neighbor_idx * tokens_per_tile
        neighbor_end = neighbor_start + tokens_per_tile
        assert mask[center_start:center_end, neighbor_start:neighbor_end].all(), \
            f"Center tile should attend to tile {neighbor_idx} at {coords[neighbor_idx]}"

    # Corner tile (0,0) at index 0 should NOT attend to (2,2) at index 8
    corner_start = num_macro + 0 * tokens_per_tile
    corner_end = corner_start + tokens_per_tile
    far_start = num_macro + 8 * tokens_per_tile
    far_end = far_start + tokens_per_tile

    # (0,0) and (2,2) are NOT neighbors
    assert not mask[corner_start:corner_end, far_start:far_end].any(), \
        "Corner (0,0) should NOT attend to far corner (2,2)"

    print("  [OK] Neighbor attention connectivity correct")


def test_mask_symmetry():
    """Verify bidirectional attention: if A→B then B→A (for micro-micro)."""
    print("Test: Attention mask symmetry...")

    coords = [(0, 0), (0, 1), (1, 0), (1, 1)]
    grid_shape = (2, 2)
    num_macro = 4
    tokens_per_tile = 4

    mask = build_windowed_attention_mask(
        coords=coords,
        grid_shape=grid_shape,
        num_macro_tokens=num_macro,
        tokens_per_tile=tokens_per_tile,
    )

    # The micro-micro portion of the mask should be symmetric
    micro_mask = mask[num_macro:, num_macro:]
    assert (micro_mask == micro_mask.T).all(), \
        "Micro-micro attention mask should be symmetric"

    print("  [OK] Attention mask is symmetric")


def test_mask_single_tile():
    """Edge case: single micro tile (1x1 grid)."""
    print("Test: Single tile (1x1 grid)...")

    coords = [(0, 0)]
    grid_shape = (1, 1)
    num_macro = 4
    tokens_per_tile = 4

    mask = build_windowed_attention_mask(
        coords=coords,
        grid_shape=grid_shape,
        num_macro_tokens=num_macro,
        tokens_per_tile=tokens_per_tile,
    )

    T = num_macro + tokens_per_tile
    assert mask.shape == (T, T)

    # Should be all True (macro attends everywhere, single tile attends to self + macro)
    assert mask.all(), "Single-tile mask should be all True"

    print("  [OK] Single tile mask correct")


def main():
    print("=" * 60)
    print("ATTENTION MASK TESTS")
    print("=" * 60)

    test_neighbor_counts()
    test_mask_macro_connectivity()
    test_mask_self_attention()
    test_mask_neighbor_attention()
    test_mask_symmetry()
    test_mask_single_tile()

    print("\n[PASSED] ALL ATTENTION MASK TESTS")


if __name__ == "__main__":
    main()
