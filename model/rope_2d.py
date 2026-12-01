"""
2D Rotary Position Embedding (Spec Section 3.4 — Corrected Implementation)

This was the module that was wrong in the v1 diagram. Implementation follows
the spec PRECISELY:

  - Each attention head has head_dim (e.g. 64).
  - Split head_dim into two halves:
      * First half encodes ROW position
      * Second half encodes COLUMN position
  - For each half (dim = head_dim/2), compute standard 1D RoPE frequencies:
      freq_i = base^(-2i / (head_dim/2))  for i in range(head_dim/4)
  - Rotate Q and K using angle = position * freq_i
  - Macro tokens use coord (-1, -1) — distinguishable from tile (0,0)

CRITICAL: RoPE only touches Q and K inside the attention computation.
          It NEVER adds any positional vector to the residual stream.

The unit test at the bottom verifies the relative-position invariance property:
rotating q,k by the same coordinate offset leaves their dot product unchanged.
This is the single most important correctness check in the codebase.
"""

import torch
import torch.nn as nn
from typing import Tuple


def _compute_freqs(head_dim_half: int, base: float = 10000.0, device: torch.device = None) -> torch.Tensor:
    """
    Compute standard 1D RoPE frequency bands for one spatial dimension.

    Args:
        head_dim_half: Dimension of one half of head_dim (= head_dim / 2).
                       Each pair of adjacent elements shares a frequency.
        base: RoPE base frequency (default 10000.0).
        device: Target device.

    Returns:
        Tensor of shape [head_dim_half / 2] — one frequency per pair.
    """
    # freq_i = base^(-2i / head_dim_half) for i in range(head_dim_half / 2)
    dim_pairs = head_dim_half // 2  # = head_dim / 4
    exponents = torch.arange(0, dim_pairs, dtype=torch.float32, device=device)
    freqs = base ** (-2.0 * exponents / head_dim_half)
    return freqs


def _apply_rotary_1d(x: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """
    Apply 1D rotary embedding to a tensor.

    Args:
        x: Tensor [..., dim] where dim is even. Pairs of elements are rotated.
        angles: Tensor [..., dim/2] — rotation angle per pair.

    Returns:
        Rotated tensor of same shape as x.
    """
    # Split into pairs: x = (x1, x2) for each pair
    dim = x.shape[-1]
    assert dim % 2 == 0, f"Dimension must be even, got {dim}"

    x1 = x[..., 0::2]  # even indices
    x2 = x[..., 1::2]  # odd indices

    cos_a = torch.cos(angles)
    sin_a = torch.sin(angles)

    # Standard rotation: (x1*cos - x2*sin, x1*sin + x2*cos)
    out1 = x1 * cos_a - x2 * sin_a
    out2 = x1 * sin_a + x2 * cos_a

    # Interleave back
    out = torch.stack([out1, out2], dim=-1)
    return out.flatten(-2)  # merge last two dims back to [..., dim]


def apply_rope_2d(
    q: torch.Tensor,
    k: torch.Tensor,
    coords: torch.Tensor,
    base: float = 10000.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply 2D Rotary Position Embedding to Q and K tensors.

    Splits head_dim in half:
      - First half: rotated by ROW position frequencies
      - Second half: rotated by COLUMN position frequencies

    Macro tokens have coords (-1, -1), which is naturally handled — RoPE
    with position=-1 produces valid rotation angles that distinguish macro
    tokens from tile (0,0) purely via position.

    Args:
        q: Query tensor [B, heads, T, head_dim]
        k: Key tensor   [B, heads, T, head_dim]
        coords: Integer coordinates [B, T, 2] — (row, col) per token.
                Macro tokens should have (-1, -1).

    Returns:
        Tuple of (q_rotated, k_rotated) with same shapes.
    """
    B, H_q, T, head_dim = q.shape
    B_k, H_k, T_k, head_dim_k = k.shape
    assert B == B_k and T == T_k and head_dim == head_dim_k, f"q and k must have same B, T, head_dim, got {q.shape} vs {k.shape}"
    assert coords.shape == (B, T, 2), f"coords shape mismatch: {coords.shape} vs expected ({B}, {T}, 2)"
    assert head_dim % 2 == 0, f"head_dim must be even, got {head_dim}"

    half_dim = head_dim // 2  # dimension for each spatial axis

    # Compute frequencies: [half_dim / 2] = [head_dim / 4]
    freqs = _compute_freqs(half_dim, base=base, device=q.device)  # [head_dim/4]

    # Extract row and column positions: [B, T]
    rows = coords[..., 0].float()  # [B, T]
    cols = coords[..., 1].float()  # [B, T]

    # Compute angles: position * frequency
    # rows: [B, T, 1] * freqs: [head_dim/4] -> [B, T, head_dim/4]
    row_angles = rows.unsqueeze(-1) * freqs.unsqueeze(0).unsqueeze(0)  # [B, T, head_dim/4]
    col_angles = cols.unsqueeze(-1) * freqs.unsqueeze(0).unsqueeze(0)  # [B, T, head_dim/4]

    # Expand for heads dimension: [B, 1, T, head_dim/4] -> broadcast with [B, H, T, ...]
    row_angles = row_angles.unsqueeze(1)  # [B, 1, T, head_dim/4]
    col_angles = col_angles.unsqueeze(1)  # [B, 1, T, head_dim/4]

    # Split q, k into row-half and col-half
    q_row, q_col = q[..., :half_dim], q[..., half_dim:]
    k_row, k_col = k[..., :half_dim], k[..., half_dim:]

    # Apply 1D rotary to each half
    q_row = _apply_rotary_1d(q_row, row_angles)
    q_col = _apply_rotary_1d(q_col, col_angles)
    k_row = _apply_rotary_1d(k_row, row_angles)
    k_col = _apply_rotary_1d(k_col, col_angles)

    # Concatenate halves back and cast to original dtype
    q_out = torch.cat([q_row, q_col], dim=-1).to(q.dtype)
    k_out = torch.cat([k_row, k_col], dim=-1).to(k.dtype)

    return q_out, k_out


# =============================================================================
# Unit Test: RoPE Relative-Position Invariance
# =============================================================================
def test_rope_2d_relative_invariance():
    """
    Verify the defining property of RoPE: rotating q,k by the SAME coordinate
    offset leaves their dot product unchanged.

    If q has position (r1, c1) and k has position (r2, c2), then the dot product
    q_rot · k_rot depends only on (r1-r2, c1-c2), not on the absolute positions.

    This test shifts all coordinates by a constant offset and checks the dot
    product is invariant. This is the single most important correctness check
    in the whole codebase — do NOT proceed to full training if this fails.
    """
    torch.manual_seed(42)
    B, H, T, head_dim = 1, 4, 8, 64
    base = 10000.0

    q = torch.randn(B, H, T, head_dim)
    k = torch.randn(B, H, T, head_dim)

    # Original coordinates
    coords_orig = torch.tensor([[[0, 0], [0, 1], [1, 0], [1, 1],
                                  [2, 0], [2, 1], [3, 0], [3, 1]]])  # [1, 8, 2]

    # Shifted coordinates (same relative positions, different absolute)
    offset = torch.tensor([5, 7])
    coords_shifted = coords_orig + offset.unsqueeze(0).unsqueeze(0)

    # Apply RoPE with original coords
    q_rot_orig, k_rot_orig = apply_rope_2d(q, k, coords_orig, base=base)

    # Apply RoPE with shifted coords
    q_rot_shifted, k_rot_shifted = apply_rope_2d(q, k, coords_shifted, base=base)

    # Compute dot products: [B, H, T, T]
    dots_orig = torch.matmul(q_rot_orig, k_rot_orig.transpose(-2, -1))
    dots_shifted = torch.matmul(q_rot_shifted, k_rot_shifted.transpose(-2, -1))

    # They should be identical (relative positions unchanged)
    max_diff = (dots_orig - dots_shifted).abs().max().item()

    assert max_diff < 1e-4, (
        f"RoPE relative-position invariance FAILED! "
        f"Max dot-product difference: {max_diff:.6e} (should be < 1e-4). "
        f"DO NOT proceed to training until this is fixed."
    )
    print(f"[PASSED] RoPE 2D relative-position invariance test (max diff: {max_diff:.2e})")


if __name__ == "__main__":
    test_rope_2d_relative_invariance()
