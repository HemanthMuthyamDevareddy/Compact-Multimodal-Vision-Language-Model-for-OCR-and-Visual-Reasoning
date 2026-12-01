"""
Sanity Check: Shape Verification + RoPE Correctness + Zero-Init (Spec Section 8)

Run this BEFORE full training. Checks (in order):
  1. Shape test: random dummy image through full pipeline, assert every
     intermediate shape matches Section 3's contracts.
  2. RoPE correctness: verify relative-position invariance.
  3. Zero-init verification: confirm reasoner/projector output ≈ 0 at init.

If ANY check fails, do NOT proceed to training.
"""

import sys
import logging
import torch
import numpy as np
from PIL import Image

# Add project root to path
sys.path.insert(0, ".")

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def check_1_shapes():
    """
    Shape test: verify all intermediate tensor shapes through the vision pipeline.

    Creates a random dummy image, runs it through tiling → ViT → pixel_unshuffle →
    combine → reasoner → projector, and asserts shapes at each stage.
    """
    logger.info("\n" + "=" * 60)
    logger.info("CHECK 1: Shape Verification")
    logger.info("=" * 60)

    from model.tiling import dynamic_tile
    from model.pixel_unshuffle import PixelUnshuffleCompressor
    from model.visual_reasoner import VisualReasoner
    from model.projector import SwiGLUProjector
    from model.attention_mask import build_windowed_attention_mask

    D_VIT = 1024
    TILE_SIZE = 448
    PATCH_GRID = 32
    TOKENS_PER_TILE = 256  # 16*16 after unshuffle

    # Create a random test image (not too large to avoid memory issues)
    dummy_image = Image.fromarray(
        np.random.randint(0, 255, (800, 1200, 3), dtype=np.uint8)
    )

    # --- Step 1: Tiling ---
    result = dynamic_tile(dummy_image, max_tiles=12, tile_size=TILE_SIZE)

    macro = result["macro"]
    micro = result["micro"]
    coords = result["coords"]
    grid_shape = result["grid_shape"]
    N = micro.shape[0]

    assert macro.shape == (3, TILE_SIZE, TILE_SIZE), \
        f"Macro shape: {macro.shape}, expected (3, {TILE_SIZE}, {TILE_SIZE})"
    assert micro.shape[0] == grid_shape[0] * grid_shape[1], \
        f"Micro tile count: {micro.shape[0]}, expected {grid_shape[0]*grid_shape[1]}"
    assert micro.shape[1:] == (3, TILE_SIZE, TILE_SIZE), \
        f"Micro tile shape: {micro.shape[1:]}"
    assert len(coords) == N, \
        f"Coords length: {len(coords)}, expected {N}"

    logger.info(f"  [OK] Tiling: grid={grid_shape}, N={N} micro tiles")
    logger.info(f"    macro: {macro.shape}, micro: {micro.shape}")

    # --- Step 2: Simulate ViT output ---
    # (Don't actually load InternViT — just verify shape contracts)
    total_tiles = 1 + N  # macro + micro
    vit_output = torch.randn(total_tiles, PATCH_GRID * PATCH_GRID, D_VIT)
    logger.info(f"  [OK] ViT output (simulated): {vit_output.shape}")
    assert vit_output.shape == (total_tiles, 1024, D_VIT)

    # --- Step 3: Pixel Unshuffle ---
    unshuffle = PixelUnshuffleCompressor(d_vit=D_VIT, patch_grid=PATCH_GRID)
    compressed = unshuffle(vit_output)
    assert compressed.shape == (total_tiles, TOKENS_PER_TILE, D_VIT), \
        f"Compressed shape: {compressed.shape}, expected ({total_tiles}, {TOKENS_PER_TILE}, {D_VIT})"
    logger.info(f"  [OK] Pixel unshuffle: {vit_output.shape} -> {compressed.shape}")

    # --- Step 4: Sequence Combination ---
    macro_tokens = compressed[0:1]  # [1, 256, D]
    micro_tokens = compressed[1:]   # [N, 256, D]
    combined = torch.cat(
        [macro_tokens, micro_tokens.reshape(1, N * TOKENS_PER_TILE, -1)],
        dim=1,
    )
    T = TOKENS_PER_TILE + N * TOKENS_PER_TILE
    assert combined.shape == (1, T, D_VIT), \
        f"Combined shape: {combined.shape}, expected (1, {T}, {D_VIT})"
    logger.info(f"  [OK] Sequence combination: T={T} tokens (256 macro + {N}x256 micro)")

    # Build coords
    coord_list = [(-1, -1)] * TOKENS_PER_TILE  # macro
    for (r, c) in coords:
        coord_list.extend([(r, c)] * TOKENS_PER_TILE)
    coords_tensor = torch.tensor(coord_list, dtype=torch.long).unsqueeze(0)
    assert coords_tensor.shape == (1, T, 2), \
        f"Coords shape: {coords_tensor.shape}, expected (1, {T}, 2)"
    logger.info(f"  [OK] Coords tensor: {coords_tensor.shape}")

    # --- Step 5: Attention Mask ---
    attn_mask = build_windowed_attention_mask(
        coords=coords,
        grid_shape=grid_shape,
        num_macro_tokens=TOKENS_PER_TILE,
        tokens_per_tile=TOKENS_PER_TILE,
    )
    assert attn_mask.shape == (T, T), \
        f"Attention mask shape: {attn_mask.shape}, expected ({T}, {T})"
    logger.info(f"  [OK] Attention mask: {attn_mask.shape}")

    # --- Step 6: Visual Reasoner ---
    reasoner = VisualReasoner(dim=D_VIT, num_layers=2, num_heads=16)
    reasoned = reasoner(combined, coords_tensor, attn_mask)
    assert reasoned.shape == combined.shape, \
        f"Reasoner output: {reasoned.shape}, expected {combined.shape}"
    logger.info(f"  [OK] Visual reasoner: {combined.shape} -> {reasoned.shape}")

    # --- Step 7: Projector ---
    D_LLM = 2048  # Qwen3-1.7B hidden size (D_llm)
    projector = SwiGLUProjector(d_vit=D_VIT, d_llm=D_LLM, hidden_mult=4)
    projected = projector(reasoned)
    assert projected.shape == (1, T, D_LLM), \
        f"Projector output: {projected.shape}, expected (1, {T}, {D_LLM})"
    logger.info(f"  [OK] Projector: {reasoned.shape} -> {projected.shape}")

    logger.info("\n  [PASSED] ALL SHAPE CHECKS")
    return True


def check_2_rope_correctness():
    """
    RoPE correctness: verify relative-position invariance.

    This is the single most important correctness check in the whole codebase.
    """
    logger.info("\n" + "=" * 60)
    logger.info("CHECK 2: RoPE 2D Correctness")
    logger.info("=" * 60)

    from model.rope_2d import test_rope_2d_relative_invariance

    try:
        test_rope_2d_relative_invariance()
        logger.info("  [PASSED] RoPE 2D CORRECTNESS")
        return True
    except AssertionError as e:
        logger.error(f"  [FAILED] RoPE 2D CORRECTNESS: {e}")
        return False


def check_3_zero_init():
    """
    Zero-init verification: confirm reasoner/projector output ≈ 0 at initialization.
    """
    logger.info("\n" + "=" * 60)
    logger.info("CHECK 3: Zero-Init Verification")
    logger.info("=" * 60)

    from model.visual_reasoner import VisualReasoner
    from model.projector import SwiGLUProjector

    D_VIT = 1024
    D_LLM = 3584

    # Check reasoner (output projections are zero-initialized with non-zero gamma=0.1)
    reasoner = VisualReasoner(dim=D_VIT, num_layers=2, num_heads=16, gamma_init=0.1)
    reasoner_check = reasoner.verify_zero_init()

    all_zero = True
    for layer_name, info in reasoner_check.items():
        status = "[OK]" if info["is_zero"] else "[FAIL]"
        logger.info(
            f"  {status} Reasoner {layer_name}: "
            f"o_proj_norm={info.get('o_proj_norm', 0.0):.2e}, "
            f"down_proj_norm={info['down_proj_norm']:.2e}, "
            f"gamma_attn={info['gamma_attn']:.2e}, "
            f"gamma_mlp={info['gamma_mlp']:.2e}"
        )
        if not info["is_zero"]:
            all_zero = False

    # Check projector
    projector = SwiGLUProjector(d_vit=D_VIT, d_llm=D_LLM, hidden_mult=4)
    proj_check = projector.verify_zero_init()
    status = "[OK]" if proj_check["is_zero"] else "[FAIL]"
    logger.info(
        f"  {status} Projector W_down norm: {proj_check['w_down_norm']:.2e}"
    )
    if not proj_check["is_zero"]:
        all_zero = False

    # Verify output norms are ≈ 0 with random input
    dummy_input = torch.randn(1, 256, D_VIT)
    dummy_coords = torch.zeros(1, 256, 2, dtype=torch.long)

    with torch.no_grad():
        reasoner_out = reasoner(dummy_input, dummy_coords)
        # Residual should be ≈ input (identity at init)
        residual_diff = (reasoner_out - dummy_input).norm().item()
        logger.info(f"  Reasoner residual diff from identity: {residual_diff:.2e}")
        assert residual_diff < 1e-4, f"Reasoner not identity at init! diff={residual_diff}"

    if all_zero:
        logger.info("  [PASSED] ZERO-INIT VERIFICATION")
    else:
        logger.error("  [FAILED] ZERO-INIT VERIFICATION")

    return all_zero


def main():
    logger.info("=" * 60)
    logger.info("VLM SANITY CHECKS - Run before full training")
    logger.info("=" * 60)

    results = {}

    # Check 1: Shapes
    results["shapes"] = check_1_shapes()

    # Check 2: RoPE
    results["rope"] = check_2_rope_correctness()

    # Check 3: Zero-init
    results["zero_init"] = check_3_zero_init()

    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("SUMMARY")
    logger.info("=" * 60)

    all_passed = True
    for name, passed in results.items():
        status = "[PASSED]" if passed else "[FAILED]"
        logger.info(f"  {name}: {status}")
        if not passed:
            all_passed = False

    if all_passed:
        logger.info("\n[PASSED] ALL CHECKS PASSED - safe to proceed to training")
    else:
        logger.error(
            "\n[FAILED] SOME CHECKS FAILED - DO NOT proceed to training until fixed"
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
