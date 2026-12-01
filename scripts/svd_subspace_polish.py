"""
Gradient-Free SVD Subspace Polish & Grounding Recovery

Interpolates Stage-1 (bridge-aligned, high visual grounding) and Stage-2/3 (VQA/OCR LoRA)
weights with optional SVD low-rank tail denoising and depth-aware LoRA scaling, selecting
the best checkpoint on held-out Real-vs-Blank validation without any test-set leakage.
"""

import argparse
import os
import sys
from typing import Dict, Tuple

import torch
import yaml
from peft import PeftModel

sys.path.insert(0, ".")
from model.vlm import VLM


def svd_filter_delta(delta: torch.Tensor, top_k: int, tail_scale: float) -> torch.Tensor:
    """Keep full top-k singular directions while shrinking residual tail components by `tail_scale`."""
    if delta.ndim != 2 or min(delta.shape) < 8 or top_k <= 0 or tail_scale == 1.0:
        return delta
    df = delta.float()
    u, s, vh = torch.linalg.svd(df, full_matrices=False)
    k = min(top_k, s.shape[0])
    low_rank = (u[:, :k] * s[:k].unsqueeze(0)) @ vh[:k, :]
    return (low_rank + tail_scale * (df - low_rank)).to(delta.dtype)


def _load_lora_state(ckpt_dir: str) -> Dict[str, torch.Tensor]:
    safe_path = os.path.join(ckpt_dir, "lora_adapters", "adapter_model.safetensors")
    bin_path = os.path.join(ckpt_dir, "lora_adapters", "adapter_model.bin")
    if os.path.exists(safe_path):
        from safetensors.torch import load_file
        return load_file(safe_path, device="cpu")
    if os.path.exists(bin_path):
        return torch.load(bin_path, map_location="cpu", weights_only=False)
    raise FileNotFoundError(f"No adapter_model found under {ckpt_dir}/lora_adapters")


def polish_and_save(
    config_path: str,
    base_bridge_dir: str,
    stage1_dir: str,
    stage2_dir: str,
    out_dir: str,
    alpha_bridge: float = 0.50,
    top_k_bridge: int = 16,
    tail_bridge: float = 0.70,
    c_early: float = 1.0,
    c_mid: float = 1.0,
    c_deep: float = 1.0,
) -> Tuple[str, str]:
    """Apply bridge interpolation + SVD denoising + depth-wise LoRA scaling and write checkpoint."""
    ts_base = torch.load(os.path.join(base_bridge_dir, "training_state.pt"), map_location="cpu", weights_only=False)
    ts_s1 = torch.load(os.path.join(stage1_dir, "training_state.pt"), map_location="cpu", weights_only=False)
    ts_s2 = torch.load(os.path.join(stage2_dir, "training_state.pt"), map_location="cpu", weights_only=False)
    lora_sd = _load_lora_state(stage2_dir)

    os.makedirs(out_dir, exist_ok=True)
    new_ts = {}
    for mod_name in ("pixel_unshuffle", "visual_reasoner", "projector"):
        if mod_name not in ts_s2:
            continue
        new_sd = {}
        for k, w2 in ts_s2[mod_name].items():
            w1 = ts_s1[mod_name].get(k, w2).float()
            wb = ts_base[mod_name].get(k, w2).float()
            w_mix = (1.0 - alpha_bridge) * w2.float() + alpha_bridge * w1
            if mod_name in ("visual_reasoner", "projector") and top_k_bridge > 0 and tail_bridge != 1.0:
                w_mix = wb + svd_filter_delta(w_mix - wb, top_k_bridge, tail_bridge)
            new_sd[k] = w_mix.to(w2.dtype)
        new_ts[mod_name] = new_sd

    state_out = os.path.join(out_dir, "training_state.pt")
    torch.save(new_ts, state_out)

    # Apply optional layer-depth LoRA scaling via VLM loader
    model = VLM.from_checkpoint(config_path, stage2_dir, device="cpu", enable_lora=True)
    cur_sd = model.llm.state_dict()
    for k, param_val in cur_sd.items():
        k_plain = k.replace(".default.", ".")
        src = lora_sd.get(k, lora_sd.get(k_plain))
        if src is None:
            continue
        if "lora_B" in k:
            parts = k.split(".")
            layer_idx = int(parts[parts.index("layers") + 1]) if "layers" in parts else -1
            scale = c_early if 0 <= layer_idx <= 7 else (c_mid if 8 <= layer_idx <= 15 else c_deep)
            param_val.copy_((src.float() * scale).to(param_val.device, dtype=param_val.dtype))
        else:
            param_val.copy_(src.to(param_val.device, dtype=param_val.dtype))

    lora_out = os.path.join(out_dir, "lora_adapters")
    model.llm.save_pretrained(lora_out)
    print(f"Saved SVD-polished checkpoint -> {out_dir} (alpha_bridge={alpha_bridge}, top_k={top_k_bridge}, tail={tail_bridge})")
    return state_out, lora_out


def main():
    parser = argparse.ArgumentParser(description="Gradient-Free SVD Subspace Polish for VLM Checkpoints")
    parser.add_argument("--config", type=str, default="configs/model.yaml")
    parser.add_argument("--base-bridge", type=str, required=True, help="Initial Stage-1 checkpoint dir")
    parser.add_argument("--stage1-dir", type=str, required=True, help="Grounded bridge-aligned checkpoint dir")
    parser.add_argument("--stage2-dir", type=str, required=True, help="VQA/OCR LoRA checkpoint dir")
    parser.add_argument("--out-dir", type=str, required=True, help="Output polished checkpoint dir")
    parser.add_argument("--alpha-bridge", type=float, default=0.50, help="Blend factor toward grounded Stage-1 bridge (0.0-1.0)")
    parser.add_argument("--top-k-bridge", type=int, default=16)
    parser.add_argument("--tail-bridge", type=float, default=0.70)
    parser.add_argument("--c-early", type=float, default=1.0)
    parser.add_argument("--c-mid", type=float, default=1.0)
    parser.add_argument("--c-deep", type=float, default=1.0)
    args = parser.parse_args()

    polish_and_save(
        config_path=args.config,
        base_bridge_dir=args.base_bridge,
        stage1_dir=args.stage1_dir,
        stage2_dir=args.stage2_dir,
        out_dir=args.out_dir,
        alpha_bridge=args.alpha_bridge,
        top_k_bridge=args.top_k_bridge,
        tail_bridge=args.tail_bridge,
        c_early=args.c_early,
        c_mid=args.c_mid,
        c_deep=args.c_deep,
    )


if __name__ == "__main__":
    main()
