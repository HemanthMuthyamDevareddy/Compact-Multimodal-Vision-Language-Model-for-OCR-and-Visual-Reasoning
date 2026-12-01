"""
Merge LoRA Adapters into Standalone HuggingFace LLM Directory

Loads base LLM + `checkpoint/lora_adapters/`, merges with `merge_and_unload()`,
saves standalone `checkpoint/edited_llm/`, and verifies strict loading via VLM.from_checkpoint().
"""

import argparse
import os
import sys

import torch
import yaml
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, ".")
from model.qlora_utils import setup_tokenizer
from model.vlm import VLM, _resolve_llm_dtype


def merge_checkpoint(config_path: str, checkpoint_dir: str, precision: str = "fp16", verify: bool = True) -> str:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    llm_cfg = cfg["llm"]
    base_name = llm_cfg["model_name"]
    image_token = llm_cfg.get("image_token", "<image>")
    lora_dir = os.path.join(checkpoint_dir, "lora_adapters")
    out_llm_dir = os.path.join(checkpoint_dir, "edited_llm")

    if not os.path.isdir(lora_dir):
        raise FileNotFoundError(f"Expected lora_adapters directory at {lora_dir}")

    dtype = _resolve_llm_dtype(precision)
    print(f"Merging {base_name} + {lora_dir} in {dtype}...")

    tok = setup_tokenizer(base_name, image_token)
    base_llm = AutoModelForCausalLM.from_pretrained(base_name, dtype=dtype, trust_remote_code=True)
    if len(tok) > base_llm.get_input_embeddings().weight.shape[0]:
        base_llm.resize_token_embeddings(len(tok))

    merged = PeftModel.from_pretrained(base_llm, lora_dir).merge_and_unload()
    merged.to(dtype=dtype)
    os.makedirs(out_llm_dir, exist_ok=True)
    merged.save_pretrained(out_llm_dir)
    tok.save_pretrained(out_llm_dir)
    print(f"Saved merged standalone LLM + tokenizer -> {out_llm_dir}")

    if verify:
        del merged, base_llm
        vlm = VLM.from_checkpoint(config_path, checkpoint_dir, device="cpu", dtype=dtype)
        print(f"Verified strict VLM.from_checkpoint load on {checkpoint_dir} (d_llm={vlm.projector.d_llm}).")

    return out_llm_dir


def main():
    parser = argparse.ArgumentParser(description="Merge LoRA adapters into standalone edited_llm")
    parser.add_argument("--config", type=str, default="configs/model.yaml")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint dir containing lora_adapters/ & training_state.pt")
    parser.add_argument("--precision", type=str, default="fp16", choices=["fp16", "bf16", "fp32"])
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args()

    merge_checkpoint(args.config, args.checkpoint, precision=args.precision, verify=not args.no_verify)


if __name__ == "__main__":
    main()
