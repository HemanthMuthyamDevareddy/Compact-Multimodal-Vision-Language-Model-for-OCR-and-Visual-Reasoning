"""
Unified Benchmark & Grounding Evaluator

Supports ScienceQA, TextVQA, AI2D, ChartQA, and counterfactual visual grounding checks
(Real Image vs Blank Image vs Mismatched Image) to verify visual reliance beyond text priors.
Loads both merged standalone `edited_llm` checkpoints and LoRA adapter checkpoints via VLM.from_checkpoint().
"""

import argparse
import os
import re
from typing import Any, List, Optional

import torch
from datasets import load_dataset
from PIL import Image
from tqdm import tqdm

from model.vlm import VLM
from eval_ocrbench import clean_prediction, normalized_levenshtein_similarity


def parse_mc_letter(pred: str) -> Optional[str]:
    """Extract multiple-choice option letter (A-E) cleanly from reasoning output."""
    low = pred.lower()
    m1 = re.search(r"final\s*answer\s*(?:is|:)?\s*\[?([a-e])\]?\b", low)
    if m1:
        return m1.group(1).upper()
    m2 = re.search(r"\banswer\s*(?:is|:)\s*\[?([a-e])\]?\b", low)
    if m2:
        return m2.group(1).upper()
    stripped = pred.strip()
    m3 = re.match(r"^\(?([A-Ea-e])\)?[\.\:\)\s]", stripped)
    return m3.group(1).upper() if m3 else None


def is_looping(text: str) -> bool:
    """Detect degenerate n-gram or suffix repetition loops."""
    words = text.split()
    if len(words) >= 10:
        ngrams = [tuple(words[i:i + 4]) for i in range(len(words) - 3)]
        if ngrams and (len(set(ngrams)) / len(ngrams)) < 0.65:
            return True
    for n in range(5, 25):
        if len(text) >= n * 3 and text.count(text[-n:]) >= 3:
            return True
    return False


def format_chat_prompt(prompt_text: str) -> str:
    return f"<|im_start|>user\n{prompt_text}<|im_end|>\n<|im_start|>assistant\n"


def evaluate_mc_dataset(
    model: VLM,
    items: List[Any],
    dataset_name: str,
    mode: str = "real",
    max_new_tokens: int = 128,
) -> dict:
    """Evaluate a multiple-choice benchmark under real, blank, or mismatched image conditions."""
    letters = ["A", "B", "C", "D", "E"]
    black_img = Image.new("RGB", (448, 448), (0, 0, 0))
    n = len(items)
    correct, loops, fmt_ok = 0, 0, 0

    for idx, item in enumerate(tqdm(items, desc=f"{dataset_name} ({mode})")):
        choices = item["choices"] if dataset_name == "science_qa" else item["options"]
        gt_idx = int(item["answer"])
        gt_letter = letters[gt_idx]

        if mode == "blank":
            img = black_img
        elif mode == "mismatch":
            img = items[(idx + 17) % n]["image"].convert("RGB")
        else:
            img = item["image"].convert("RGB")

        opts = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(choices))
        prompt_text = (
            f"<image>\nYou are an expert visual reasoning AI.\n\n"
            f"Question: {item['question']}\n\nOptions:\n{opts}\n\n"
            "Instruction: Provide concise step-by-step visual reasoning and state your final answer "
            "at the very end in the exact format 'Final Answer: [Letter]'."
        )
        pred = model.generate(
            image=img,
            prompt=format_chat_prompt(prompt_text),
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            do_sample=False,
        )
        correct += int(parse_mc_letter(pred) == gt_letter)
        loops += int(is_looping(pred))
        fmt_ok += int("final answer:" in pred.lower())

    return {
        "correct": correct,
        "total": n,
        "acc": round(correct / max(1, n), 4),
        "loop_rate": round(loops / max(1, n), 4),
        "fmt_rate": round(fmt_ok / max(1, n), 4),
    }


def evaluate_open_qa(model: VLM, items: List[Any], dataset_name: str, max_new_tokens: int = 64) -> dict:
    """Evaluate open-ended VQA/ChartQA using exact match, VQA accuracy, and ANLS."""
    n = len(items)
    exact_ok, vqa_sum, nls_sum, loops = 0, 0.0, 0.0, 0

    for item in tqdm(items, desc=dataset_name):
        img = item["image"].convert("RGB")
        q = item["question"] if dataset_name == "textvqa" else item["query"]
        prompt_text = (
            f"<image>\nQuestion: {q}\n"
            "Instruction: Look at the image and answer concisely at the end in the format 'Final Answer: [answer]'."
        )
        raw = model.generate(
            image=img,
            prompt=format_chat_prompt(prompt_text),
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            do_sample=False,
        )
        cleaned = clean_prediction(raw)
        if dataset_name == "textvqa":
            gts = [str(g) for g in item["answers"]]
            matches = sum(1 for g in gts if cleaned.strip().lower() == g.strip().lower())
            vqa_sum += min(1.0, matches / 3.0)
            exact_ok += int(matches > 0)
        else:
            raw_lbl = item["label"]
            gts = [str(l) for l in raw_lbl] if isinstance(raw_lbl, list) else [str(raw_lbl)]
            hit = any(cleaned.strip().lower() == g.strip().lower() for g in gts)
            exact_ok += int(hit)
            vqa_sum += int(hit)

        nls_sum += max(normalized_levenshtein_similarity(cleaned, g) for g in gts)
        loops += int(is_looping(raw))

    return {
        "vqa_acc": round(vqa_sum / max(1, n), 4),
        "exact_acc": round(exact_ok / max(1, n), 4),
        "nls": round(nls_sum / max(1, n), 4),
        "loop_rate": round(loops / max(1, n), 4),
        "total": n,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate VLM on Multimodal Benchmarks")
    parser.add_argument("--config", type=str, default="configs/model.yaml")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint dir (merged edited_llm or lora_adapters)")
    parser.add_argument("--dataset", type=str, default="science_qa", choices=["science_qa", "ai2d", "textvqa", "chartqa"])
    parser.add_argument("--limit", type=int, default=200, help="Number of examples (-1 for full split)")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--max-tiles", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=4)
    parser.add_argument("--grounding-check", action="store_true", help="Run blank & mismatched image ablations on MC tasks")
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    model = VLM.from_checkpoint(args.config, args.checkpoint, device=args.device, enable_lora=False)
    model.max_tiles = args.max_tiles
    model.vit_chunk_size = args.chunk_size
    model.eval()

    if args.dataset == "science_qa":
        ds = load_dataset("derek-thomas/ScienceQA", split="test").filter(lambda x: x["image"] is not None)
    elif args.dataset == "ai2d":
        ds = load_dataset("lmms-lab/ai2d", split="test")
    elif args.dataset == "textvqa":
        ds = load_dataset("lmms-lab/textvqa", split="validation")
    else:
        ds = load_dataset("HuggingFaceM4/ChartQA", split="test")

    if args.offset > 0:
        ds = ds.select(range(args.offset, len(ds)))
    if args.limit > 0:
        ds = ds.select(range(min(args.limit, len(ds))))
    items = list(ds)

    if args.dataset in ("science_qa", "ai2d"):
        real_res = evaluate_mc_dataset(model, items, args.dataset, mode="real")
        print(f"\n[{args.dataset} REAL] acc={real_res['acc']*100:.2f}% ({real_res['correct']}/{real_res['total']}), loops={real_res['loop_rate']*100:.2f}%, fmt={real_res['fmt_rate']*100:.2f}%")
        if args.grounding_check:
            blk_res = evaluate_mc_dataset(model, items, args.dataset, mode="blank")
            mis_res = evaluate_mc_dataset(model, items, args.dataset, mode="mismatch")
            gap = (real_res["acc"] - blk_res["acc"]) * 100
            print(f"[{args.dataset} BLANK] acc={blk_res['acc']*100:.2f}% (Real-Blank Gap = {gap:+.2f}%)")
            print(f"[{args.dataset} MISMATCH] acc={mis_res['acc']*100:.2f}%")
    else:
        res = evaluate_open_qa(model, items, args.dataset)
        print(f"\n[{args.dataset}] acc={res['vqa_acc']*100:.2f}%, NLS={res['nls']:.4f}, loops={res['loop_rate']*100:.2f}%")


if __name__ == "__main__":
    main()
