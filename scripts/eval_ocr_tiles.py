"""
Multi-Tile OCR Golden-Set Evaluator (2, 4, 8, 12 Tiles)

Evaluates a trained VLM checkpoint across increasing dynamic-tiling budgets
[2, 4, 8, 12] on balanced compact golden sets (rather than full multi-thousand
test splits) using VLM.from_checkpoint() and native vlm-project evaluators.
"""

import argparse
import io
import json
import os
import sys
import time
from collections import defaultdict
from typing import Dict, List

import torch
from datasets import load_dataset
from PIL import Image

sys.path.insert(0, ".")
from eval_benchmarks import format_chat_prompt, is_looping
from eval_ocrbench import (
    build_ocrbench_prompt,
    check_ocrbench_correctness,
    clean_prediction,
    normalized_levenshtein_similarity,
)
from model.vlm import VLM


def _decode_pil(entry: dict) -> Image.Image:
    if "image" in entry and entry["image"] is not None:
        return entry["image"].convert("RGB")
    if "jpeg" in entry:
        return Image.open(io.BytesIO(entry["jpeg"])).convert("RGB")
    raise ValueError("Sample contains neither 'image' nor 'jpeg'")


def load_stratified_ocrbench(per_cat: int = 10, cache_path: str = "") -> List[dict]:
    """Load or cache a balanced stratified OCRBench golden subset (per_cat per category)."""
    if cache_path and os.path.exists(cache_path):
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    ds = load_dataset("echo840/OCRBench", split="test")
    buckets = defaultdict(list)
    for item in ds:
        qt = item["question_type"]
        if len(buckets[qt]) < per_cat:
            buf = io.BytesIO()
            item["image"].convert("RGB").save(buf, format="JPEG", quality=92)
            ans = item["answer"] if isinstance(item["answer"], list) else [item["answer"]]
            buckets[qt].append({
                "jpeg": buf.getvalue(),
                "question": item["question"],
                "question_type": qt,
                "answers": [str(a) for a in ans],
            })
    subset = []
    for qt in sorted(buckets.keys()):
        subset.extend(buckets[qt])
    if cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        torch.save(subset, cache_path)
    return subset


def eval_tile_budget(
    model: VLM,
    ocr_items: List[dict],
    tvqa_items: List[dict],
    chart_items: List[dict],
    max_tiles: int,
    chunk_size: int = 3,
) -> Dict[str, object]:
    model.max_tiles = max_tiles
    model.vit_chunk_size = chunk_size
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    off_ok, str_ok, nls_sum, loops, fmt_ok = 0, 0, 0.0, 0, 0
    cat_stats = defaultdict(lambda: [0, 0, 0.0, 0])

    # 1. Stratified OCRBench golden subset
    for idx, item in enumerate(ocr_items):
        img = _decode_pil(item)
        qt = item["question_type"]
        answers = item["answers"]
        prompt = build_ocrbench_prompt(item["question"], qt)
        try:
            raw = model.generate(img, prompt, max_new_tokens=96, do_sample=False)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            raw = ""

        cleaned = clean_prediction(raw)
        is_str = any(cleaned.strip().lower() == a.strip().lower() for a in answers)
        is_off, _ = check_ocrbench_correctness(cleaned, raw, answers, qt)
        nls = max(normalized_levenshtein_similarity(cleaned, a) for a in answers) if answers else 0.0

        str_ok += int(is_str)
        off_ok += int(is_off)
        nls_sum += nls
        loops += int(is_looping(raw))
        fmt_ok += int("final answer:" in raw.lower())
        cat_stats[qt][0] += int(is_str)
        cat_stats[qt][1] += int(is_off)
        cat_stats[qt][2] += nls
        cat_stats[qt][3] += 1
        if (idx + 1) % 25 == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()

    n_ocr = max(1, len(ocr_items))

    # 2. Golden TextVQA (if supplied)
    tv_vqa, tv_nls, tv_lp = 0.0, 0.0, 0
    for idx, item in enumerate(tvqa_items):
        img = _decode_pil(item)
        prompt = format_chat_prompt(
            f"<image>\nQuestion: {item['question']}\nInstruction: Look at the image and answer concisely at the end in the format 'Final Answer: [answer]'."
        )
        try:
            raw = model.generate(img, prompt, max_new_tokens=64, do_sample=False)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            raw = ""
        cleaned = clean_prediction(raw)
        gts = [str(g) for g in item["answers"]]
        tv_vqa += min(1.0, sum(1 for g in gts if cleaned.strip().lower() == g.strip().lower()) / 3.0)
        tv_nls += max(normalized_levenshtein_similarity(cleaned, g) for g in gts)
        tv_lp += int(is_looping(raw))
        if (idx + 1) % 25 == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()

    n_tv = max(1, len(tvqa_items))

    # 3. Golden ChartQA (if supplied)
    ch_ok, ch_nls, ch_lp = 0, 0.0, 0
    for idx, item in enumerate(chart_items):
        img = _decode_pil(item)
        prompt = format_chat_prompt(
            f"<image>\nQuestion: {item['query']}\nInstruction: Concise reasoning then 'Final Answer: [answer]'."
        )
        try:
            raw = model.generate(img, prompt, max_new_tokens=64, do_sample=False)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            raw = ""
        cleaned = clean_prediction(raw)
        gts = [str(g) for g in item["answers"]]
        ch_ok += int(any(cleaned.strip().lower() == g.strip().lower() for g in gts))
        ch_nls += max(normalized_levenshtein_similarity(cleaned, g) for g in gts)
        ch_lp += int(is_looping(raw))
        if (idx + 1) % 25 == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()

    n_ch = max(1, len(chart_items))
    vram_peak = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
    dt = time.time() - t0

    res = {
        "max_tiles": max_tiles,
        "peak_vram_mb": round(vram_peak, 1),
        "elapsed_sec": round(dt, 1),
        "ocrbench_golden": {
            "n": len(ocr_items),
            "official_acc": round(off_ok / n_ocr, 4),
            "strict_acc": round(str_ok / n_ocr, 4),
            "nls": round(nls_sum / n_ocr, 4),
            "loop_rate": round(loops / n_ocr, 4),
            "fmt_rate": round(fmt_ok / n_ocr, 4),
            "by_category": {
                k: {"official_acc": round(v[1] / v[3], 4), "strict_acc": round(v[0] / v[3], 4), "nls": round(v[2] / v[3], 4), "n": v[3]}
                for k, v in sorted(cat_stats.items())
            },
        },
        "textvqa_golden": {
            "n": len(tvqa_items),
            "vqa_acc": round(tv_vqa / n_tv, 4),
            "nls": round(tv_nls / n_tv, 4),
            "loop_rate": round(tv_lp / n_tv, 4),
        } if tvqa_items else None,
        "chartqa_golden": {
            "n": len(chart_items),
            "acc": round(ch_ok / n_ch, 4),
            "nls": round(ch_nls / n_ch, 4),
            "loop_rate": round(ch_lp / n_ch, 4),
        } if chart_items else None,
    }
    print(
        f"[tiles={max_tiles:>2}] OCRBench({len(ocr_items)}): off={off_ok/n_ocr*100:.1f}% strict={str_ok/n_ocr*100:.1f}% NLS={nls_sum/n_ocr:.4f} | "
        f"TVQA({len(tvqa_items)}): VQA={tv_vqa/n_tv*100:.1f}% NLS={tv_nls/n_tv:.4f} | "
        f"ChartQA({len(chart_items)}): acc={ch_ok/n_ch*100:.1f}% NLS={ch_nls/n_ch:.4f} | vram={vram_peak:.0f}MB | {dt:.0f}s",
        flush=True,
    )
    return res


def main():
    parser = argparse.ArgumentParser(description="Evaluate OCR across [2, 4, 8, 12] tiles on golden validation sets")
    parser.add_argument("--config", type=str, default="configs/model.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--tiles", type=int, nargs="+", default=[2, 4, 8, 12])
    parser.add_argument("--ocr-per-cat", type=int, default=10, help="Stratified OCRBench items per category (10 -> 100 total)")
    parser.add_argument("--ocr-cache", type=str, default="", help="Optional cache path for stratified OCRBench subset")
    parser.add_argument("--golden-cache", type=str, default="", help="Optional goldilocks_val_200.pt cache for TextVQA & ChartQA")
    parser.add_argument("--golden-limit", type=int, default=100, help="Max items from TextVQA/ChartQA golden sets")
    parser.add_argument("--chunk-size", type=int, default=3)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--output", type=str, default="ocr_tiles_report.json")
    args = parser.parse_args()

    model = VLM.from_checkpoint(args.config, args.checkpoint, device=args.device, enable_lora=False)
    model.eval()

    ocr_items = load_stratified_ocrbench(per_cat=args.ocr_per_cat, cache_path=args.ocr_cache)
    tvqa_items, chart_items = [], []
    if args.golden_cache and os.path.exists(args.golden_cache):
        gd = torch.load(args.golden_cache, map_location="cpu", weights_only=False)
        tvqa_items = gd.get("val_tvqa", [])[:args.golden_limit]
        chart_items = gd.get("val_chart", [])[:args.golden_limit]

    print(
        f"Evaluating tiles={args.tiles} | OCRBench={len(ocr_items)} ({args.ocr_per_cat}/cat) | "
        f"TextVQA={len(tvqa_items)} | ChartQA={len(chart_items)}",
        flush=True,
    )

    results = {}
    for mt in args.tiles:
        results[str(mt)] = eval_tile_budget(
            model, ocr_items, tvqa_items, chart_items, max_tiles=mt, chunk_size=args.chunk_size
        )
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"Saved multi-tile report -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
