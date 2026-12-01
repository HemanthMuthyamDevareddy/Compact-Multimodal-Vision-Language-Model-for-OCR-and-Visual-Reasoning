"""
OCRBench Evaluation Script
Evaluates the VLM on the comprehensive OCRBench benchmark (1,000 human-verified questions)
across 10 core OCR tasks:
  1. Regular Text Recognition
  2. Irregular Text Recognition
  3. Artistic Text Recognition
  4. Handwriting Recognition
  5. Digit String Recognition
  6. Non-Semantic Text Recognition
  7. Scene Text-centric VQA
  8. Doc-oriented VQA
  9. Key Information Extraction
  10. Handwritten Mathematical Expression Recognition

Dataset: echo840/OCRBench (loaded automatically via HuggingFace datasets)
"""

import argparse
import json
import os
import re
from collections import defaultdict
from typing import List, Union

import torch
from datasets import load_dataset
from tqdm import tqdm
from model.vlm import VLM

def levenshtein_distance(s1: str, s2: str) -> int:
    """Computes Levenshtein edit distance with pure-Python fallback."""
    try:
        import Levenshtein  # type: ignore
        return Levenshtein.distance(s1, s2)
    except ImportError:
        pass

    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)

    previous_row = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row

    return previous_row[-1]


def normalized_levenshtein_similarity(pred: str, target: str) -> float:
    """Computes Normalized Levenshtein Similarity in [0, 1]."""
    if not pred and not target:
        return 1.0
    if not pred or not target:
        return 0.0
    pred = pred.strip().lower()
    target = target.strip().lower()
    dist = levenshtein_distance(pred, target)
    max_len = max(len(pred), len(target))
    return max(0.0, 1.0 - (dist / max_len))



STOP_SEQUENCES = [
    "<end_of_sentence>",
    "</end_of_sentence>",
    "<|end_of_sentence|>",
    "<|im_end|>",
    "<|im_start|>",
    "<|endoftext|>",
    "</s>",
    "<eos>",
]


def clean_prediction(pred: str) -> str:
    """
    Post-processes reasoning + answer prediction to extract the concise final answer:
    1. Looks for 'Final Answer: ...' or 'Answer: ...' at the end of reasoning.
    2. Falls back to the last non-empty line.
    3. Truncates at any <end_of_sentence> or EOS token sequence.
    """
    text = pred.strip()

    # Truncate at stop token sequence
    for stop_seq in STOP_SEQUENCES:
        if stop_seq.lower() in text.lower():
            idx = text.lower().find(stop_seq.lower())
            text = text[:idx].strip()

    # Try extracting "Final Answer: [text]" or "Answer: [text]"
    extracted = None
    
    # Priority 1: Explicit 'Final Answer: ...'
    final_matches = list(re.finditer(r"(?i)(?:final\s+answer|the\s+final\s+answer\s+is|correct\s+answer\s+is)\s*[:\-]\s*([^\n\r]+)", text))
    for m in reversed(final_matches):
        val = m.group(1).strip()
        val = re.sub(r"(?i)^(?:final\s+answer|answer)\s*[:\-]\s*", "", val).strip()
        if val and not val.lower().startswith("assistant:"):
            extracted = val
            break

    # Priority 2: Generic 'Answer: ...'
    if not extracted:
        ans_matches = list(re.finditer(r"(?i)(?:^|\n)\s*(?:the\s+)?answer\s*[:\-]\s*([^\n\r]+)", text))
        for m in reversed(ans_matches):
            val = m.group(1).strip()
            val = re.sub(r"(?i)^(?:final\s+answer|answer)\s*[:\-]\s*", "", val).strip()
            if val and not val.lower().startswith("assistant:"):
                extracted = val
                break

    # Priority 3: Last non-empty line
    if not extracted:
        lines = [line.strip() for line in text.split("\n") if line.strip() and not line.lower().startswith("assistant:")]
        if lines:
            extracted = lines[-1]

    text = extracted or text

    # Clean up prefixes and quotes on the extracted answer
    prefixes = [
        r"^(?:the\s+)?(?:answer|text|word|number|formula|value)\s*(?:is|written|in\s+the\s+image\s+is)?\s*[:\-]?\s*",
        r"^(?:it\s+is|it's|it\s+says|i\s+can\s+see)\s*[:\-]?\s*",
    ]
    for p in prefixes:
        text = re.sub(p, "", text, flags=re.IGNORECASE).strip()

    text = re.sub(r"^[`'\"\.\,\:\-]+|[`'\"\.\,\:\-]+$", "", text).strip()
    return text


def build_ocrbench_prompt(question: str, question_type: str) -> str:
    """
    Constructs a prompt instructing the model to provide step-by-step visual reasoning
    based strictly on what it visually sees in the image, and then conclude with the final answer.
    """
    question_clean = question.strip()

    # System instruction
    system_block = (
        "<|im_start|>system\n"
        "You are an expert visual reasoning and Optical Character Recognition (OCR) AI assistant. "
        "Your task is to carefully inspect the image and give the answer of what you visually see in the image. "
        "Do not hallucinate, assume, or invent information not visibly present. Never guess multiple-choice letters (like 'A' or 'B'). "
        "First, provide your step-by-step visual reasoning and observation of what you see. "
        "Then, conclude with your final answer on the last line in the exact format: 'Final Answer: [your answer]'.<|im_end|>\n"
    )

    # Task-tailored few-shot demonstrations with visual observations & reasoning
    if "Mathematical Expression" in question_type:
        few_shots = (
            "<|im_start|>user\n"
            "Please write out the expression of the formula in the image using LaTeX format.\n"
            "Instruction: Look at the image, give your visual reasoning of what you see, and give the final formula in LaTeX.<|im_end|>\n"
            "<|im_start|>assistant\n"
            "Visual Observation & Reasoning: Looking closely at the image, I see a mathematical formula written in black ink. On the left is the variable 'x' followed by an equals sign. The right side is a fraction with '-b \\pm \\sqrt{b^2 - 4ac}' in the numerator and '2a' in the denominator.\n"
            "Final Answer: x = \\frac{-b \\pm \\sqrt{b^2 - 4ac}}{2a}<|im_end|>\n"
        )
        instruction = "Give the answer of what you visually see in the image. First provide your step-by-step reasoning describing the mathematical symbols you see, then state the exact formula in LaTeX at the end in the format 'Final Answer: [LaTeX]'."
    elif "Recognition" in question_type:
        few_shots = (
            "<|im_start|>user\n"
            "what is written in the image?\n"
            "Instruction: Look at the image, give your visual reasoning of what you see, and give the answer.<|im_end|>\n"
            "<|im_start|>assistant\n"
            "Visual Observation & Reasoning: In this image, there is a red sign with white printed text. Reading the visible characters from left to right, I see the capital letters 'S', 'T', 'O', and 'P'.\n"
            "Final Answer: STOP<|im_end|>\n"
        )
        instruction = "Give the answer of what you visually see in the image. First provide your step-by-step reasoning describing the text and characters you see, then state the final transcribed text at the end in the format 'Final Answer: [text]'."
    elif "Doc-oriented" in question_type or "Key Information" in question_type:
        few_shots = (
            "<|im_start|>user\n"
            "What is the invoice total?\n"
            "Instruction: Look at the document, give your visual reasoning of what you see, and give the answer.<|im_end|>\n"
            "<|im_start|>assistant\n"
            "Visual Observation & Reasoning: Scanning the document from top to bottom, I locate the billing section near the bottom right. Next to the bold printed label 'Total Due', the numeric amount visible is '$450.00'.\n"
            "Final Answer: $450.00<|im_end|>\n"
        )
        instruction = "Give the answer of what you visually see in the image. First provide your step-by-step reasoning describing where and what you see in the document, then state the final answer at the end in the format 'Final Answer: [answer]'."
    else:
        # Scene Text-centric VQA
        few_shots = (
            "<|im_start|>user\n"
            "What brand name is on the billboard?\n"
            "Instruction: Look at the scene, give your visual reasoning of what you see, and give the answer.<|im_end|>\n"
            "<|im_start|>assistant\n"
            "Visual Observation & Reasoning: In the center of the image, there is a large blue billboard above a building. Across the middle of the billboard, the four white letters spell 'SONY'.\n"
            "Final Answer: SONY<|im_end|>\n"
        )
        instruction = "Give the answer of what you visually see in the image. First provide your step-by-step reasoning describing what you see, then state the final answer at the end in the format 'Final Answer: [answer]'."

    # Final query block
    target_block = (
        f"<|im_start|>user\n"
        f"<image>\n{question_clean}\n"
        f"Instruction: {instruction}<|im_end|>\n"
        f"<|im_start|>assistant\n"
        f"Visual Observation & Reasoning:"
    )

    full_prompt = system_block + few_shots + target_block
    return full_prompt





def check_ocrbench_correctness(clean_pred: str, raw_pred: str, answers: List[str], question_type: str) -> tuple[bool, str]:
    """
    Evaluates OCR correctness:
    1. Phase 1: Checks the clean direct prediction.
    2. Phase 2 (Fallback): If clean prediction didn't match (e.g. model didn't follow
       instruction and rambled), performs a regex search across the raw model output.
       If the answer is present in raw output, awards marks!

    Returns:
        (is_correct: bool, match_type: str)
    """
    if not answers:
        return False, "no_gt"

    pred_norm = clean_pred.strip().lower()
    raw_norm = raw_pred.strip().lower()

    # Strip stop tokens from raw output for clean regex searching
    for stop_seq in STOP_SEQUENCES:
        raw_norm = raw_norm.replace(stop_seq.lower(), " ")

    # =========================================================================
    # Phase 1: Clean Prediction Matching
    # =========================================================================
    for ans in answers:
        if not ans:
            continue
        ans_norm = str(ans).strip().lower()

        # Exact match on clean
        if pred_norm == ans_norm:
            return True, "exact_match"

        # LaTeX formula match on clean
        if "Mathematical Expression" in question_type:
            ans_math = "".join(ans_norm.split())
            pred_math = "".join(pred_norm.split())
            if ans_math == pred_math or ans_math in pred_math:
                return True, "math_clean_match"
            continue

        # Whole-word / boundary inclusion on clean
        if len(ans_norm) <= 2:
            if re.search(r'\b' + re.escape(ans_norm) + r'\b', pred_norm):
                return True, "short_word_clean_match"
        else:
            if ans_norm in pred_norm:
                return True, "inclusion_clean_match"

    # =========================================================================
    # Phase 2: Raw Output Regex Search (User requirement for rambling models)
    # =========================================================================
    for ans in answers:
        if not ans:
            continue
        ans_norm = str(ans).strip().lower()

        # Math in raw
        if "Mathematical Expression" in question_type:
            ans_math = "".join(ans_norm.split())
            raw_math = "".join(raw_norm.split())
            if ans_math in raw_math:
                return True, "raw_math_regex_match"
            continue

        # Regex search for answer in raw output
        # For single characters or 1-2 digits, require word boundary: \b<ans>\b
        if len(ans_norm) <= 2:
            pattern = r'(?i)\b' + re.escape(ans_norm) + r'\b'
            if re.search(pattern, raw_norm):
                return True, "raw_regex_boundary_match"
        else:
            # Word boundary regex search first
            pattern = r'(?i)(?:\b|(?<=[^a-zA-Z0-9]))' + re.escape(ans_norm) + r'(?:\b|(?=[^a-zA-Z0-9]))'
            if re.search(pattern, raw_norm):
                return True, "raw_regex_word_match"
            # Substring in raw
            if ans_norm in raw_norm:
                return True, "raw_substring_match"

    return False, "no_match"



def load_model(config_path: str, checkpoint_path: str, device_str: str, chunk_size: int = 4, max_tiles: int = 8) -> VLM:
    """Load a trained VLM checkpoint (merged edited_llm or base + lora_adapters)."""
    print(f"\n[1/2] Loading VLM checkpoint from {checkpoint_path} (config={config_path})...")
    model = VLM.from_checkpoint(
        config_path=config_path,
        checkpoint_dir=checkpoint_path,
        device=device_str,
        enable_lora=False,
    )
    model.vit_chunk_size = max(1, int(chunk_size))
    if max_tiles > 0:
        model.max_tiles = int(max_tiles)

    # Report stop tokens configured in tokenizer
    vocab = model.tokenizer.get_vocab() if hasattr(model.tokenizer, "get_vocab") else {}
    for tok_candidate in STOP_SEQUENCES:
        if tok_candidate in vocab:
            tid = vocab[tok_candidate]
            if hasattr(model.tokenizer, "all_special_ids") and tid not in model.tokenizer.all_special_ids:
                print(f"  -> Stop token available '{tok_candidate}' (id={tid})")

    model.eval()
    print(f"[2/2] Deployed on {next(model.projector.parameters()).device} (max_tiles={model.max_tiles}, vit_chunk_size={model.vit_chunk_size}).")
    return model


def main():
    parser = argparse.ArgumentParser(description="Evaluate VLM on OCRBench (echo840/OCRBench)")
    parser.add_argument("--config", type=str, default="configs/model.yaml", help="Path to model config")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/stage3/final", help="Path to checkpoint directory")
    parser.add_argument("--limit", type=int, default=-1, help="Limit number of samples to evaluate (-1 for full 1000)")
    parser.add_argument("--offset", type=int, default=0, help="Skip the first N samples")
    parser.add_argument("--category", type=str, default="", help="Filter by question_type (e.g. 'Regular Text Recognition')")
    parser.add_argument("--max-tiles", type=int, default=8, help="Max micro tiles for high-res OCR (default: 8)")
    parser.add_argument("--chunk-size", type=int, default=4, help="ViT tile chunk size to cap peak VRAM (default: 4)")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device to run on (e.g. cuda:0, cpu)")
    parser.add_argument("--output", type=str, default="ocrbench_results.json", help="Path to save detailed JSON output")
    parser.add_argument("--raw-output", type=str, default="ocrbench_predictions.txt", help="Path to save readable text log of all questions, answers, and raw predictions")
    parser.add_argument("--max-new-tokens", type=int, default=128, help="Max new tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0 for greedy)")
    parser.add_argument("--top-p", type=float, default=0.9, help="Top-p nucleus sampling (default: 0.9)")
    parser.add_argument("--do-sample", action="store_true", default=False, help="Enable nucleus sampling")
    parser.add_argument("--greedy", dest="do_sample", action="store_false", help="Use greedy decoding (default)")
    parser.add_argument("--verbose", action="store_true", help="Print predictions and ground truth for every sample")
    args = parser.parse_args()


    # 1. Load Model
    model = load_model(args.config, args.checkpoint, args.device, chunk_size=args.chunk_size, max_tiles=args.max_tiles)

    # 2. Load OCRBench Dataset
    print(f"\nLoading OCRBench from HuggingFace (echo840/OCRBench)...")
    dataset = load_dataset("echo840/OCRBench", split="test")

    # Filter category if specified
    if args.category:
        dataset = dataset.filter(lambda x: args.category.lower() in x["question_type"].lower())
        print(f"Filtered for category '{args.category}': {len(dataset)} samples remaining.")

    if args.offset > 0:
        dataset = dataset.select(range(args.offset, len(dataset)))
        print(f"Skipped first {args.offset} samples.")

    if args.limit > 0 and args.limit < len(dataset):
        dataset = dataset.select(range(args.limit))
        print(f"Evaluating subset of {args.limit} samples.")

    total_samples = len(dataset)
    print(f"Starting OCRBench evaluation on {total_samples} samples...\n")
    print(f"Streaming raw predictions & answers to: {args.raw_output}")

    # Open readable text file for raw predictions
    raw_log_file = open(args.raw_output, "w", encoding="utf-8")
    raw_log_file.write("=== ALL OCRBENCH MODEL PREDICTIONS & RAW OUTPUT ===\n")
    raw_log_file.write(f"Checkpoint : {args.checkpoint}\n")
    raw_log_file.write(f"Config     : {args.config}\n")
    raw_log_file.write(f"Total Eval : {total_samples} samples\n")
    raw_log_file.write("=" * 72 + "\n\n")
    raw_log_file.flush()


    # Category trackers
    cat_correct = defaultdict(int)
    cat_total = defaultdict(int)
    cat_nls_sum = defaultdict(float)

    all_results = []
    overall_correct = 0
    raw_recovered_count = 0
    overall_nls_sum = 0.0

    pbar = tqdm(total=total_samples, desc="OCRBench Eval", unit="img")

    for idx, item in enumerate(dataset):
        question = item["question"]
        question_type = item["question_type"]
        answers = item["answer"]
        image = item["image"].convert("RGB")

        prompt = build_ocrbench_prompt(question, question_type)

        # Generate prediction (with visual reasoning budget, temperature, top-p nucleus sampling)
        with torch.no_grad():
            raw_pred = model.generate(
                image=image,
                prompt=prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                do_sample=args.do_sample,
            )


        clean_pred = clean_prediction(raw_pred)
        is_correct, match_type = check_ocrbench_correctness(clean_pred, raw_pred, answers, question_type)

        # Compute ANLS (Normalized Levenshtein Similarity)
        nls_score = max(normalized_levenshtein_similarity(clean_pred, str(ans)) for ans in answers) if answers else 0.0

        # Update metrics
        if is_correct:
            overall_correct += 1
            cat_correct[question_type] += 1
            if match_type.startswith("raw_"):
                raw_recovered_count += 1

        overall_nls_sum += nls_score
        cat_nls_sum[question_type] += nls_score

        cat_total[question_type] += 1
        curr_total = idx + 1

        if args.verbose:
            print(f"\n[{curr_total}/{total_samples}] Category: {question_type}")
            print(f"  Q    : {question}")
            print(f"  GT   : {answers}")
            print(f"  Clean: {clean_pred!r}")
            print(f"  Raw  : {raw_pred!r}")
            status_str = f"CORRECT ({match_type})" if is_correct else "WRONG"
            print(f"  Match: {status_str} | NLS: {nls_score:.3f}")

        # Save record
        all_results.append({
            "index": idx + args.offset,
            "dataset": item.get("dataset", ""),
            "question_type": question_type,
            "question": question,
            "ground_truth": answers,
            "raw_prediction": raw_pred,
            "clean_prediction": clean_pred,
            "correct": is_correct,
            "match_type": match_type,
            "nls_similarity": round(nls_score, 4),
        })

        # Write to readable raw text log
        status_label = f"CORRECT ({match_type})" if is_correct else "WRONG"
        raw_log_file.write(f"Sample {curr_total}/{total_samples} | Category: {question_type} | Match: {status_label}\n")
        raw_log_file.write(f"Question     : {question}\n")
        raw_log_file.write(f"Ground Truth : {answers}\n")
        raw_log_file.write(f"Clean Answer : {clean_pred}\n")
        raw_log_file.write(f"NLS Score    : {nls_score:.3f}\n")
        raw_log_file.write(f"--- Full Raw Model Prediction ---\n{raw_pred}\n")
        raw_log_file.write("=" * 72 + "\n\n")
        raw_log_file.flush()

        # Update progress bar
        acc = (overall_correct / curr_total) * 100
        mean_anls = (overall_nls_sum / curr_total) * 100
        pbar.set_postfix({"Acc": f"{acc:.2f}%", "ANLS": f"{mean_anls:.2f}%"})
        pbar.update(1)

    pbar.close()

    # Append summary table to readable raw log file
    raw_log_file.write("\n" + "=" * 72 + "\n")
    raw_log_file.write("                  FINAL OCRBENCH SUMMARY\n")
    raw_log_file.write("=" * 72 + "\n")
    raw_log_file.write(f"Total Samples           : {total_samples}\n")
    raw_log_file.write(f"Overall Accuracy        : {overall_correct}/{total_samples} ({overall_correct/total_samples*100:.2f}%)\n")
    raw_log_file.write(f"Overall ANLS            : {overall_nls_sum/total_samples*100:.2f}%\n")
    raw_log_file.write(f"Official Score (/1000)  : {overall_correct/total_samples*1000:.1f} / 1000\n")
    raw_log_file.write(f"Direct Clean Matches    : {overall_correct - raw_recovered_count}/{overall_correct}\n")
    raw_log_file.write(f"Regex Raw Recoveries    : {raw_recovered_count}/{overall_correct}\n")
    raw_log_file.write("-" * 72 + "\n")
    for cat in sorted(cat_total.keys()):
        raw_log_file.write(f"{cat:<45}: {cat_correct[cat]:>3}/{cat_total[cat]:<3} ({cat_correct[cat]/cat_total[cat]*100:6.2f}%)\n")
    raw_log_file.write("=" * 72 + "\n")
    raw_log_file.close()

    # 3. Print Results Breakdown Table
    final_score = (overall_correct / total_samples) * 1000
    overall_acc = (overall_correct / total_samples) * 100
    overall_anls = (overall_nls_sum / total_samples) * 100


    print("\n" + "=" * 88)
    print(" " * 32 + "OCRBench Evaluation Summary")
    print("=" * 88)
    print(f"{'Task / Question Category':<45} | {'Score':<10} | {'Accuracy':<10} | {'ANLS':<10}")
    print("-" * 88)

    for cat in sorted(cat_total.keys()):
        c_tot = cat_total[cat]
        c_cor = cat_correct[cat]
        c_acc = (c_cor / c_tot) * 100
        c_anls = (cat_nls_sum[cat] / c_tot) * 100
        print(f"{cat:<45} | {c_cor:>3}/{c_tot:<4}  | {c_acc:>6.2f}%   | {c_anls:>6.2f}%")

    print("-" * 88)
    print(f"{'OVERALL (Total Samples: ' + str(total_samples) + ')':<45} | {overall_correct:>3}/{total_samples:<4}  | {overall_acc:>6.2f}%   | {overall_anls:>6.2f}%")
    print(f"{'Official OCRBench Score (scaled / 1000)':<45} | {final_score:>6.1f} / 1000")
    print(f"  -> Direct Clean Matches : {overall_correct - raw_recovered_count}/{overall_correct}")
    print(f"  -> Regex Raw Recoveries : {raw_recovered_count}/{overall_correct}")
    print("=" * 88)

    # 4. Save JSON Results
    summary_data = {
        "total_samples": total_samples,
        "overall_correct": overall_correct,
        "direct_clean_matches": overall_correct - raw_recovered_count,
        "regex_raw_recoveries": raw_recovered_count,
        "overall_accuracy_pct": round(overall_acc, 2),
        "overall_anls_pct": round(overall_anls, 2),
        "official_ocrbench_score_1000": round(final_score, 1),

        "category_breakdown": {
            cat: {
                "correct": cat_correct[cat],
                "total": cat_total[cat],
                "accuracy_pct": round((cat_correct[cat] / cat_total[cat]) * 100, 2),
                "anls_pct": round((cat_nls_sum[cat] / cat_total[cat]) * 100, 2),
            }
            for cat in sorted(cat_total.keys())
        },
        "predictions": all_results,
    }

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2, ensure_ascii=False)

    print(f"\nFull predictions and category breakdown saved to: {args.output}")
    print(f"Readable questions, answers & raw outputs saved to: {args.raw_output}\n")


if __name__ == "__main__":
    main()
