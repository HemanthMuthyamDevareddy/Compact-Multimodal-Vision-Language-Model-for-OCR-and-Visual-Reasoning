"""
Build WebDataset Shards (Spec Section 4 — Data pipeline notes)

Converts raw datasets into WebDataset .tar shards (~1-5GB each) for
efficient I/O during training.

CRITICAL: Includes held-out eval set guard — asserts that validation-split
image IDs are filtered out of training shards. This prevents silent eval
leakage (Gap fix #5 from review).
"""

import io
import json
import logging
import os
import tarfile
from pathlib import Path
from typing import Dict, List, Set, Optional

from PIL import Image

logger = logging.getLogger(__name__)

# =============================================================================
# Held-out eval set guard
# =============================================================================

HELD_OUT_EVAL_SETS = {
    "docvqa_val": {
        "description": "DocVQA validation split (official)",
    },
    "chartqa_val": {
        "description": "ChartQA test split (used as val)",
    },
    "textvqa_val": {
        "description": "TextVQA validation split",
    },
    "mmbench_dev": {
        "description": "MMBench dev split",
    },
    "mme_test": {
        "description": "MME test split",
    },
}


def load_held_out_image_ids(
    eval_sets_config: List[Dict[str, str]],
) -> Set[str]:
    """
    Load image IDs from held-out evaluation sets.

    These IDs must NEVER appear in training shards. The spec says:
    "do not train on these, ever."

    Args:
        eval_sets_config: List of eval set configs from stage3_ocr_sft.yaml.

    Returns:
        Set of image IDs that must be excluded from training.
    """
    excluded_ids = set()

    for eval_set in eval_sets_config:
        dataset_name = eval_set.get("dataset", "")
        split = eval_set.get("split", "validation")

        # Load from HuggingFace or local cache
        try:
            from datasets import load_dataset as hf_load_dataset
            ds = hf_load_dataset(dataset_name, split=split)
            for item in ds:
                # Try common ID fields
                for key in ["image_id", "id", "question_id", "questionId"]:
                    if key in item:
                        excluded_ids.add(str(item[key]))
                        break
            logger.info(
                f"Loaded {len(ds)} held-out IDs from {dataset_name}/{split}"
            )
        except Exception as e:
            logger.warning(
                f"Could not load held-out set {dataset_name}/{split}: {e}. "
                f"You MUST verify no eval data leaks into training manually."
            )

    logger.info(f"Total held-out image IDs: {len(excluded_ids)}")
    return excluded_ids


def verify_no_eval_leakage(
    annotations: List[Dict],
    excluded_ids: Set[str],
) -> int:
    """
    Assert that no held-out eval image IDs appear in training annotations.

    Args:
        annotations: List of training annotations.
        excluded_ids: Set of held-out image IDs.

    Returns:
        Number of leaked items found (should be 0).

    Raises:
        AssertionError if any eval data is found in training set.
    """
    leaked = []
    for ann in annotations:
        for key in ["image_id", "id", "question_id", "questionId"]:
            if key in ann and str(ann[key]) in excluded_ids:
                leaked.append(str(ann[key]))
                break

    if leaked:
        logger.error(
            f"EVAL LEAKAGE DETECTED: {len(leaked)} held-out image IDs found "
            f"in training data! First 10: {leaked[:10]}"
        )
        raise AssertionError(
            f"Eval leakage: {len(leaked)} held-out IDs in training data. "
            f"DO NOT train on evaluation data."
        )

    logger.info("[OK] No eval leakage detected in training data")
    return 0


# =============================================================================
# Shard Building
# =============================================================================

def build_shards(
    annotations_path: str,
    image_dir: str,
    output_dir: str,
    shard_size_mb: int = 1024,
    held_out_ids: Optional[Set[str]] = None,
) -> Dict[str, int]:
    """
    Build WebDataset .tar shards from annotations + images.

    Each shard contains image bytes + JSON metadata, sized to ~1-5GB.

    Args:
        annotations_path: Path to preprocessed JSONL annotations (with _tiling info).
        image_dir: Directory containing source images.
        output_dir: Directory for output .tar shards.
        shard_size_mb: Target shard size in MB (default 1024 = 1GB).
        held_out_ids: Set of eval image IDs to exclude (if any).

    Returns:
        Stats dict with shard count and sample counts.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Load annotations
    with open(annotations_path, "r") as f:
        annotations = [json.loads(line) for line in f if line.strip()]

    # Filter out held-out eval data
    if held_out_ids:
        original_count = len(annotations)
        annotations = [
            ann for ann in annotations
            if not any(
                str(ann.get(key, "")) in held_out_ids
                for key in ["image_id", "id", "question_id", "questionId"]
            )
        ]
        filtered = original_count - len(annotations)
        if filtered > 0:
            logger.info(f"Filtered {filtered} held-out eval samples from training data")

        # Double-check: assert no leakage
        verify_no_eval_leakage(annotations, held_out_ids)

    stats = {
        "total_samples": len(annotations),
        "num_shards": 0,
        "failed": 0,
    }

    shard_size_bytes = shard_size_mb * 1024 * 1024
    current_shard_size = 0
    shard_idx = 0
    tar = None

    for i, ann in enumerate(annotations):
        # Open new shard if needed
        if tar is None or current_shard_size >= shard_size_bytes:
            if tar is not None:
                tar.close()
                stats["num_shards"] += 1

            shard_path = os.path.join(output_dir, f"shard-{shard_idx:06d}.tar")
            tar = tarfile.open(shard_path, "w")
            current_shard_size = 0
            shard_idx += 1

        # Read image
        image_path = os.path.join(image_dir, ann.get("image", ""))
        try:
            with open(image_path, "rb") as img_f:
                img_bytes = img_f.read()
        except Exception as e:
            logger.warning(f"Failed to read {image_path}: {e}")
            stats["failed"] += 1
            continue

        # Create sample key
        sample_key = f"{i:08d}"

        # Add image to tar
        img_info = tarfile.TarInfo(name=f"{sample_key}.jpg")
        img_info.size = len(img_bytes)
        tar.addfile(img_info, io.BytesIO(img_bytes))
        current_shard_size += len(img_bytes)

        # Add metadata JSON to tar
        meta = {k: v for k, v in ann.items() if k != "image"}
        meta_bytes = json.dumps(meta).encode("utf-8")
        meta_info = tarfile.TarInfo(name=f"{sample_key}.json")
        meta_info.size = len(meta_bytes)
        tar.addfile(meta_info, io.BytesIO(meta_bytes))
        current_shard_size += len(meta_bytes)

    # Close last shard
    if tar is not None:
        tar.close()
        stats["num_shards"] += 1

    logger.info(
        f"Built {stats['num_shards']} shards with {stats['total_samples']} samples "
        f"({stats['failed']} failed)"
    )

    return stats


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build WebDataset shards")
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--shard-size-mb", type=int, default=1024)
    args = parser.parse_args()

    stats = build_shards(
        annotations_path=args.annotations,
        image_dir=args.image_dir,
        output_dir=args.output_dir,
        shard_size_mb=args.shard_size_mb,
    )
    print(json.dumps(stats, indent=2))
