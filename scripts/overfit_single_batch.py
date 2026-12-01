"""
Single-Batch Overfit Test (Spec Section 8, Check #4)

Take one image-caption pair, train for 200 steps with no data augmentation,
confirm loss goes to near-zero and the model can reproduce that exact caption.

If it can't overfit one example, there's a bug — don't proceed to full training.

Usage:
    python scripts/overfit_single_batch.py \
        --config configs/model.yaml \
        --image path/to/test_image.jpg \
        --caption "A detailed description of the test image."
"""

import argparse
import logging
import sys

import torch
from PIL import Image

sys.path.insert(0, ".")

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger(__name__)


def overfit_test(
    config_path: str,
    image_path: str,
    caption: str,
    num_steps: int = 200,
    lr: float = 1e-3,
    loss_threshold: float = 0.1,
):
    """
    Run single-batch overfit test.

    Args:
        config_path: Path to model config YAML.
        image_path: Path to test image.
        caption: Ground truth caption.
        num_steps: Training steps (default 200).
        lr: Learning rate (default 1e-3).
        loss_threshold: Loss must drop below this to pass (default 0.1).
    """
    from model.vlm import VLM, _resolve_llm_dtype

    logger.info("=" * 60)
    logger.info("SINGLE-BATCH OVERFIT TEST")
    logger.info("=" * 60)
    logger.info(f"Image: {image_path}")
    logger.info(f"Caption: {caption[:100]}...")
    logger.info(f"Steps: {num_steps}, LR: {lr}")

    # Load model in Stage 1 mode (train bridge only)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = VLM(config_path=config_path, stage=1, enable_lora=False, device_map={"": device} if torch.cuda.is_available() else "cpu")
    model.visual_reasoner.use_gradient_checkpointing = False
    model.to(device)
    logger.info(f"Deployed vision components to {device}")

    # Load test image
    image = Image.open(image_path).convert("RGB")

    # Match Qwen ChatML format if available in tokenizer
    vocab = model.tokenizer.get_vocab() if hasattr(model.tokenizer, "get_vocab") else {}
    if "<|im_start|>" in vocab and "<|im_end|>" in vocab:
        prompt_only = f"<|im_start|>user\n{model.image_token}\nDescribe this image.<|im_end|>\n<|im_start|>assistant\n"
        full_prompt = f"{prompt_only}{caption}<|im_end|>"
    else:
        prompt_only = f"{model.image_token}\n"
        full_prompt = f"{prompt_only}{caption}"

    tokens = model.tokenizer(
        full_prompt, return_tensors="pt", padding=False, truncation=True, max_length=2048,
    )
    input_ids = tokens["input_ids"].to(device)
    attention_mask = tokens["attention_mask"].to(device)

    prompt_tokens = model.tokenizer(prompt_only, return_tensors="pt", padding=False)
    prompt_len = prompt_tokens["input_ids"].shape[1]

    labels = input_ids.clone()
    labels[:, :prompt_len] = -100

    # Optimizer — only trainable params
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr)

    logger.info(f"Trainable params: {sum(p.numel() for p in trainable_params):,}")

    # Train loop (prefer bf16 without GradScaler when supported)
    model.train()
    losses = []
    device_type = "cuda" if torch.cuda.is_available() else "cpu"
    autocast_dtype = _resolve_llm_dtype(model.config.get("precision", "bf16")) if device_type == "cuda" else torch.float32
    use_scaler = (device_type == "cuda" and autocast_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, enabled=use_scaler)

    from tqdm import tqdm
    pbar = tqdm(range(num_steps), desc="Overfit Training")

    for step in pbar:
        optimizer.zero_grad()

        from model.tiling import dynamic_tile
        image_data = dynamic_tile(
            image,
            max_tiles=model.max_tiles,
            tile_size=model.tile_size,
            min_grid_dim=model.min_grid_dim,
            max_grid_dim=model.max_grid_dim,
        )

        with torch.autocast(device_type=device_type, dtype=autocast_dtype, enabled=(device_type == "cuda")):
            outputs = model(
                images_data=[image_data],
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss

        if use_scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()

        loss_val = loss.item()
        losses.append(loss_val)
        norm_val = grad_norm.item() if hasattr(grad_norm, "item") else float(grad_norm)
        pbar.set_postfix({"loss": f"{loss_val:.6f}", "grad_norm": f"{norm_val:.4f}"})

        if (step + 1) % 20 == 0:
            logger.info(f"Step {step+1}/{num_steps}: loss = {loss_val:.6f}, grad_norm = {norm_val:.4f}")

    # Check final loss
    final_loss = losses[-1]
    logger.info(f"\nFinal loss: {final_loss:.6f} (threshold: {loss_threshold})")

    # Try to generate
    model.eval()
    generated = model.generate(
        image, prompt_only, max_new_tokens=128, do_sample=False,
    )
    logger.info(f"\nTarget:    {caption}")
    logger.info(f"Generated: {generated}")

    # Verdict
    if final_loss < loss_threshold:
        logger.info(f"\n✅ OVERFIT TEST PASSED — loss {final_loss:.6f} < {loss_threshold}")
        return True
    else:
        logger.error(
            f"\n❌ OVERFIT TEST FAILED — loss {final_loss:.6f} >= {loss_threshold}. "
            f"There is likely a bug. DO NOT proceed to full training."
        )
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Single-batch overfit test")
    parser.add_argument("--config", default="configs/model.yaml")
    parser.add_argument("--image", required=True, help="Path to test image")
    parser.add_argument(
        "--caption", default="A photo of a cat sitting on a table.",
        help="Target caption to overfit",
    )
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--loss-threshold", type=float, default=0.1)
    args = parser.parse_args()

    success = overfit_test(
        config_path=args.config,
        image_path=args.image,
        caption=args.caption,
        num_steps=args.steps,
        lr=args.lr,
        loss_threshold=args.loss_threshold,
    )

    sys.exit(0 if success else 1)
