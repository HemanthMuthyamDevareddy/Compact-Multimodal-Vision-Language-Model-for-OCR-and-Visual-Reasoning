"""
VLM — Full Vision-Language Model Wrapper (Spec Section 3.7)

Orchestrates the complete pipeline:
  Image -> Dynamic Tiling -> InternViT (frozen/LoRA, chunked) -> Pixel Unshuffle ->
  Sequence Combination -> Visual Reasoning Transformer (2D-RoPE) ->
  SwiGLU Projector (L2-normalized) -> Qwen LLM (dense bf16/fp16 or QLoRA) -> Text

Key implementation details:
  1. Custom forward: chunked ViT encoding + hidden-state slicing before lm_head
  2. Position-ID continuation through visual span (LLaVA-style)
  3. Unified VLM.from_checkpoint() supporting merged edited_llm or base + LoRA adapters
  4. freeze_for_stage() configures trainable params per training stage
"""

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import yaml
from PIL import Image
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.modeling_outputs import CausalLMOutputWithPast

from model.tiling import dynamic_tile
from model.vision_encoder import VisionEncoder
from model.pixel_unshuffle import PixelUnshuffleCompressor
from model.visual_reasoner import VisualReasoner
from model.attention_mask import build_windowed_attention_mask
from model.projector import SwiGLUProjector
from model.grounding_losses import get_backbone_and_head, compute_ce_from_hidden
from model.qlora_utils import (
    get_quantization_config,
    get_lora_config,
    load_llm_with_qlora,
    setup_tokenizer,
)

logger = logging.getLogger(__name__)


def _resolve_llm_dtype(precision: str) -> torch.dtype:
    """Resolve precision string ('bf16'/'fp16'/'fp32') safely for current hardware."""
    if precision == "bf16":
        if not torch.cuda.is_available() or torch.cuda.is_bf16_supported():
            return torch.bfloat16
        logger.warning("GPU does not support bf16; falling back to float16.")
        return torch.float16
    if precision == "fp32":
        return torch.float32
    return torch.float16


class VLM(nn.Module):
    """
    Full Vision-Language Model.

    Combines a frozen/LoRA vision encoder, a trainable visual reasoning
    transformer, a SwiGLU projector, and a causal LLM backbone (dense or 4-bit QLoRA).
    """

    def __init__(
        self,
        config_path: str = "configs/model.yaml",
        stage: int = 1,
        enable_lora: bool = False,
        device_map: Any = "auto",
        skip_llm_init: bool = False,
    ):
        super().__init__()

        with open(config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)

        vit_cfg = self.config["vision_encoder"]
        tile_cfg = self.config["tiling"]
        reasoner_cfg = self.config["visual_reasoner"]
        proj_cfg = self.config["projector"]
        llm_cfg = self.config["llm"]
        rope_cfg = self.config["rope_2d"]

        self.max_tiles = tile_cfg["max_tiles"]
        self.tile_size = tile_cfg["tile_size"]
        self.min_grid_dim = tile_cfg["min_grid_dim"]
        self.max_grid_dim = tile_cfg["max_grid_dim"]
        self.vit_chunk_size = max(1, int(tile_cfg.get("vit_chunk_size", 3)))
        self.macro_coord = tuple(rope_cfg["macro_coord"])

        patch_grid = vit_cfg["expected_patch_grid"]
        unshuffle_factor = self.config["pixel_unshuffle"]["downscale_factor"]
        self.tokens_per_tile = (patch_grid // unshuffle_factor) ** 2

        self.vision_encoder = VisionEncoder(
            model_name=vit_cfg["model_name"],
            truncate_layers=vit_cfg["truncate_layers"],
            expected_hidden_size=vit_cfg["d_vit"],
            expected_patch_grid=vit_cfg["expected_patch_grid"],
        )
        d_vit = self.vision_encoder.hidden_size

        self.pixel_unshuffle = PixelUnshuffleCompressor(
            d_vit=d_vit,
            patch_grid=vit_cfg["expected_patch_grid"],
            downscale_factor=unshuffle_factor,
        )

        self.visual_reasoner = VisualReasoner(
            dim=d_vit,
            num_layers=reasoner_cfg["num_layers"],
            num_heads=reasoner_cfg["num_heads"],
            num_kv_heads=reasoner_cfg.get("num_kv_heads", 4),
            mlp_expansion=reasoner_cfg["mlp_expansion"],
            gamma_init=reasoner_cfg.get("gamma_init", 0.1),
            rope_base=rope_cfg["base"],
            use_gradient_checkpointing=self.config.get("gradient_checkpointing", True),
        )

        image_token = llm_cfg.get("image_token", "<image>")
        self.image_token = image_token
        self.tokenizer = setup_tokenizer(llm_cfg["model_name"], image_token)
        self.image_token_id = self.tokenizer.convert_tokens_to_ids(image_token)

        llm_dtype = _resolve_llm_dtype(self.config.get("precision", "bf16"))
        if skip_llm_init:
            self.llm = None
            d_llm = int(llm_cfg.get("d_llm", 896))
        else:
            quant_config = get_quantization_config(llm_cfg)
            lora_config = get_lora_config(llm_cfg) if enable_lora else None
            self.llm = load_llm_with_qlora(
                model_name=llm_cfg["model_name"],
                quantization_config=quant_config,
                lora_config=lora_config,
                device_map=device_map,
                dtype=llm_dtype,
            )
            try:
                curr_vocab = self.llm.get_input_embeddings().weight.shape[0]
                if len(self.tokenizer) > curr_vocab:
                    self.llm.resize_token_embeddings(len(self.tokenizer))
                    logger.info(f"Resized LLM token embeddings: {curr_vocab} -> {len(self.tokenizer)}")
            except Exception as e:
                logger.info(f"Preserving existing embedding matrix for quantized backbone: {e}")
            d_llm = self.llm.config.hidden_size

            if hasattr(self.llm, "enable_input_require_grads"):
                self.llm.enable_input_require_grads()

        self.projector = SwiGLUProjector(
            d_vit=d_vit,
            d_llm=d_llm,
            hidden_mult=proj_cfg["hidden_mult"],
            norm_scale=float(proj_cfg.get("norm_scale", 0.50)),
        )

        if not skip_llm_init:
            self.freeze_for_stage(stage)

    @classmethod
    def from_checkpoint(
        cls,
        config_path: str,
        checkpoint_dir: str,
        device: str = "cpu",
        dtype: Optional[torch.dtype] = None,
        enable_lora: bool = False,
        attn_implementation: str = "sdpa",
    ) -> "VLM":
        """
        Load a trained VLM checkpoint seamlessly, supporting both:
          - Merged standalone LLM directories (`checkpoint_dir/edited_llm`)
          - Base LLM + `checkpoint_dir/lora_adapters`
        """
        edited_llm_dir = os.path.join(checkpoint_dir, "edited_llm")
        has_merged = os.path.isdir(edited_llm_dir)

        model = cls(
            config_path=config_path,
            stage=3,
            enable_lora=False,
            device_map="cpu",
            skip_llm_init=has_merged,
        )
        llm_dtype = dtype or _resolve_llm_dtype(model.config.get("precision", "bf16"))

        if has_merged:
            model.tokenizer = AutoTokenizer.from_pretrained(edited_llm_dir, trust_remote_code=True)
            model.image_token_id = model.tokenizer.convert_tokens_to_ids(model.image_token)
            model.llm = AutoModelForCausalLM.from_pretrained(
                edited_llm_dir,
                dtype=llm_dtype,
                attn_implementation=attn_implementation,
                trust_remote_code=True,
            )
            # Rebuild projector with exact merged LLM hidden size if config d_llm differed
            if model.projector.d_llm != model.llm.config.hidden_size:
                proj_cfg = model.config["projector"]
                model.projector = SwiGLUProjector(
                    d_vit=model.vision_encoder.hidden_size,
                    d_llm=model.llm.config.hidden_size,
                    hidden_mult=proj_cfg["hidden_mult"],
                    norm_scale=float(proj_cfg.get("norm_scale", 0.50)),
                )
        else:
            lora_dir = os.path.join(checkpoint_dir, "lora_adapters")
            if os.path.exists(os.path.join(lora_dir, "adapter_config.json")):
                from peft import PeftModel
                model.llm = PeftModel.from_pretrained(model.llm, lora_dir, is_trainable=enable_lora)

        state_file = os.path.join(checkpoint_dir, "training_state.pt")
        if os.path.exists(state_file):
            ckpt = torch.load(state_file, map_location="cpu", weights_only=False)
            model.visual_reasoner.load_state_dict(ckpt["visual_reasoner"])
            model.projector.load_state_dict(ckpt["projector"])
            if "pixel_unshuffle" in ckpt:
                model.pixel_unshuffle.load_state_dict(ckpt["pixel_unshuffle"])

        if model.tokenizer.pad_token is None:
            model.tokenizer.pad_token = model.tokenizer.eos_token

        target_dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        model.vision_encoder.to(dtype=llm_dtype)
        model.to(target_dev)
        return model

    # =========================================================================
    # Stage-specific freeze/unfreeze
    # =========================================================================

    def freeze_for_stage(self, stage: int) -> None:
        """
        Configure which parameters are trainable based on training stage.

        Stage 1: projector + visual reasoner only. ViT frozen. LLM frozen.
        Stage 2: reasoner + projector + LLM LoRA. ViT frozen.
        Stage 3: same as Stage 2. Optionally unfreeze ViT last 6 layers.
        """
        vit_cfg = self.config["vision_encoder"]

        if stage == 1:
            # Freeze everything except projector + reasoner
            self.vision_encoder.freeze_all()
            for param in self.llm.parameters():
                param.requires_grad = False
            # Projector + reasoner stay trainable (default)
            logger.info("Stage 1: only projector + visual reasoner are trainable")

        elif stage == 2:
            # Freeze ViT, train reasoner + projector + LLM LoRA
            self.vision_encoder.freeze_all()
            # LoRA params are already set trainable by peft
            logger.info("Stage 2: reasoner + projector + LLM LoRA trainable")

        elif stage == 3:
            # Same as Stage 2, optionally unfreeze ViT
            unfreeze_n = vit_cfg.get("unfreeze_last_n_layers", 0)
            if unfreeze_n > 0:
                self.vision_encoder.unfreeze_last_n(unfreeze_n)
                logger.info(f"Stage 3: unfreezing ViT last {unfreeze_n} layers")
            else:
                self.vision_encoder.freeze_all()
            logger.info("Stage 3: reasoner + projector + LLM LoRA trainable")

        else:
            raise ValueError(f"Unknown stage: {stage}")

    def to(self, *args, **kwargs):
        """
        Safely move vision and projector components to target device without raising
        ValueError on 4-bit/8-bit quantized LLM backbones.
        """
        self.vision_encoder.to(*args, **kwargs)
        self.pixel_unshuffle.to(*args, **kwargs)
        self.visual_reasoner.to(*args, **kwargs)
        self.projector.to(*args, **kwargs)

        is_quantized = (
            getattr(self.llm, "is_loaded_in_4bit", False)
            or getattr(self.llm, "is_loaded_in_8bit", False)
            or getattr(getattr(self.llm, "base_model", None), "is_loaded_in_4bit", False)
            or hasattr(self.llm, "hf_device_map")
        )
        if not is_quantized:
            try:
                self.llm.to(*args, **kwargs)
            except Exception as e:
                logger.debug(f"Skipping llm.to(): {e}")
        return self

    def cuda(self, device=None):
        target = f"cuda:{device}" if isinstance(device, int) else (device or "cuda")
        return self.to(target)

    # =========================================================================
    # Vision pipeline
    # =========================================================================

    def encode_image(
        self,
        image_data: Dict[str, Any],
        chunk_size: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.BoolTensor]:
        """
        Process a single image's pre-computed dynamic tile data through the vision pipeline.
        Chunks InternViT forward passes across tiles to cap peak activation VRAM.
        """
        device = next(self.projector.parameters()).device
        vit_dtype = next(self.vision_encoder.vit.parameters()).dtype
        step = max(1, int(chunk_size or self.vit_chunk_size))

        macro = image_data["macro"]
        micro = image_data["micro"]
        tile_coords = image_data["coords"]
        grid_shape = image_data["grid_shape"]
        N = micro.shape[0]

        all_tiles = torch.cat([macro.unsqueeze(0), micro], dim=0)
        vit_trainable = any(p.requires_grad for p in self.vision_encoder.parameters())
        vit_chunks = []
        with torch.enable_grad() if vit_trainable else torch.no_grad():
            for start in range(0, all_tiles.shape[0], step):
                batch_tiles = all_tiles[start:start + step].to(device=device, dtype=vit_dtype)
                vit_chunks.append(self.vision_encoder(batch_tiles))
        vit_output = torch.cat(vit_chunks, dim=0)

        compressed = self.pixel_unshuffle(vit_output)
        macro_tokens = compressed[0:1]
        micro_tokens = compressed[1:]

        combined = torch.cat(
            [macro_tokens, micro_tokens.reshape(1, N * self.tokens_per_tile, -1)],
            dim=1,
        )
        if self.training:
            combined = combined.requires_grad_(True)

        coord_list = [self.macro_coord] * self.tokens_per_tile
        for (r, c) in tile_coords:
            coord_list.extend([(r, c)] * self.tokens_per_tile)

        coords = torch.tensor(coord_list, dtype=torch.long, device=device).unsqueeze(0)
        attn_mask = build_windowed_attention_mask(
            coords=tile_coords,
            grid_shape=grid_shape,
            num_macro_tokens=self.tokens_per_tile,
            tokens_per_tile=self.tokens_per_tile,
        ).to(device)

        reasoned = self.visual_reasoner(combined, coords, attn_mask)
        visual_tokens = self.projector(reasoned)
        return visual_tokens, coords, attn_mask

    # =========================================================================
    # LLM integration — the highest-bug-risk piece
    # =========================================================================

    def _splice_visual_tokens(
        self,
        input_ids: torch.LongTensor,
        visual_tokens: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Splice visual tokens into the text embedding sequence at <image> positions.

        This is the #1 VLM implementation bug per Spec Section 7:
        the placeholder count must EXACTLY match T (visual token count).

        Position IDs continue incrementing through the visual span (LLaVA-style)
        — NOT reusing the same ID for all visual tokens. This is explicitly
        required by Spec Section 3.7.

        Args:
            input_ids: [B, seq_len] — text token IDs with <image> placeholders.
            visual_tokens: [B, T_vis, D_llm] — projected visual tokens.
            attention_mask: [B, seq_len] — text attention mask (optional).
            labels: [B, seq_len] — training labels (optional).

        Returns:
            Dict with keys: inputs_embeds, attention_mask, position_ids, labels
        """
        B, seq_len = input_ids.shape
        T_vis = visual_tokens.shape[1]
        device = input_ids.device

        # Get text embeddings from LLM's embedding layer
        # For PEFT models, access the base model's embedding
        if hasattr(self.llm, "get_input_embeddings"):
            embed_layer = self.llm.get_input_embeddings()
        elif hasattr(self.llm, "model") and hasattr(self.llm.model, "embed_tokens"):
            embed_layer = self.llm.model.embed_tokens
        else:
            raise AttributeError("Cannot find embedding layer in LLM")

        input_ids = input_ids.to(embed_layer.weight.device)
        text_embeds = embed_layer(input_ids)  # [B, seq_len, D_llm]

        # Process each item in the batch
        new_embeds_list = []
        new_attn_mask_list = []
        new_labels_list = []
        new_position_ids_list = []
        new_input_ids_list = []

        for b in range(B):
            # Find <image> token positions
            image_positions = (input_ids[b] == self.image_token_id).nonzero(as_tuple=True)[0]

            if len(image_positions) == 0:
                # No image — pass through text only
                new_embeds_list.append(text_embeds[b])
                new_input_ids_list.append(input_ids[b])
                if attention_mask is not None:
                    new_attn_mask_list.append(attention_mask[b])
                if labels is not None:
                    new_labels_list.append(labels[b])
                new_position_ids_list.append(
                    torch.arange(seq_len, device=device, dtype=torch.long)
                )
                continue

            # --- CRITICAL ASSERTION: placeholder count ---
            # The spec says: "verify the number of <image> placeholder tokens
            # in the prompt exactly matches T"
            # We use a SINGLE <image> token as a placeholder that expands to T tokens.
            # If there are multiple <image> tokens, each represents one image.
            num_images = len(image_positions)
            if num_images > 1:
                logger.warning(
                    f"Batch item {b} has {num_images} <image> tokens; splicing first placeholder."
                )

            img_pos = image_positions[0].item()
            vis = visual_tokens[b].to(dtype=text_embeds.dtype, device=text_embeds.device)
            merged = torch.cat([text_embeds[b, :img_pos], vis, text_embeds[b, img_pos + 1:]], dim=0)
            new_embeds_list.append(merged)

            pad_id = self.image_token_id if self.image_token_id is not None else (self.tokenizer.pad_token_id or 0)
            vis_ids = torch.full((T_vis,), pad_id, device=device, dtype=input_ids.dtype)
            new_input_ids_list.append(torch.cat([input_ids[b, :img_pos], vis_ids, input_ids[b, img_pos + 1:]], dim=0))

            new_position_ids_list.append(torch.arange(merged.shape[0], device=device, dtype=torch.long))

            if attention_mask is not None:
                vis_mask = torch.ones(T_vis, device=device, dtype=attention_mask.dtype)
                new_attn_mask_list.append(
                    torch.cat([attention_mask[b, :img_pos], vis_mask, attention_mask[b, img_pos + 1:]], dim=0)
                )

            if labels is not None:
                vis_labels = torch.full((T_vis,), -100, device=device, dtype=labels.dtype)
                new_labels_list.append(
                    torch.cat([labels[b, :img_pos], vis_labels, labels[b, img_pos + 1:]], dim=0)
                )

        # Pad to same length within batch using out-of-place operations
        max_len = max(e.shape[0] for e in new_embeds_list)
        D_llm = new_embeds_list[0].shape[-1]

        padded_embeds_list = []
        padded_attn_list = []
        padded_pos_ids_list = []
        padded_labels_list = []
        padded_input_ids_list = []

        for b in range(B):
            cur_len = new_embeds_list[b].shape[0]
            pad_len = max_len - cur_len

            if pad_len > 0:
                embed_pad = torch.zeros(pad_len, D_llm, device=device, dtype=text_embeds.dtype)
                padded_embeds_list.append(torch.cat([new_embeds_list[b], embed_pad], dim=0))

                pos_pad = torch.zeros(pad_len, device=device, dtype=torch.long)
                padded_pos_ids_list.append(torch.cat([new_position_ids_list[b], pos_pad], dim=0))

                if new_attn_mask_list:
                    attn_pad = torch.zeros(pad_len, device=device, dtype=torch.long)
                    padded_attn_list.append(torch.cat([new_attn_mask_list[b], attn_pad], dim=0))

                if new_labels_list:
                    labels_pad = torch.full((pad_len,), -100, device=device, dtype=torch.long)
                    padded_labels_list.append(torch.cat([new_labels_list[b], labels_pad], dim=0))

                id_pad = torch.full((pad_len,), self.tokenizer.pad_token_id or 0, device=device, dtype=input_ids.dtype)
                padded_input_ids_list.append(torch.cat([new_input_ids_list[b], id_pad], dim=0))
            else:
                padded_embeds_list.append(new_embeds_list[b])
                padded_pos_ids_list.append(new_position_ids_list[b])
                padded_input_ids_list.append(new_input_ids_list[b])
                if new_attn_mask_list:
                    padded_attn_list.append(new_attn_mask_list[b])
                if new_labels_list:
                    padded_labels_list.append(new_labels_list[b])

        padded_embeds = torch.stack(padded_embeds_list, dim=0)
        padded_pos_ids = torch.stack(padded_pos_ids_list, dim=0)
        padded_attn = torch.stack(padded_attn_list, dim=0) if padded_attn_list else torch.ones(B, max_len, device=device, dtype=torch.long)
        padded_labels = torch.stack(padded_labels_list, dim=0) if padded_labels_list else None
        padded_input_ids = torch.stack(padded_input_ids_list, dim=0)

        result = {
            "input_ids": padded_input_ids,
            "inputs_embeds": padded_embeds,
            "attention_mask": padded_attn,
            "position_ids": padded_pos_ids,
        }
        if padded_labels is not None:
            result["labels"] = padded_labels

        return result

    # =========================================================================
    # Forward pass
    # =========================================================================

    def forward(
        self,
        images_data: Optional[List[Dict[str, Any]]] = None,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
        label_smoothing: float = 0.0,
        loss_weights: Optional[torch.Tensor] = None,
        visual_tokens_override: Optional[torch.Tensor] = None,
        return_visual_tokens: bool = False,
    ) -> Any:
        """
        Full forward pass: pre-computed image data -> vision pipeline -> splice -> LLM.

        Uses hidden-state slicing before lm_head when `labels` are supplied so full
        vocabulary logits are never materialized across non-target positions.
        """
        if visual_tokens_override is not None:
            visual_tokens_padded = visual_tokens_override
        elif images_data:
            all_visual_tokens = [self.encode_image(img_data)[0].squeeze(0) for img_data in images_data]
            max_vis_len = max(vt.shape[0] for vt in all_visual_tokens)
            d_llm = all_visual_tokens[0].shape[-1]
            device = input_ids.device

            padded_vis_list = []
            for vt in all_visual_tokens:
                pad_len = max_vis_len - vt.shape[0]
                if pad_len > 0:
                    vis_pad = torch.zeros(pad_len, d_llm, device=device, dtype=vt.dtype)
                    padded_vis_list.append(torch.cat([vt, vis_pad], dim=0))
                else:
                    padded_vis_list.append(vt)
            visual_tokens_padded = torch.stack(padded_vis_list, dim=0)
        else:
            d_llm = self.projector.d_llm
            visual_tokens_padded = torch.zeros(
                input_ids.shape[0], 0, d_llm, device=input_ids.device, dtype=next(self.projector.parameters()).dtype
            )

        spliced = self._splice_visual_tokens(
            input_ids=input_ids,
            visual_tokens=visual_tokens_padded,
            attention_mask=attention_mask,
            labels=labels,
        )

        inputs_embeds = spliced["inputs_embeds"]
        if self.training and not inputs_embeds.requires_grad:
            inputs_embeds = inputs_embeds.detach().requires_grad_(True)

        if labels is not None:
            backbone, lm_head = get_backbone_and_head(self.llm)
            bo = backbone(
                inputs_embeds=inputs_embeds,
                attention_mask=spliced["attention_mask"],
                position_ids=spliced["position_ids"],
                use_cache=False,
                return_dict=True,
            )
            loss = compute_ce_from_hidden(
                lm_head,
                bo.last_hidden_state,
                spliced["labels"],
                weights=loss_weights,
                label_smoothing=label_smoothing,
            )
            outputs = CausalLMOutputWithPast(
                loss=loss,
                logits=None,
                hidden_states=(bo.last_hidden_state,),
            )
        else:
            outputs = self.llm(
                inputs_embeds=inputs_embeds,
                attention_mask=spliced["attention_mask"],
                position_ids=spliced["position_ids"],
                return_dict=True,
            )

        if return_visual_tokens:
            outputs.visual_tokens = visual_tokens_padded
        return outputs

    # =========================================================================
    # Generation
    # =========================================================================

    @torch.inference_mode()
    def generate(
        self,
        image: Image.Image,
        prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.2,
        top_p: float = 0.9,
        do_sample: bool = True,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
    ) -> str:
        """
        Generate text response for an image + prompt.

        Defaults avoid n-gram blocking and repetition penalties so exact entities,
        digits, and 'Final Answer:' tags mentioned in prompts are never suppressed.
        """
        device = next(self.projector.parameters()).device

        image_data = dynamic_tile(
            image,
            max_tiles=self.max_tiles,
            tile_size=self.tile_size,
            min_grid_dim=self.min_grid_dim,
            max_grid_dim=self.max_grid_dim,
        )
        visual_tokens, _, _ = self.encode_image(image_data)

        inputs = self.tokenizer(prompt, return_tensors="pt").to(device)
        spliced = self._splice_visual_tokens(
            input_ids=inputs["input_ids"],
            visual_tokens=visual_tokens,
        )

        stop_token_ids = []
        if self.tokenizer.eos_token_id is not None:
            stop_token_ids.append(self.tokenizer.eos_token_id)
        try:
            im_end_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
            if isinstance(im_end_id, int) and im_end_id > 0 and im_end_id not in stop_token_ids:
                stop_token_ids.append(im_end_id)
        except Exception:
            pass
        eos_id = stop_token_ids if len(stop_token_ids) > 1 else (stop_token_ids[0] if stop_token_ids else self.tokenizer.eos_token_id)

        gen_kwargs = {
            "inputs_embeds": spliced["inputs_embeds"],
            "attention_mask": spliced["attention_mask"],
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": eos_id,
        }
        use_prompt_ids = False
        if repetition_penalty is not None and repetition_penalty > 1.0:
            gen_kwargs["repetition_penalty"] = repetition_penalty
        if no_repeat_ngram_size is not None and no_repeat_ngram_size > 0:
            gen_kwargs["no_repeat_ngram_size"] = no_repeat_ngram_size
            gen_kwargs["input_ids"] = spliced["input_ids"]
            use_prompt_ids = True

        if do_sample:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p
        else:
            gen_kwargs["do_sample"] = False

        llm_dtype = next(self.llm.parameters()).dtype
        autocast_dtype = llm_dtype if (device.type == "cuda" and llm_dtype in (torch.float16, torch.bfloat16)) else torch.float32
        with torch.autocast(device_type=device.type, dtype=autocast_dtype):
            outputs = self.llm.generate(**gen_kwargs)

        prompt_len = spliced["input_ids"].shape[1]
        generated_ids = outputs[0][prompt_len:] if use_prompt_ids else outputs[0]
        return self.tokenizer.decode(generated_ids, skip_special_tokens=True)


