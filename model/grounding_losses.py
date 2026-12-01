"""
Visual Grounding Losses, Memory-Efficient CE, & SVD Subspace Direction Tracker.

Implements the empirically verified Method-B grounding components:
  1. Hidden-state slicing before lm_head (~1.8 GB VRAM reduction on large vocabs).
  2. Cross-image visual decorrelation loss to prevent projector mode collapse.
  3. Intra-image spatial patch diversity penalty (Gram off-diagonal regularizer).
  4. Real-vs-Black image counterfactual margin loss to enforce visual reliance.
  5. Cosine-decaying SigLIP global alignment head (used in Stage 1, decayed to 0).
  6. Periodic weight delta + top-k SVD direction snapshots for subspace polishing.
"""

import math
import os
from collections import deque
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def get_backbone_and_head(llm: nn.Module) -> Tuple[nn.Module, nn.Module]:
    """Extract the transformer backbone and lm_head cleanly for PEFT or plain HF causal LMs."""
    if hasattr(llm, "get_base_model"):
        base = llm.get_base_model()
        return base.model, base.lm_head
    return llm.model, llm.lm_head


def compute_ce_from_hidden(
    lm_head: nn.Module,
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
    weights: Optional[torch.Tensor] = None,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """
    Compute autoregressive cross-entropy by slicing valid shifted positions BEFORE lm_head.
    Avoids materializing full [B, seq_len, vocab_size] float32 logits during training.
    """
    shift_h = hidden_states[:, :-1, :]
    shift_l = labels[:, 1:]
    mask = shift_l != -100
    if mask.sum().item() == 0:
        return hidden_states.sum() * 0.0

    valid_h = shift_h[mask]
    valid_l = shift_l[mask]
    logits = lm_head(valid_h).float()
    per_tok = F.cross_entropy(logits, valid_l, reduction="none", label_smoothing=label_smoothing)
    if weights is None:
        return per_tok.mean()
    valid_w = weights[:, 1:][mask].float()
    return (per_tok * valid_w).sum() / valid_w.sum().clamp(min=1e-6)


def spatial_patch_diversity_loss(
    visual_tokens: torch.Tensor,
    max_tokens: int = 128,
    weight: float = 0.20,
) -> torch.Tensor:
    """Penalize off-diagonal Gram cosine similarity across visual patches within an image."""
    if weight <= 0.0:
        return visual_tokens.new_zeros(())
    vt = visual_tokens.reshape(-1, visual_tokens.shape[-1]).float()
    step = max(1, vt.shape[0] // max_tokens)
    vt_sub = F.normalize(vt[::step], dim=-1)
    gram = vt_sub @ vt_sub.T
    n = gram.size(0)
    if n <= 1:
        return visual_tokens.new_zeros(())
    eye = torch.eye(n, device=gram.device, dtype=gram.dtype)
    return weight * ((gram - eye).pow(2).sum() / (n * (n - 1)))


def black_image_margin_loss(
    ce_real: torch.Tensor,
    ce_black: torch.Tensor,
    margin: float = 0.25,
    weight: float = 0.50,
) -> torch.Tensor:
    """Encourage real-image loss to stay at least `margin` below a blank black image."""
    if weight <= 0.0:
        return ce_real.new_zeros(())
    return weight * F.relu((ce_real - ce_black.detach()) + margin)


def cosine_decay_weight(step: int, total_steps: int, start_w: float, end_w: float = 0.0) -> float:
    """Cosine decay from `start_w` to `end_w` across `total_steps`."""
    if total_steps <= 0 or start_w == end_w:
        return end_w
    frac = min(1.0, max(0.0, step / float(total_steps)))
    return end_w + 0.5 * (start_w - end_w) * (1.0 + math.cos(math.pi * frac))


class CrossImageMemoryBank:
    """FIFO queue of normalized mean visual embeddings for cross-image decorrelation."""

    def __init__(self, capacity: int = 24):
        self.bank: deque = deque(maxlen=capacity)

    def decorrelation_loss(
        self,
        visual_tokens: torch.Tensor,
        weight: float = 2.0,
        min_bank: int = 4,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute squared cosine overlap against recent images and return (loss, pooled_embed)."""
        vt_f = visual_tokens.reshape(-1, visual_tokens.shape[-1]).float()
        v_pool = F.normalize(vt_f.mean(dim=0, keepdim=True), dim=-1)
        if weight > 0.0 and len(self.bank) >= min_bank:
            bank_tensor = torch.cat(list(self.bank), dim=0).to(v_pool.device)
            loss = weight * (v_pool @ bank_tensor.T).pow(2).mean()
        else:
            loss = v_pool.new_zeros(())
        return loss, v_pool.detach()

    def push(self, pooled_embed: torch.Tensor) -> None:
        self.bank.append(pooled_embed.detach().clone())


class SiglipGlobalAlignmentHead(nn.Module):
    """Lightweight global attention-pool + learnable temperature SigLIP loss for Stage-1 alignment."""

    def __init__(self, d_llm: int, init_scale_log: float = math.log(10.0), init_bias: float = -2.0):
        super().__init__()
        self.q_pool = nn.Parameter(torch.randn(1, d_llm) * 0.02)
        self.logit_scale = nn.Parameter(torch.tensor(init_scale_log))
        self.logit_bias = nn.Parameter(torch.tensor(init_bias))

    def pool_visual(self, visual_tokens: torch.Tensor) -> torch.Tensor:
        """Attention-pool visual tokens [B, T, D] -> normalized [B, D]."""
        vt = visual_tokens.reshape(-1, visual_tokens.shape[-1]).float()
        q = self.q_pool.to(vt.device, dtype=torch.float32)
        attn = F.softmax((vt @ q.T).squeeze(-1) / math.sqrt(vt.shape[-1]), dim=0)
        return F.normalize((attn.unsqueeze(-1) * vt).sum(dim=0, keepdim=True), dim=-1)

    def forward(self, vis_vec: torch.Tensor, text_embeds: torch.Tensor, bank: CrossImageMemoryBank) -> torch.Tensor:
        """Binary SigLIP pairwise loss over current positive pair and bank negatives."""
        t_pool = F.normalize(text_embeds.float().mean(dim=0, keepdim=True), dim=-1)
        if len(bank.bank) < 4:
            return vis_vec.new_zeros(())
        all_vis = torch.cat([vis_vec] + list(bank.bank)[:7], dim=0).to(t_pool.device)
        scale = self.logit_scale.exp().clamp(max=50.0)
        logits = scale * (t_pool @ all_vis.T) + self.logit_bias
        targets = torch.zeros_like(logits)
        targets[0, 0] = 1.0
        pos_weight = torch.tensor([float(all_vis.size(0) - 1)], device=logits.device)
        return F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight)


class SubspaceDirectionTracker:
    """Captures periodic weight delta norms, step cosines, and top-k SVD (U, S, Vh) directions."""

    def __init__(self, model: nn.Module, out_dir: str, top_k: int = 16):
        self.out_dir = out_dir
        self.top_k = top_k
        os.makedirs(self.out_dir, exist_ok=True)
        self.base_bridge = {
            mname: {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
            for mname, mod in self._bridge_modules(model).items()
        }
        self.prev_deltas: Dict[str, torch.Tensor] = {}

    @staticmethod
    def _bridge_modules(model: nn.Module) -> Dict[str, nn.Module]:
        return {
            "pixel_unshuffle": model.pixel_unshuffle,
            "visual_reasoner": model.visual_reasoner,
            "projector": model.projector,
        }

    def snapshot(self, model: nn.Module, step_tag: str, include_lora: bool = False) -> str:
        summary: Dict[str, Dict[str, Any]] = {}
        svd_topk: Dict[str, Dict[str, torch.Tensor]] = {}

        for mname, mod in self._bridge_modules(model).items():
            for pname, p in mod.named_parameters():
                fname = f"{mname}.{pname}"
                base = self.base_bridge[mname][pname].float()
                dw = p.detach().cpu().float() - base
                self._record_tensor(fname, dw, base.norm().item(), summary, svd_topk)

        if include_lora and hasattr(model, "llm"):
            for n, p in model.llm.named_parameters():
                if "lora_B" in n:
                    cur = p.detach().cpu().float()
                    self._record_tensor(f"llm.{n}", cur, None, summary, svd_topk)

        out_path = os.path.join(self.out_dir, f"{step_tag}.pt")
        torch.save({"tag": step_tag, "summary": summary, "svd_top16": svd_topk}, out_path)
        return out_path

    def _record_tensor(
        self,
        fname: str,
        dw: torch.Tensor,
        base_norm: Optional[float],
        summary: Dict[str, Dict[str, Any]],
        svd_topk: Dict[str, Dict[str, torch.Tensor]],
    ) -> None:
        dw_norm = dw.norm().item()
        prev = self.prev_deltas.get(fname)
        step_cos = 0.0
        if prev is not None and (dw - prev).norm().item() > 1e-8 and prev.norm().item() > 1e-8:
            step_cos = F.cosine_similarity((dw - prev).reshape(-1), dw.reshape(-1), dim=0).item()
        self.prev_deltas[fname] = dw.clone()

        entry: Dict[str, Any] = {"dw_norm": round(dw_norm, 5), "step_cos": round(step_cos, 4)}
        if base_norm is not None:
            entry["rel_pct"] = round(dw_norm / max(1e-8, base_norm) * 100, 2)

        if dw.ndim == 2 and min(dw.shape) >= 8 and dw_norm > 1e-6:
            u, s, vh = torch.linalg.svd(dw, full_matrices=False)
            k = min(self.top_k, s.shape[0])
            total_e = (s ** 2).sum().clamp(min=1e-12)
            entry["top1_e"] = round((s[0] ** 2 / total_e).item() * 100, 1)
            entry["top8_e"] = round(((s[:min(8, k)] ** 2).sum() / total_e).item() * 100, 1)
            svd_topk[fname] = {"U": u[:, :k].half(), "S": s[:k].float(), "Vh": vh[:k, :].half()}

        summary[fname] = entry
