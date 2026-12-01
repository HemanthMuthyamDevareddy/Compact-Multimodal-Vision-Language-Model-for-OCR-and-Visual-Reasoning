"""
Visual Reasoning Engine — 2-Layer Transformer (Spec Section 3.5)

A lightweight 2-layer transformer that processes the combined macro + micro
visual token sequence with:
  - Pre-norm (RMSNorm before attention and before MLP)
  - 2D-RoPE applied inside attention (rotates Q/K only)
  - Windowed attention: micro tiles attend to self + 8 neighbors + macro
  - SwiGLU MLP with 4x expansion
  - Zero-init on attention o_proj and MLP w_down with non-zero LayerScale gamma (0.1)

Zero-initializing only the output projections while keeping gamma non-zero makes each
block an exact identity function at initialization WITHOUT suffering double-zero
gradient deadlock (where dL/dgamma = 0 and dL/dW = 0 simultaneously).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint_utils
from typing import List, Optional, Tuple

from model.rope_2d import apply_rope_2d
from model.attention_mask import build_windowed_attention_mask


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype) * self.weight.to(x.dtype)


class SwiGLUMLP(nn.Module):
    """
    SwiGLU MLP block with zero-initialized down projection.

    Gate = SiLU(x @ W_gate)
    Up   = x @ W_up
    Out  = (Gate ⊙ Up) @ W_down   (W_down zero-init)
    """

    def __init__(self, dim: int, expansion: int = 4):
        super().__init__()
        hidden = dim * expansion
        self.w_gate = nn.Linear(dim, hidden, bias=False)
        self.w_up = nn.Linear(dim, hidden, bias=False)
        self.w_down = nn.Linear(hidden, dim, bias=False)

        # Zero-init: makes block an identity at init
        nn.init.zeros_(self.w_down.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = F.silu(self.w_gate(x))
        up = self.w_up(x)
        return self.w_down(gate * up)


class WindowedSelfAttention(nn.Module):
    """
    Multi-head self-attention with 2D-RoPE and windowed attention mask.

    2D-RoPE is applied INSIDE this module to Q and K only.
    The windowed mask is passed in from the parent module.
    """

    def __init__(self, dim: int, num_heads: int = 16, num_kv_heads: int = 4, rope_base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = dim // num_heads
        self.rope_base = rope_base
        self.scale = self.head_dim ** -0.5

        assert dim % num_heads == 0, f"dim {dim} not divisible by num_heads {num_heads}"
        assert num_heads % num_kv_heads == 0, f"num_heads {num_heads} not divisible by num_kv_heads {num_kv_heads}"
        self.num_queries_per_kv = num_heads // num_kv_heads

        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        # Zero-init o_proj so attention branch starts as identity when paired with non-zero gamma
        nn.init.zeros_(self.o_proj.weight)

    def forward(
        self,
        x: torch.Tensor,
        coords: torch.Tensor,
        attn_mask: Optional[torch.BoolTensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: [B, T, D]
            coords: [B, T, 2] — (row, col) integer coords per token
            attn_mask: [T, T] bool — True=can attend, False=masked

        Returns:
            [B, T, D]
        """
        B, T, D = x.shape

        # Project to Q, K, V
        q = self.q_proj(x).reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).reshape(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).reshape(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        # q: [B, H, T, head_dim], k, v: [B, KV_H, T, head_dim]

        # Apply 2D-RoPE to Q and K (NEVER to V or the residual)
        q, k = apply_rope_2d(q, k, coords, base=self.rope_base)

        # Broadcast KV heads to match Q heads for GQA
        if self.num_queries_per_kv > 1:
            k = torch.repeat_interleave(k, repeats=self.num_queries_per_kv, dim=1)
            v = torch.repeat_interleave(v, repeats=self.num_queries_per_kv, dim=1)

        # Scaled dot-product attention with mask (SDPA optimization)
        if hasattr(F, "scaled_dot_product_attention"):
            sdpa_mask = attn_mask.unsqueeze(0).unsqueeze(0) if attn_mask is not None else None
            attn_output = F.scaled_dot_product_attention(q, k, v, attn_mask=sdpa_mask)
        else:
            attn_weights = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, H, T, T]
            if attn_mask is not None:
                attn_mask_expanded = attn_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, T, T]
                attn_weights = attn_weights.masked_fill(~attn_mask_expanded, -10000.0)
            attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(x.dtype)
            attn_output = torch.matmul(attn_weights, v)  # [B, H, T, head_dim]

        # Reshape back
        attn_output = attn_output.transpose(1, 2).reshape(B, T, D)
        return self.o_proj(attn_output)


class VisualReasonerBlock(nn.Module):
    """
    Single transformer block with pre-norm, windowed attention, SwiGLU MLP,
    and LayerScale (gamma init 0.0).
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 16,
        num_kv_heads: int = 4,
        mlp_expansion: int = 4,
        gamma_init: float = 0.1,
        rope_base: float = 10000.0,
    ):
        super().__init__()
        # Pre-norm layers
        self.attn_norm = RMSNorm(dim)
        self.mlp_norm = RMSNorm(dim)

        # Attention
        self.attention = WindowedSelfAttention(dim, num_heads, num_kv_heads, rope_base)

        # MLP (SwiGLU, down_proj zero-init)
        self.mlp = SwiGLUMLP(dim, mlp_expansion)

        # LayerScale: learnable scalar gamma, init to 0
        # Multiplies ENTIRE block residual before adding to input
        self.gamma_attn = nn.Parameter(torch.tensor(gamma_init))
        self.gamma_mlp = nn.Parameter(torch.tensor(gamma_init))

    def forward(
        self,
        x: torch.Tensor,
        coords: torch.Tensor,
        attn_mask: Optional[torch.BoolTensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: [B, T, D]
            coords: [B, T, 2]
            attn_mask: [T, T] bool

        Returns:
            [B, T, D]
        """
        # Attention block with pre-norm and LayerScale
        residual = x
        x_norm = self.attn_norm(x)
        attn_out = self.attention(x_norm, coords, attn_mask)
        x = residual + self.gamma_attn * attn_out

        # MLP block with pre-norm and LayerScale
        residual = x
        x_norm = self.mlp_norm(x)
        mlp_out = self.mlp(x_norm)
        x = residual + self.gamma_mlp * mlp_out

        return x


class VisualReasoner(nn.Module):
    """
    2-layer Visual Reasoning Transformer.

    Processes the combined macro + micro visual token sequence with
    2D-RoPE and windowed attention.

    Args:
        dim: Hidden size = D_vit (default 1024).
        num_layers: Number of transformer layers (default 2).
        num_heads: Number of attention heads (default 16).
        mlp_expansion: MLP hidden dim multiplier (default 4).
        gamma_init: LayerScale gamma initial value (default 0.0).
        rope_base: RoPE base frequency (default 10000.0).
        use_gradient_checkpointing: Enable gradient checkpointing (default False).
    """

    def __init__(
        self,
        dim: int = 1024,
        num_layers: int = 2,
        num_heads: int = 16,
        num_kv_heads: int = 4,
        mlp_expansion: int = 4,
        gamma_init: float = 0.1,
        rope_base: float = 10000.0,
        use_gradient_checkpointing: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.use_gradient_checkpointing = use_gradient_checkpointing

        self.layers = nn.ModuleList([
            VisualReasonerBlock(
                dim=dim,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                mlp_expansion=mlp_expansion,
                gamma_init=gamma_init,
                rope_base=rope_base,
            )
            for _ in range(num_layers)
        ])

    def verify_zero_init(self) -> dict:
        """
        Verify exact-identity zero-init on output projections (o_proj & w_down)
        with non-zero LayerScale gammas to avoid double-zero gradient deadlock.
        """
        results = {}
        for i, layer in enumerate(self.layers):
            o_norm = layer.attention.o_proj.weight.data.norm().item()
            down_norm = layer.mlp.w_down.weight.data.norm().item()
            gamma_attn = layer.gamma_attn.data.item()
            gamma_mlp = layer.gamma_mlp.data.item()
            no_deadlock = abs(gamma_attn) > 1e-6 and abs(gamma_mlp) > 1e-6
            results[f"layer_{i}"] = {
                "o_proj_norm": o_norm,
                "down_proj_norm": down_norm,
                "gamma_attn": gamma_attn,
                "gamma_mlp": gamma_mlp,
                "is_zero": o_norm < 1e-6 and down_norm < 1e-6 and no_deadlock,
            }
        return results

    def forward(
        self,
        x: torch.Tensor,
        coords: torch.Tensor,
        attn_mask: Optional[torch.BoolTensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: [B, T, D_vit] — combined macro + micro tokens
            coords: [B, T, 2] — (row, col) per token, macro = (-1, -1)
            attn_mask: [T, T] bool — windowed attention mask

        Returns:
            [B, T, D_vit]
        """
        # Match layer dtype to prevent fp16 vs fp32 mismatch
        x = x.to(next(self.parameters()).dtype)

        for layer in self.layers:
            if self.use_gradient_checkpointing and self.training and x.requires_grad:
                x = checkpoint_utils.checkpoint(
                    layer, x, coords, attn_mask,
                    use_reentrant=False,
                )
            else:
                x = layer(x, coords, attn_mask)
        return x
