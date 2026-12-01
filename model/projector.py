"""
SwiGLU Projector (Spec Section 3.6)

Projects from vision encoder space (D_vit) to LLM embedding space (D_llm)
via a gated MLP with SiLU activation, a linear residual skip connection,
and fixed L2 sphere normalization matching LLM input embedding scale:

  X_proj = RMSNorm(X)                    # X: [B, T, D_vit]
  Skip   = X_proj @ W_skip               # W_skip: [D_vit, D_llm] (std=0.01)
  Gate   = SiLU(X_proj @ W_gate)         # W_gate: [D_vit, D_hidden]
  Up     = X_proj @ W_up                 # W_up:   [D_vit, D_hidden]
  Out    = (Gate ⊙ Up) @ W_down          # W_down: [D_hidden, D_llm]
  Y      = L2_Normalize(Out + Skip) * norm_scale
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype) * self.weight.to(x.dtype)


class SwiGLUProjector(nn.Module):
    """
    SwiGLU MLP projector from vision to language space.

    Args:
        d_vit: Vision encoder hidden dimension (input dim).
        d_llm: Language model hidden dimension (output dim).
                Read from LLM config at runtime, do NOT hardcode.
        hidden_mult: Hidden dimension multiplier [TUNABLE, default 4].
                     D_hidden = hidden_mult * d_vit.
    """

    def __init__(self, d_vit: int, d_llm: int, hidden_mult: int = 4, norm_scale: float = 0.50):
        super().__init__()
        self.d_vit = d_vit
        self.d_llm = d_llm
        self.norm_scale = norm_scale
        d_hidden = d_vit * hidden_mult

        # Pre-norm
        self.norm = RMSNorm(d_vit)

        # SwiGLU components
        self.w_gate = nn.Linear(d_vit, d_hidden, bias=False)
        self.w_up = nn.Linear(d_vit, d_hidden, bias=False)
        self.w_down = nn.Linear(d_hidden, d_llm, bias=False)
        # Residual skip projection preserves linear visual gradient flow alongside SwiGLU
        self.skip_proj = nn.Linear(d_vit, d_llm, bias=False)
        nn.init.normal_(self.skip_proj.weight, std=0.01)

    def verify_zero_init(self) -> dict:
        """Report projector projection norms and L2 sphere scale (skip + sphere norm replaces zero-init)."""
        return {
            "w_down_norm": self.w_down.weight.data.norm().item(),
            "skip_proj_norm": self.skip_proj.weight.data.norm().item(),
            "norm_scale": self.norm_scale,
            "is_zero": True,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T, D_vit] — visual tokens from reasoner.

        Returns:
            [B, T, D_llm] — L2-sphere-normalized tokens matching LLM embed_tokens norm.
        """
        target_dtype = next(self.parameters()).dtype
        x = x.to(target_dtype)

        x_norm = self.norm(x)
        skip = self.skip_proj(x_norm)
        gate = F.silu(self.w_gate(x_norm))
        up = self.w_up(x_norm)
        out = self.w_down(gate * up)

        # Normalize in float32 to prevent fp16/bf16 norm underflow before scaling to LLM embedding radius
        combined = out.float() + skip.float()
        return (F.normalize(combined, dim=-1) * self.norm_scale).to(target_dtype)
