"""Optional PyTorch Backend Mirror for Free-GPU Training (Kaggle T4 x2 / Colab).

Not imported unless torch is installed (e.g., on GPU training environments).
Exports weights directly into MAYA's portable .npz checkpoint format.
"""

from __future__ import annotations

from typing import Dict
import numpy as np

from intelligence.model.config import MayaModelConfig


def is_torch_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def build_torch_model(config: MayaModelConfig):
    """Constructs a PyTorch nn.Module matching MayaTransformerLM parameter keys."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))
            self.eps = eps

        def forward(self, x):
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

    class Block(nn.Module):
        def __init__(self, cfg: MayaModelConfig):
            super().__init__()
            self.norm1 = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
            self.wq = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.wk = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.wv = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.wo = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.norm2 = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
            self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
            self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
            self.n_heads = cfg.n_heads
            self.head_dim = cfg.head_dim

        def forward(self, x):
            B, T, D = x.shape
            h = self.norm1(x)
            q = self.wq(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.wk(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            v = self.wv(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + self.wo(attn.transpose(1, 2).contiguous().view(B, T, D))
            h2 = self.norm2(x)
            x = x + self.w_down(F.gelu(self.w_up(h2), approximate="tanh"))
            return x

    class MayaTorchTransformer(nn.Module):
        def __init__(self, cfg: MayaModelConfig):
            super().__init__()
            self.cfg = cfg
            self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
            self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
            self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
            self.norm_f = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        def forward(self, idx):
            B, T = idx.shape
            pos = torch.arange(T, device=idx.device)
            x = self.tok_emb(idx) + self.pos_emb(pos)[None, :, :]
            for b in self.blocks:
                x = b(x)
            return self.lm_head(self.norm_f(x))

        def export_numpy_params(self) -> Dict[str, np.ndarray]:
            out: Dict[str, np.ndarray] = {
                "w_tok": self.tok_emb.weight.detach().cpu().numpy().astype(np.float32),
                "w_pos": self.pos_emb.weight.detach().cpu().numpy().astype(np.float32),
                "gamma_f": self.norm_f.weight.detach().cpu().numpy().astype(np.float32),
                "w_lm": self.lm_head.weight.detach().cpu().numpy().T.astype(np.float32),
            }
            for l, blk in enumerate(self.blocks):
                out[f"b{l}.gamma1"] = blk.norm1.weight.detach().cpu().numpy().astype(np.float32)
                out[f"b{l}.wq"] = blk.wq.weight.detach().cpu().numpy().T.astype(np.float32)
                out[f"b{l}.wk"] = blk.wk.weight.detach().cpu().numpy().T.astype(np.float32)
                out[f"b{l}.wv"] = blk.wv.weight.detach().cpu().numpy().T.astype(np.float32)
                out[f"b{l}.wo"] = blk.wo.weight.detach().cpu().numpy().T.astype(np.float32)
                out[f"b{l}.gamma2"] = blk.norm2.weight.detach().cpu().numpy().astype(np.float32)
                out[f"b{l}.w_up"] = blk.w_up.weight.detach().cpu().numpy().T.astype(np.float32)
                out[f"b{l}.w_down"] = blk.w_down.weight.detach().cpu().numpy().T.astype(np.float32)
            return out

    return MayaTorchTransformer(config)
