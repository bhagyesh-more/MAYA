"""Optional PyTorch GPU Backend for Free-GPU Pretraining / SFT (Kaggle T4 x2 / Colab).

Zero runtime dependency for MAYA CPU inference/serving (which uses pure NumPy).
Supports gradient checkpointing and lossless weight export/import with MayaTransformerLM.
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


def build_torch_model(config: MayaModelConfig, use_grad_checkpoint: bool = False):
    """Instantiate an equivalent PyTorch transformer ready for CUDA / AMP / DataParallel training."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))
            self.eps = eps

        def forward(self, x):
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

    class Block(nn.Module):
        def __init__(self, cfg: MayaModelConfig):
            super().__init__()
            self.cfg = cfg
            self.norm1 = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
            self.wq = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.wk = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.wv = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.wo = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.norm2 = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
            self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
            self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

        def forward(self, x):
            b, t, d = x.shape
            h = self.cfg.n_heads
            hd = self.cfg.head_dim
            h1 = self.norm1(x)
            q = self.wq(h1).view(b, t, h, hd).transpose(1, 2)
            k = self.wk(h1).view(b, t, h, hd).transpose(1, 2)
            v = self.wv(h1).view(b, t, h, hd).transpose(1, 2)
            ctx = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            ctx = ctx.transpose(1, 2).contiguous().view(b, t, d)
            x = x + self.wo(ctx)
            h2 = self.norm2(x)
            x = x + self.w_down(F.gelu(self.w_up(h2), approximate="tanh"))
            return x

    class MayaTorchTransformer(nn.Module):
        def __init__(self, cfg: MayaModelConfig, grad_checkpoint: bool = False):
            super().__init__()
            self.cfg = cfg
            self.use_grad_checkpoint = grad_checkpoint
            self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
            self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
            self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
            self.norm_f = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        def forward(self, idx):
            _, t = idx.shape
            pos = torch.arange(t, device=idx.device)
            x = self.tok_emb(idx) + self.pos_emb(pos)[None, :, :]
            for b in self.blocks:
                if self.use_grad_checkpoint and self.training and torch.is_grad_enabled():
                    x = checkpoint(b, x, use_reentrant=False)
                else:
                    x = b(x)
            return self.lm_head(self.norm_f(x))

        def export_numpy_params(self) -> Dict[str, np.ndarray]:
            """Convert PyTorch parameters into MAYA NumPy MayaTransformerLM tensor dictionary."""
            sd = {k: v.detach().cpu().float().numpy() for k, v in self.state_dict().items()}
            out: Dict[str, np.ndarray] = {
                "w_tok": sd["tok_emb.weight"],
                "w_pos": sd["pos_emb.weight"],
                "gamma_f": sd["norm_f.weight"],
                "w_lm": sd["lm_head.weight"].T.copy(),
            }
            for i in range(self.cfg.n_layers):
                p = f"blocks.{i}"
                out[f"b{i}.gamma1"] = sd[f"{p}.norm1.weight"]
                out[f"b{i}.wq"] = sd[f"{p}.wq.weight"].T.copy()
                out[f"b{i}.wk"] = sd[f"{p}.wk.weight"].T.copy()
                out[f"b{i}.wv"] = sd[f"{p}.wv.weight"].T.copy()
                out[f"b{i}.wo"] = sd[f"{p}.wo.weight"].T.copy()
                out[f"b{i}.gamma2"] = sd[f"{p}.norm2.weight"]
                out[f"b{i}.w_up"] = sd[f"{p}.w_up.weight"].T.copy()
                out[f"b{i}.w_down"] = sd[f"{p}.w_down.weight"].T.copy()
            return out

        def import_numpy_params(self, params: Dict[str, np.ndarray]) -> None:
            """Load NumPy MayaTransformerLM weights into this PyTorch model."""
            sd = {
                "tok_emb.weight": torch.from_numpy(params["w_tok"]),
                "pos_emb.weight": torch.from_numpy(params["w_pos"]),
                "norm_f.weight": torch.from_numpy(params["gamma_f"]),
                "lm_head.weight": torch.from_numpy(params["w_lm"].T.copy()),
            }
            for i in range(self.cfg.n_layers):
                p = f"blocks.{i}"
                sd[f"{p}.norm1.weight"] = torch.from_numpy(params[f"b{i}.gamma1"])
                sd[f"{p}.wq.weight"] = torch.from_numpy(params[f"b{i}.wq"].T.copy())
                sd[f"{p}.wk.weight"] = torch.from_numpy(params[f"b{i}.wk"].T.copy())
                sd[f"{p}.wv.weight"] = torch.from_numpy(params[f"b{i}.wv"].T.copy())
                sd[f"{p}.wo.weight"] = torch.from_numpy(params[f"b{i}.wo"].T.copy())
                sd[f"{p}.norm2.weight"] = torch.from_numpy(params[f"b{i}.gamma2"])
                sd[f"{p}.w_up.weight"] = torch.from_numpy(params[f"b{i}.w_up"].T.copy())
                sd[f"{p}.w_down.weight"] = torch.from_numpy(params[f"b{i}.w_down"].T.copy())
            self.load_state_dict(sd, strict=True)

    return MayaTorchTransformer(config, grad_checkpoint=use_grad_checkpoint)
