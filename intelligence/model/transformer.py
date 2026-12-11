"""MAYA Native Decoder-Only Causal Transformer Language Model (Pure NumPy).

Implements:
- Token + positional embeddings
- Pre-RMSNorm, Causal Multi-Head Self-Attention, GELU MLP, Residual connections
- Exact analytical forward & backward pass (backpropagation through all layers)
- Autoregressive generation with temperature, top-k, top-p, and repetition penalty

Zero external AI APIs or heavy ML frameworks required at runtime.
"""

from __future__ import annotations

import math
from typing import Dict, Iterator, List, Optional, Sequence, Tuple
import numpy as np

from intelligence.model.config import MayaModelConfig


def _rms_norm_forward(x: np.ndarray, gamma: np.ndarray, eps: float) -> Tuple[np.ndarray, Tuple]:
    # x: [T, D]
    ms = np.mean(x * x, axis=-1, keepdims=True)
    rrms = 1.0 / np.sqrt(ms + eps)
    x_norm = x * rrms
    out = x_norm * gamma
    return out, (x, rrms, x_norm, gamma)


def _rms_norm_backward(dout: np.ndarray, cache: Tuple) -> Tuple[np.ndarray, np.ndarray]:
    x, rrms, x_norm, gamma = cache
    d_model = x.shape[-1]
    dgamma = np.sum(dout * x_norm, axis=0)
    dx_norm = dout * gamma
    # d/dx (x * rrms) = rrms * (dx_norm - x_norm * mean(dx_norm * x_norm))
    dot = np.mean(dx_norm * x_norm, axis=-1, keepdims=True)
    dx = rrms * (dx_norm - x_norm * dot)
    return dx, dgamma


def _gelu_forward(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    # Tanh approximation of GELU
    c = math.sqrt(2.0 / math.pi)
    inner = c * (x + 0.044715 * (x ** 3))
    t = np.tanh(inner)
    out = 0.5 * x * (1.0 + t)
    return out, (x, t, c)


def _gelu_backward(dout: np.ndarray, cache: Tuple) -> np.ndarray:
    x, t, c = cache
    sech2 = 1.0 - t * t
    dinner = c * (1.0 + 3.0 * 0.044715 * (x * x))
    dgelu = 0.5 * (1.0 + t) + 0.5 * x * sech2 * dinner
    return dout * dgelu


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=axis, keepdims=True)


class MayaTransformerLM:
    """Native causal decoder-only Transformer with exact analytical gradients."""

    def __init__(self, config: MayaModelConfig):
        self.config = config
        rng = np.random.default_rng(config.seed)
        d = config.d_model
        ff = config.d_ff

        self.params: Dict[str, np.ndarray] = {}
        self.params["w_tok"] = (rng.normal(0.0, 0.02, (config.vocab_size, d))).astype(np.float32)
        self.params["w_pos"] = (rng.normal(0.0, 0.02, (config.max_seq_len, d))).astype(np.float32)

        scale = 0.02 / math.sqrt(2.0 * config.n_layers)
        for l in range(config.n_layers):
            self.params[f"b{l}.gamma1"] = np.ones(d, dtype=np.float32)
            self.params[f"b{l}.wq"] = rng.normal(0.0, 0.02, (d, d)).astype(np.float32)
            self.params[f"b{l}.wk"] = rng.normal(0.0, 0.02, (d, d)).astype(np.float32)
            self.params[f"b{l}.wv"] = rng.normal(0.0, 0.02, (d, d)).astype(np.float32)
            self.params[f"b{l}.wo"] = rng.normal(0.0, scale, (d, d)).astype(np.float32)

            self.params[f"b{l}.gamma2"] = np.ones(d, dtype=np.float32)
            self.params[f"b{l}.w_up"] = rng.normal(0.0, 0.02, (d, ff)).astype(np.float32)
            self.params[f"b{l}.w_down"] = rng.normal(0.0, scale, (ff, d)).astype(np.float32)

        self.params["gamma_f"] = np.ones(d, dtype=np.float32)
        self.params["w_lm"] = rng.normal(0.0, 0.02, (d, config.vocab_size)).astype(np.float32)

    def parameter_count(self) -> int:
        return int(sum(arr.size for arr in self.params.values()))

    def forward(self, token_ids: Sequence[int]) -> Tuple[np.ndarray, Dict]:
        """Runs causal forward pass for a single sequence [T] -> logits [T, vocab_size]."""
        ids = np.asarray(token_ids, dtype=np.int64)
        t_len = len(ids)
        if t_len == 0:
            raise ValueError("token_ids cannot be empty.")
        if t_len > self.config.max_seq_len:
            ids = ids[-self.config.max_seq_len :]
            t_len = len(ids)

        d = self.config.d_model
        h_num = self.config.n_heads
        h_dim = self.config.head_dim

        x = self.params["w_tok"][ids] + self.params["w_pos"][:t_len]  # [T, D]
        causal_mask = np.triu(np.full((t_len, t_len), -1e9, dtype=np.float32), k=1)

        block_caches: List[Dict] = []
        for l in range(self.config.n_layers):
            # 1. Attention sublayer
            h1, norm1_cache = _rms_norm_forward(x, self.params[f"b{l}.gamma1"], self.config.rms_norm_eps)
            q = h1 @ self.params[f"b{l}.wq"]
            k = h1 @ self.params[f"b{l}.wk"]
            v = h1 @ self.params[f"b{l}.wv"]

            qh = q.reshape(t_len, h_num, h_dim).transpose(1, 0, 2)  # [H, T, hd]
            kh = k.reshape(t_len, h_num, h_dim).transpose(1, 0, 2)
            vh = v.reshape(t_len, h_num, h_dim).transpose(1, 0, 2)

            scores = (qh @ kh.transpose(0, 2, 1)) / math.sqrt(h_dim) + causal_mask[None, :, :]
            attn = _softmax(scores, axis=-1)  # [H, T, T]
            ctx = (attn @ vh).transpose(1, 0, 2).reshape(t_len, d)  # [T, D]
            attn_out = ctx @ self.params[f"b{l}.wo"]
            x_mid = x + attn_out

            # 2. MLP sublayer
            h2, norm2_cache = _rms_norm_forward(x_mid, self.params[f"b{l}.gamma2"], self.config.rms_norm_eps)
            up = h2 @ self.params[f"b{l}.w_up"]
            act, gelu_cache = _gelu_forward(up)
            mlp_out = act @ self.params[f"b{l}.w_down"]
            x = x_mid + mlp_out

            block_caches.append({
                "norm1_cache": norm1_cache,
                "h1": h1,
                "qh": qh,
                "kh": kh,
                "vh": vh,
                "attn": attn,
                "ctx": ctx,
                "norm2_cache": norm2_cache,
                "h2": h2,
                "act": act,
                "gelu_cache": gelu_cache,
            })

        x_final, normf_cache = _rms_norm_forward(x, self.params["gamma_f"], self.config.rms_norm_eps)
        logits = x_final @ self.params["w_lm"]  # [T, V]

        cache = {
            "ids": ids,
            "t_len": t_len,
            "block_caches": block_caches,
            "x_final": x_final,
            "normf_cache": normf_cache,
        }
        return logits, cache

    def forward_and_loss(
        self,
        input_ids: Sequence[int],
        target_ids: Sequence[int],
        pad_id: Optional[int] = None,
    ) -> Tuple[float, Dict[str, np.ndarray]]:
        """Computes mean cross-entropy loss and exact analytical gradients."""
        logits, cache = self.forward(input_ids)
        targets = np.asarray(target_ids, dtype=np.int64)
        t_len = cache["t_len"]
        if len(targets) != t_len:
            targets = targets[-t_len:]

        probs = _softmax(logits.astype(np.float64), axis=-1)  # [T, V]
        if pad_id is not None:
            valid_mask = (targets != pad_id).astype(np.float64)
        else:
            valid_mask = np.ones(t_len, dtype=np.float64)
        valid_count = max(1.0, float(np.sum(valid_mask)))

        row_idx = np.arange(t_len)
        target_probs = np.clip(probs[row_idx, targets], 1e-12, 1.0)
        loss = float(-np.sum(np.log(target_probs) * valid_mask) / valid_count)

        # Gradient of cross-entropy w.r.t. logits
        dlogits = probs.copy()
        dlogits[row_idx, targets] -= 1.0
        dlogits *= (valid_mask[:, None] / valid_count)
        dlogits = dlogits.astype(np.float32)

        grads: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}

        # LM head backward
        grads["w_lm"] = cache["x_final"].T @ dlogits
        dx_final = dlogits @ self.params["w_lm"].T
        dx, dgamma_f = _rms_norm_backward(dx_final, cache["normf_cache"])
        grads["gamma_f"] = dgamma_f

        d = self.config.d_model
        h_num = self.config.n_heads
        h_dim = self.config.head_dim

        for l in reversed(range(self.config.n_layers)):
            bc = cache["block_caches"][l]
            # Residual around MLP: x = x_mid + mlp_out
            dmlp_out = dx
            dx_mid = dx.copy()

            grads[f"b{l}.w_down"] = bc["act"].T @ dmlp_out
            dact = dmlp_out @ self.params[f"b{l}.w_down"].T
            dup = _gelu_backward(dact, bc["gelu_cache"])
            grads[f"b{l}.w_up"] = bc["h2"].T @ dup
            dh2 = dup @ self.params[f"b{l}.w_up"].T
            dx_mid_norm, dgamma2 = _rms_norm_backward(dh2, bc["norm2_cache"])
            grads[f"b{l}.gamma2"] = dgamma2
            dx_mid = dx_mid + dx_mid_norm

            # Residual around Attention: x_mid = x_prev + attn_out
            dattn_out = dx_mid
            dx_prev = dx_mid.copy()

            grads[f"b{l}.wo"] = bc["ctx"].T @ dattn_out
            dctx = dattn_out @ self.params[f"b{l}.wo"].T
            dctx_h = dctx.reshape(t_len, h_num, h_dim).transpose(1, 0, 2)  # [H, T, hd]

            attn = bc["attn"]  # [H, T, T]
            dattn = dctx_h @ bc["vh"].transpose(0, 2, 1)
            dvh = attn.transpose(0, 2, 1) @ dctx_h

            # Softmax backward: dscores = attn * (dattn - sum(dattn * attn))
            dot = np.sum(dattn * attn, axis=-1, keepdims=True)
            dscores = (attn * (dattn - dot)) / math.sqrt(h_dim)

            dqh = dscores @ bc["kh"]
            dkh = dscores.transpose(0, 2, 1) @ bc["qh"]

            dq = dqh.transpose(1, 0, 2).reshape(t_len, d)
            dk = dkh.transpose(1, 0, 2).reshape(t_len, d)
            dv = dvh.transpose(1, 0, 2).reshape(t_len, d)

            h1 = bc["h1"]
            grads[f"b{l}.wq"] = h1.T @ dq
            grads[f"b{l}.wk"] = h1.T @ dk
            grads[f"b{l}.wv"] = h1.T @ dv

            dh1 = (
                dq @ self.params[f"b{l}.wq"].T
                + dk @ self.params[f"b{l}.wk"].T
                + dv @ self.params[f"b{l}.wv"].T
            )
            dx_norm1, dgamma1 = _rms_norm_backward(dh1, bc["norm1_cache"])
            grads[f"b{l}.gamma1"] = dgamma1
            dx = dx_prev + dx_norm1

        # Embeddings backward
        np.add.at(grads["w_tok"], cache["ids"], dx)
        grads["w_pos"][:t_len] += dx
        return loss, grads

    def _sample_next_token(
        self,
        logits: np.ndarray,
        generated_ids: Sequence[int],
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
    ) -> int:
        adj = logits.astype(np.float64).copy()
        if repetition_penalty != 1.0 and generated_ids:
            for tid in set(generated_ids):
                if adj[tid] > 0:
                    adj[tid] /= repetition_penalty
                else:
                    adj[tid] *= repetition_penalty

        if temperature <= 0.0:
            return int(np.argmax(adj))

        adj = adj / temperature
        if top_k > 0 and top_k < len(adj):
            kth = np.partition(adj, -top_k)[-top_k]
            adj[adj < kth] = -1e9

        probs = _softmax(adj, axis=-1)
        if 0.0 < top_p < 1.0:
            sorted_idx = np.argsort(probs)[::-1]
            sorted_probs = probs[sorted_idx]
            cum = np.cumsum(sorted_probs)
            cutoff = np.searchsorted(cum, top_p) + 1
            keep = sorted_idx[:cutoff]
            mask = np.zeros_like(probs)
            mask[keep] = probs[keep]
            s = np.sum(mask)
            if s > 0:
                probs = mask / s

        return int(np.random.choice(len(probs), p=probs))

    def stream_generate(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int = 64,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
        eos_id: Optional[int] = None,
    ) -> Iterator[int]:
        """Autoregressively yields generated token IDs one by one."""
        seq = list(prompt_ids)
        if not seq:
            raise ValueError("prompt_ids cannot be empty.")

        generated: List[int] = []
        for _ in range(max_new_tokens):
            window = seq[-self.config.max_seq_len :]
            logits, _ = self.forward(window)
            next_id = self._sample_next_token(
                logits[-1],
                generated_ids=generated,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
            )
            if eos_id is not None and next_id == eos_id:
                break
            seq.append(next_id)
            generated.append(next_id)
            yield next_id

    def generate(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int = 64,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
        eos_id: Optional[int] = None,
    ) -> List[int]:
        return list(
            self.stream_generate(
                prompt_ids=prompt_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                eos_id=eos_id,
            )
        )
