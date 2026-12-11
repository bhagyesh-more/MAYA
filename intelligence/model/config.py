"""MAYA Native Transformer Model Configurations, Scaling Presets & Memory Estimators."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional


@dataclass
class MayaModelConfig:
    """Configuration for MAYA's decoder-only causal Transformer language model."""
    vocab_size: int = 512
    d_model: int = 64
    n_layers: int = 2
    n_heads: int = 4
    d_ff: int = 128
    max_seq_len: int = 256
    rms_norm_eps: float = 1e-6
    seed: int = 42
    preset_name: str = "nano-cpu"

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads}).")
        if self.vocab_size < 267:
            raise ValueError("vocab_size must cover at least special tokens + 256 byte tokens (>=267).")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def estimate_parameter_count(self) -> int:
        tok_pos = (self.vocab_size + self.max_seq_len) * self.d_model
        per_layer = (4 * self.d_model * self.d_model) + (2 * self.d_model * self.d_ff) + (2 * self.d_model)
        lm_head = self.d_model * self.vocab_size + self.d_model
        return tok_pos + (self.n_layers * per_layer) + lm_head

    def estimate_training_memory_mb(
        self,
        batch_size: int = 4,
        seq_len: Optional[int] = None,
        mixed_precision_fp16: bool = True,
        grad_checkpoint: bool = False,
    ) -> Dict[str, Any]:
        """Estimate GPU/RAM memory requirements (weights + grads + AdamW + activations)."""
        params = self.estimate_parameter_count()
        s = min(seq_len or self.max_seq_len, self.max_seq_len)
        bytes_per_w = 2 if mixed_precision_fp16 else 4
        weights_mb = (params * bytes_per_w) / (1024 ** 2)
        grads_mb = (params * bytes_per_w) / (1024 ** 2)
        # Mixed precision AdamW keeps FP32 master copy (4B) + m (4B) + v (4B) = 12B/param; pure FP32 uses 8B/param for m+v
        adamw_bytes = 12 if mixed_precision_fp16 else 8
        optimizer_mb = (params * adamw_bytes) / (1024 ** 2)

        # Attention score matrix + hidden states per layer (approx 2 bytes/activation element in fp16)
        act_elem_bytes = 2 if mixed_precision_fp16 else 4
        per_layer_acts = batch_size * s * ((10 * self.d_model) + (4 * self.d_ff) + (2 * self.n_heads * s))
        raw_acts_mb = (self.n_layers * per_layer_acts * act_elem_bytes) / (1024 ** 2)
        activations_mb = raw_acts_mb * (0.35 if grad_checkpoint else 1.0)
        logits_mb = (batch_size * s * self.vocab_size * 4) / (1024 ** 2)
        total_mb = weights_mb + grads_mb + optimizer_mb + activations_mb + logits_mb

        return {
            "parameter_count": params,
            "batch_size": batch_size,
            "seq_len": s,
            "mixed_precision_fp16": mixed_precision_fp16,
            "grad_checkpoint": grad_checkpoint,
            "weights_mb": round(weights_mb, 2),
            "gradients_mb": round(grads_mb, 2),
            "optimizer_adamw_mb": round(optimizer_mb, 2),
            "activations_mb": round(activations_mb, 2),
            "logits_mb": round(logits_mb, 2),
            "total_estimated_vram_mb": round(total_mb, 2),
            "fits_single_t4_16gb": total_mb <= 14800.0,
            "fits_kaggle_t4_x2_ddp": total_mb <= 14800.0,  # DDP replicates model on each 16 GB T4
        }

    def estimate_gpu_hours(self, total_tokens: int, throughput_tokens_per_sec: float = 15000.0) -> float:
        """Realistic GPU training wall-time estimate given sustained token throughput."""
        return round(total_tokens / max(1.0, throughput_tokens_per_sec * 3600.0), 2)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MayaModelConfig":
        return cls(**data)

    @classmethod
    def nano_cpu(cls, vocab_size: int = 512) -> "MayaModelConfig":
        """Lightweight CPU verification & baseline model (~160K–300K params)."""
        return cls(
            vocab_size=vocab_size,
            d_model=64,
            n_layers=2,
            n_heads=4,
            d_ff=128,
            max_seq_len=256,
            preset_name="nano-cpu",
        )

    @classmethod
    def small_kaggle_t4(cls, vocab_size: int = 16384) -> "MayaModelConfig":
        """Realistic Stage-2 GPU target (~38.3M untied params) trainable on Kaggle GPU T4 x2."""
        return cls(
            vocab_size=vocab_size,
            d_model=512,
            n_layers=8,
            n_heads=8,
            d_ff=1536,
            max_seq_len=1024,
            preset_name="small-48m-kaggle-t4",
        )

    @classmethod
    def base_kaggle_t4(cls, vocab_size: int = 32768) -> "MayaModelConfig":
        """Stage-3 GPU target (~127.4M untied params); requires gradient checkpointing, AMP FP16, and multi-session resume on Kaggle T4 x2."""
        return cls(
            vocab_size=vocab_size,
            d_model=768,
            n_layers=12,
            n_heads=12,
            d_ff=2560,
            max_seq_len=2048,
            preset_name="base-160m-kaggle-t4",
        )
