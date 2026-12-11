"""MAYA Native Transformer Model Configurations & Scaling Presets."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict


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

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MayaModelConfig":
        return cls(**data)

    @classmethod
    def nano_cpu(cls, vocab_size: int = 512) -> "MayaModelConfig":
        """Lightweight CPU verification & baseline model (~160K params)."""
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
        """Free-GPU target (~48M params) trainable on Kaggle GPU T4 x2 (32 GB total VRAM)."""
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
        """Free-GPU target (~160M params) trainable on Kaggle GPU T4 x2 with gradient checkpointing."""
        return cls(
            vocab_size=vocab_size,
            d_model=768,
            n_layers=12,
            n_heads=12,
            d_ff=2560,
            max_seq_len=2048,
            preset_name="base-160m-kaggle-t4",
        )
