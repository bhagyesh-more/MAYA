"""MAYA Native Causal LM & SFT Trainer (Pure NumPy AdamW with Warmup + Cosine Decay)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Dict, List, Optional, Sequence
import numpy as np

from intelligence.data.pipeline import MayaExample
from intelligence.model.transformer import MayaTransformerLM
from intelligence.tokenizer.bpe import MayaBPETokenizer


@dataclass
class TrainingConfig:
    epochs: int = 8
    learning_rate: float = 3e-3
    min_learning_rate: float = 3e-4
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    grad_clip_norm: float = 1.0
    warmup_steps: int = 4
    mode: str = "sft"  # "pretrain" or "sft"


@dataclass
class TrainingReport:
    mode: str
    steps_completed: int
    epochs_completed: int
    initial_train_loss: float
    final_train_loss: float
    best_val_loss: Optional[float]
    val_perplexity: Optional[float]
    duration_seconds: float
    loss_history: List[float] = field(default_factory=list)


class MayaTrainer:
    """Trains or fine-tunes MayaTransformerLM using AdamW without external API calls."""

    def __init__(
        self,
        model: MayaTransformerLM,
        tokenizer: MayaBPETokenizer,
        config: Optional[TrainingConfig] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config or TrainingConfig()
        self._m: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in model.params.items()}
        self._v: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in model.params.items()}
        self._step: int = 0

    def _prepare_pair(self, example: MayaExample) -> Optional[tuple[List[int], List[int]]]:
        full_ids = self.tokenizer.encode(example.format_full())
        if len(full_ids) < 2:
            return None
        max_len = self.model.config.max_seq_len
        if len(full_ids) > max_len + 1:
            full_ids = full_ids[: max_len + 1]

        input_ids = full_ids[:-1]
        target_ids = list(full_ids[1:])

        if self.config.mode == "sft":
            prompt_ids = self.tokenizer.encode("<|bos|>" + example.format_prompt())
            # Mask prompt prediction tokens with pad_id so SFT optimizes assistant + tool output
            mask_upto = max(0, len(prompt_ids) - 1)
            for i in range(min(mask_upto, len(target_ids))):
                target_ids[i] = self.tokenizer.pad_id

        return input_ids, target_ids

    def _lr_for_step(self, step: int, total_steps: int) -> float:
        cfg = self.config
        if step <= cfg.warmup_steps and cfg.warmup_steps > 0:
            return cfg.learning_rate * (step / cfg.warmup_steps)
        progress = min(1.0, max(0.0, (step - cfg.warmup_steps) / max(1, total_steps - cfg.warmup_steps)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return cfg.min_learning_rate + (cfg.learning_rate - cfg.min_learning_rate) * cosine

    def _adamw_step(self, grads: Dict[str, np.ndarray], lr: float) -> None:
        cfg = self.config
        self._step += 1

        # Global L2 gradient clipping
        total_sq = sum(float(np.sum(g * g)) for g in grads.values())
        total_norm = math.sqrt(total_sq)
        clip_coef = 1.0
        if cfg.grad_clip_norm > 0 and total_norm > cfg.grad_clip_norm:
            clip_coef = cfg.grad_clip_norm / (total_norm + 1e-6)

        bc1 = 1.0 - (cfg.beta1 ** self._step)
        bc2 = 1.0 - (cfg.beta2 ** self._step)

        for name, param in self.model.params.items():
            g = grads[name] * clip_coef
            self._m[name] = cfg.beta1 * self._m[name] + (1.0 - cfg.beta1) * g
            self._v[name] = cfg.beta2 * self._v[name] + (1.0 - cfg.beta2) * (g * g)
            m_hat = self._m[name] / bc1
            v_hat = self._v[name] / bc2

            if param.ndim >= 2 and cfg.weight_decay > 0:
                param -= lr * cfg.weight_decay * param
            param -= lr * (m_hat / (np.sqrt(v_hat) + cfg.eps))

    def evaluate_loss(self, examples: Sequence[MayaExample]) -> Optional[float]:
        losses: List[float] = []
        for ex in examples:
            pair = self._prepare_pair(ex)
            if pair is None:
                continue
            loss, _ = self.model.forward_and_loss(pair[0], pair[1], pad_id=self.tokenizer.pad_id)
            losses.append(loss)
        if not losses:
            return None
        return float(sum(losses) / len(losses))

    def train(
        self,
        train_examples: Sequence[MayaExample],
        val_examples: Optional[Sequence[MayaExample]] = None,
    ) -> TrainingReport:
        pairs = [p for ex in train_examples if (p := self._prepare_pair(ex)) is not None]
        if not pairs:
            raise ValueError("No valid training sequences available.")

        start = time.perf_counter()
        total_steps = self.config.epochs * len(pairs)
        loss_history: List[float] = []
        best_val_loss: Optional[float] = None

        for _epoch in range(self.config.epochs):
            epoch_losses: List[float] = []
            for inp, tgt in pairs:
                loss, grads = self.model.forward_and_loss(inp, tgt, pad_id=self.tokenizer.pad_id)
                lr = self._lr_for_step(self._step + 1, total_steps)
                self._adamw_step(grads, lr)
                epoch_losses.append(loss)
            loss_history.append(float(sum(epoch_losses) / len(epoch_losses)))

        if val_examples:
            best_val_loss = self.evaluate_loss(val_examples)

        val_ppl = float(math.exp(min(20.0, best_val_loss))) if best_val_loss is not None else None
        return TrainingReport(
            mode=self.config.mode,
            steps_completed=self._step,
            epochs_completed=self.config.epochs,
            initial_train_loss=loss_history[0],
            final_train_loss=loss_history[-1],
            best_val_loss=best_val_loss,
            val_perplexity=val_ppl,
            duration_seconds=round(time.perf_counter() - start, 4),
            loss_history=loss_history,
        )
