"""MAYA Native Causal LM & SFT Trainer (Pure NumPy AdamW with Accumulation, Early Stopping & Resume)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence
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
    gradient_accumulation_steps: int = 1
    early_stopping_patience: int = 0
    val_check_every_epochs: int = 1
    shuffle: bool = False
    seed: int = 42
    save_dir: Optional[str] = None
    save_every_steps: int = 0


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
    val_loss_history: List[float] = field(default_factory=list)
    best_epoch: Optional[int] = None
    early_stopped: bool = False
    tokens_processed: int = 0
    tokens_per_second: float = 0.0
    grad_norm_history: List[float] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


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
        self._epochs_completed: int = 0
        self._best_val_loss: Optional[float] = None
        self._best_params: Optional[Dict[str, np.ndarray]] = None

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

    def _adamw_step(self, grads: Dict[str, np.ndarray], lr: float) -> float:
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

        return round(total_norm, 6)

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

    def save_resume_state(self, resume_dir: Path, epoch: Optional[int] = None) -> Path:
        """Persist model weights, AdamW moments (m, v), step counter, and RNG config for safe resume."""
        rdir = Path(resume_dir)
        rdir.mkdir(parents=True, exist_ok=True)
        np.savez(rdir / "model_weights.npz", **self.model.params)
        np.savez(rdir / "opt_m.npz", **self._m)
        np.savez(rdir / "opt_v.npz", **self._v)
        meta = {
            "step": self._step,
            "epochs_completed": self._epochs_completed if epoch is None else epoch,
            "best_val_loss": self._best_val_loss,
            "config": asdict(self.config),
            "model_config": self.model.config.to_dict(),
        }
        (rdir / "resume_meta.json").write_bytes(json.dumps(meta, indent=2).encode("utf-8"))
        return rdir

    def load_resume_state(self, resume_dir: Path) -> Dict[str, Any]:
        """Restore weights, AdamW moments, and step counters from an interrupted run."""
        rdir = Path(resume_dir)
        meta = json.loads((rdir / "resume_meta.json").read_text(encoding="utf-8"))
        with np.load(rdir / "model_weights.npz") as wnpz:
            for k in self.model.params:
                self.model.params[k] = wnpz[k].astype(np.float32)
        with np.load(rdir / "opt_m.npz") as mnpz:
            for k in self._m:
                self._m[k] = mnpz[k].astype(np.float32)
        with np.load(rdir / "opt_v.npz") as vnpz:
            for k in self._v:
                self._v[k] = vnpz[k].astype(np.float32)
        self._step = int(meta["step"])
        self._epochs_completed = int(meta["epochs_completed"])
        self._best_val_loss = meta.get("best_val_loss")
        return meta

    def train(
        self,
        train_examples: Sequence[MayaExample],
        val_examples: Optional[Sequence[MayaExample]] = None,
        restore_best_val: bool = True,
    ) -> TrainingReport:
        pairs = [p for ex in train_examples if (p := self._prepare_pair(ex)) is not None]
        if not pairs:
            raise ValueError("No valid training sequences available.")

        cfg = self.config
        acc_steps = max(1, int(cfg.gradient_accumulation_steps))
        updates_per_epoch = max(1, math.ceil(len(pairs) / acc_steps))
        start_epoch = self._epochs_completed
        remaining_epochs = max(1, cfg.epochs - start_epoch) if start_epoch < cfg.epochs else cfg.epochs
        total_steps = max(self._step + 1, cfg.epochs * updates_per_epoch)

        rng = np.random.default_rng(cfg.seed + start_epoch)
        start = time.perf_counter()
        loss_history: List[float] = []
        val_loss_history: List[float] = []
        grad_norm_history: List[float] = []
        best_epoch: Optional[int] = None
        no_improve_checks = 0
        early_stopped = False
        tokens_processed = 0
        save_path = Path(cfg.save_dir) if cfg.save_dir else None
        log_rows: List[str] = []

        for epoch_idx in range(start_epoch + 1, start_epoch + remaining_epochs + 1):
            epoch_pairs = list(pairs)
            if cfg.shuffle and len(epoch_pairs) > 1:
                order = rng.permutation(len(epoch_pairs))
                epoch_pairs = [epoch_pairs[int(i)] for i in order]

            epoch_losses: List[float] = []
            grad_accum: Optional[Dict[str, np.ndarray]] = None
            micro_count = 0
            # Track how many micro-batches remain so tail accumulation scales accurately
            total_in_epoch = len(epoch_pairs)

            for idx, (inp, tgt) in enumerate(epoch_pairs):
                loss, grads = self.model.forward_and_loss(inp, tgt, pad_id=self.tokenizer.pad_id)
                tokens_processed += len(inp)
                epoch_losses.append(loss)

                if grad_accum is None:
                    grad_accum = {k: np.zeros_like(v) for k, v in self.model.params.items()}
                for k, g in grads.items():
                    grad_accum[k] += g
                micro_count += 1

                is_boundary = (micro_count == acc_steps) or (idx == total_in_epoch - 1)
                if is_boundary and grad_accum is not None:
                    scaled = {k: v / float(micro_count) for k, v in grad_accum.items()}
                    lr = self._lr_for_step(self._step + 1, total_steps)
                    gnorm = self._adamw_step(scaled, lr)
                    grad_norm_history.append(gnorm)
                    grad_accum = None
                    micro_count = 0

                    if save_path and cfg.save_every_steps > 0 and (self._step % cfg.save_every_steps == 0):
                        self.save_resume_state(save_path / "latest_resume", epoch=epoch_idx - 1)

            self._epochs_completed = epoch_idx
            mean_train = float(sum(epoch_losses) / len(epoch_losses))
            loss_history.append(mean_train)

            val_loss: Optional[float] = None
            if val_examples and (epoch_idx % max(1, cfg.val_check_every_epochs) == 0):
                val_loss = self.evaluate_loss(val_examples)
                if val_loss is not None:
                    val_loss_history.append(val_loss)
                    if self._best_val_loss is None or val_loss < self._best_val_loss:
                        self._best_val_loss = val_loss
                        best_epoch = epoch_idx
                        no_improve_checks = 0
                        self._best_params = {k: v.copy() for k, v in self.model.params.items()}
                        if save_path:
                            self.save_resume_state(save_path / "best_resume", epoch=epoch_idx)
                    else:
                        no_improve_checks += 1

            log_rows.append(
                json.dumps(
                    {
                        "epoch": epoch_idx,
                        "step": self._step,
                        "train_loss": round(mean_train, 6),
                        "val_loss": round(val_loss, 6) if val_loss is not None else None,
                    }
                )
            )

            if cfg.early_stopping_patience > 0 and no_improve_checks >= cfg.early_stopping_patience:
                early_stopped = True
                break

        if restore_best_val and self._best_params is not None:
            self.model.params = {k: v.copy() for k, v in self._best_params.items()}

        dt = max(1e-5, time.perf_counter() - start)
        val_ppl = float(math.exp(min(20.0, self._best_val_loss))) if self._best_val_loss is not None else None
        report = TrainingReport(
            mode=cfg.mode,
            steps_completed=self._step,
            epochs_completed=self._epochs_completed,
            initial_train_loss=loss_history[0],
            final_train_loss=loss_history[-1],
            best_val_loss=self._best_val_loss,
            val_perplexity=val_ppl,
            duration_seconds=round(dt, 4),
            loss_history=loss_history,
            val_loss_history=val_loss_history,
            best_epoch=best_epoch,
            early_stopped=early_stopped,
            tokens_processed=tokens_processed,
            tokens_per_second=round(tokens_processed / dt, 2),
            grad_norm_history=grad_norm_history,
        )

        if save_path:
            save_path.mkdir(parents=True, exist_ok=True)
            manifest = {
                "training_config": asdict(cfg),
                "model_config": self.model.config.to_dict(),
                "report": report.to_dict(),
            }
            (save_path / "training_manifest.json").write_bytes(json.dumps(manifest, indent=2).encode("utf-8"))
            (save_path / "training_metrics.jsonl").write_bytes(("\n".join(log_rows) + "\n").encode("utf-8"))

        return report
