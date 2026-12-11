"""Reproducible Free-GPU Training Script (Kaggle T4 x2 / Google Colab / Local GPU).

Features:
- Mixed precision FP16 (torch.amp) + GradScaler
- Gradient accumulation steps
- Gradient checkpointing (--grad-checkpoint)
- Train/val split evaluation, best-val selection, and early stopping
- Periodic resume checkpoints (model + optimizer + scaler + epoch/step)
- Hardware VRAM profiling and verified export to MAYA CheckpointManager (.npz + manifest)
- `--dry-run-plan` prints realistic parameter/VRAM/time budgets without needing PyTorch
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from intelligence.checkpoints.manager import CheckpointManager
from intelligence.data.corpus_builder import build_maya_phase3_corpus
from intelligence.data.pipeline import DatasetPipeline, MayaExample
from intelligence.model.config import MayaModelConfig
from intelligence.model.torch_backend import build_torch_model, is_torch_available
from intelligence.tokenizer.bpe import MayaBPETokenizer


def resolve_preset(preset: str, vocab_size: Optional[int] = None) -> MayaModelConfig:
    if preset == "nano":
        return MayaModelConfig.nano_cpu(vocab_size=vocab_size or 512)
    if preset == "small":
        return MayaModelConfig.small_kaggle_t4(vocab_size=vocab_size or 16384)
    if preset == "base":
        return MayaModelConfig.base_kaggle_t4(vocab_size=vocab_size or 32768)
    raise ValueError(f"Unknown preset '{preset}'. Choose from nano, small, base.")


def build_experiment_plan(
    preset: str = "small",
    vocab_size: Optional[int] = None,
    batch_size: int = 4,
    seq_len: Optional[int] = None,
    grad_accum: int = 4,
    fp16: bool = True,
    grad_checkpoint: bool = False,
    planned_tokens: int = 50_000_000,
) -> Dict[str, Any]:
    """Compute realistic VRAM, checkpoint size, and Kaggle T4 x2 wall-time estimates."""
    cfg = resolve_preset(preset, vocab_size=vocab_size)
    mem = cfg.estimate_training_memory_mb(
        batch_size=batch_size,
        seq_len=seq_len,
        mixed_precision_fp16=fp16,
        grad_checkpoint=grad_checkpoint,
    )
    est_tps = 18000.0 if preset == "small" else (7500.0 if preset == "base" else 40000.0)
    est_hours = cfg.estimate_gpu_hours(planned_tokens, throughput_tokens_per_sec=est_tps)
    return {
        "preset": cfg.preset_name,
        "config": cfg.to_dict(),
        "effective_batch_sequences": batch_size * max(1, grad_accum),
        "memory_profile_mb": mem,
        "planned_tokens": planned_tokens,
        "estimated_throughput_tps_t4": est_tps,
        "estimated_kaggle_hours": est_hours,
        "kaggle_weekly_quota_hours": 30.0,
        "fits_single_12h_session": est_hours <= 11.0,
        "expected_npz_fp32_size_mb": round((cfg.estimate_parameter_count() * 4) / (1024 ** 2), 2),
    }


def _load_examples(dataset_dir: Optional[Path]) -> Tuple[List[MayaExample], List[MayaExample]]:
    pipeline = DatasetPipeline()
    if dataset_dir is not None and (dataset_dir / "train.jsonl").is_file():
        train_ex = pipeline.load_jsonl(dataset_dir / "train.jsonl")
        val_ex = (
            pipeline.load_jsonl(dataset_dir / "val.jsonl")
            if (dataset_dir / "val.jsonl").is_file()
            else []
        )
        return train_ex, val_ex

    cleaned, _ = pipeline.clean_and_validate(build_maya_phase3_corpus())
    train_ex, val_ex, _test_ex = pipeline.split_three_way(cleaned, val_ratio=0.15, test_ratio=0.15)
    return train_ex, val_ex


def _encode_batch_pairs(
    examples: Sequence[MayaExample],
    tok: MayaBPETokenizer,
    max_seq_len: int,
    batch_size: int,
) -> List[Tuple[List[List[int]], List[List[int]]]]:
    pairs: List[Tuple[List[int], List[int]]] = []
    for ex in examples:
        ids = tok.encode(ex.format_full())[: max_seq_len + 1]
        if len(ids) >= 2:
            pairs.append((ids[:-1], ids[1:]))

    batches: List[Tuple[List[List[int]], List[List[int]]]] = []
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i : i + batch_size]
        max_t = max(len(x[0]) for x in chunk)
        inps = [x[0] + [tok.pad_id] * (max_t - len(x[0])) for x in chunk]
        tgts = [x[1] + [tok.pad_id] * (max_t - len(x[1])) for x in chunk]
        batches.append((inps, tgts))
    return batches


def run_kaggle_training(
    checkpoint_dir: Path,
    version: str = "v0.3.0-gpu",
    preset: str = "small",
    epochs: int = 3,
    batch_size: int = 4,
    grad_accum: int = 4,
    learning_rate: float = 3e-4,
    fp16: bool = True,
    grad_checkpoint: bool = False,
    save_every_steps: int = 50,
    early_stopping_patience: int = 3,
    dataset_dir: Optional[Path] = None,
    resume_from: Optional[Path] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    if not is_torch_available():
        raise RuntimeError(
            "PyTorch is not installed in this environment. Install torch on Kaggle/Colab GPU to run GPU training."
        )

    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = bool(fp16 and device == "cuda")

    train_examples, val_examples = _load_examples(dataset_dir)
    target_vocab = 512 if preset == "nano" else (16384 if preset == "small" else 32768)

    tok = MayaBPETokenizer()
    tok.train([ex.format_full() for ex in train_examples], target_vocab_size=target_vocab, min_frequency=2)
    cfg = resolve_preset(preset, vocab_size=tok.vocab_size)
    cfg.seed = seed

    model = build_torch_model(cfg, use_grad_checkpoint=grad_checkpoint).to(device)
    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 1
    global_step = 0
    best_val_loss: Optional[float] = None
    best_state_dict: Optional[Dict[str, Any]] = None

    ckpt_root = Path(checkpoint_dir)
    resume_dir = ckpt_root / f"{version}_resume"
    resume_dir.mkdir(parents=True, exist_ok=True)

    if resume_from is not None and resume_from.is_file():
        ckpt = torch.load(resume_from, map_location=device, weights_only=False)
        raw_model = model.module if hasattr(model, "module") else model
        raw_model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        if "scaler_state" in ckpt and use_amp:
            scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        global_step = int(ckpt["global_step"])
        best_val_loss = ckpt.get("best_val_loss")

    train_batches = _encode_batch_pairs(train_examples, tok, cfg.max_seq_len, batch_size)
    val_batches = _encode_batch_pairs(val_examples, tok, cfg.max_seq_len, batch_size) if val_examples else []

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    loss_history: List[float] = []
    val_history: List[float] = []
    no_improve = 0
    grad_accum = max(1, grad_accum)

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        total_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        for b_idx, (inps, tgts) in enumerate(train_batches):
            x = torch.tensor(inps, dtype=torch.long, device=device)
            y = torch.tensor(tgts, dtype=torch.long, device=device)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(x)
                loss = F.cross_entropy(
                    logits.view(-1, cfg.vocab_size),
                    y.view(-1),
                    ignore_index=tok.pad_id,
                )
                scaled_loss = loss / float(grad_accum)

            scaler.scale(scaled_loss).backward()
            total_loss += float(loss.item())

            is_boundary = ((b_idx + 1) % grad_accum == 0) or (b_idx == len(train_batches) - 1)
            if is_boundary:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if save_every_steps > 0 and (global_step % save_every_steps == 0):
                    raw_model = model.module if hasattr(model, "module") else model
                    torch.save(
                        {
                            "epoch": epoch - 1,
                            "global_step": global_step,
                            "best_val_loss": best_val_loss,
                            "model_state": raw_model.state_dict(),
                            "optimizer_state": optimizer.state_dict(),
                            "scaler_state": scaler.state_dict(),
                        },
                        resume_dir / "latest.pt",
                    )

        mean_train = total_loss / max(1, len(train_batches))
        loss_history.append(round(mean_train, 6))

        if val_batches:
            model.eval()
            val_losses: List[float] = []
            with torch.no_grad():
                for inps, tgts in val_batches:
                    x = torch.tensor(inps, dtype=torch.long, device=device)
                    y = torch.tensor(tgts, dtype=torch.long, device=device)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        logits = model(x)
                        vloss = F.cross_entropy(
                            logits.view(-1, cfg.vocab_size),
                            y.view(-1),
                            ignore_index=tok.pad_id,
                        )
                    val_losses.append(float(vloss.item()))
            mean_val = sum(val_losses) / max(1, len(val_losses))
            val_history.append(round(mean_val, 6))
            if best_val_loss is None or mean_val < best_val_loss:
                best_val_loss = mean_val
                no_improve = 0
                raw_model = model.module if hasattr(model, "module") else model
                best_state_dict = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
            else:
                no_improve += 1

            if early_stopping_patience > 0 and no_improve >= early_stopping_patience:
                break

    raw_model = model.module if hasattr(model, "module") else model
    if best_state_dict is not None:
        raw_model.load_state_dict(best_state_dict)

    np_params = raw_model.export_numpy_params()
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
        if torch.cuda.is_available()
        else 0.0
    )

    mgr = CheckpointManager(ckpt_root)
    capability = "gpu_trained" if device == "cuda" else "micro_baseline_cpu"
    manifest = mgr.save_from_numpy_dict(
        version=version,
        config=cfg,
        params=np_params,
        tokenizer=tok,
        capability_status=capability,
        training_metrics={
            "loss_history": loss_history,
            "val_loss_history": val_history,
            "best_val_loss": best_val_loss,
            "val_perplexity": round(math.exp(min(20.0, best_val_loss)), 4) if best_val_loss is not None else None,
            "global_steps": global_step,
            "peak_vram_mb": peak_vram_mb,
            "device": device,
            "fp16_amp": use_amp,
            "grad_checkpoint": grad_checkpoint,
        },
        notes=f"Trained on {device} (gpus={torch.cuda.device_count()})",
    )
    return {
        "version": manifest.version,
        "parameter_count": manifest.parameter_count,
        "loss_history": loss_history,
        "val_loss_history": val_history,
        "best_val_loss": best_val_loss,
        "peak_vram_mb": peak_vram_mb,
        "device": device,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MAYA native transformer on free GPU (Kaggle T4 x2 / Colab)")
    parser.add_argument("--preset", choices=["nano", "small", "base"], default="small")
    parser.add_argument("--checkpoint-dir", default="/kaggle/working/maya_checkpoints")
    parser.add_argument("--dataset-dir", default="")
    parser.add_argument("--version", default="v0.3.0-kaggle-t4")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--no-fp16", action="store_true")
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--save-every-steps", type=int, default=50)
    parser.add_argument("--early-stopping-patience", type=int, default=3)
    parser.add_argument("--resume-from", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run-plan", action="store_true")
    args = parser.parse_args()

    if args.dry_run_plan:
        plan = build_experiment_plan(
            preset=args.preset,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            fp16=not args.no_fp16,
            grad_checkpoint=args.grad_checkpoint,
        )
        print(json.dumps(plan, indent=2))
        return

    res = run_kaggle_training(
        checkpoint_dir=Path(args.checkpoint_dir),
        version=args.version,
        preset=args.preset,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        learning_rate=args.lr,
        fp16=not args.no_fp16,
        grad_checkpoint=args.grad_checkpoint,
        save_every_steps=args.save_every_steps,
        early_stopping_patience=args.early_stopping_patience,
        dataset_dir=Path(args.dataset_dir) if args.dataset_dir else None,
        resume_from=Path(args.resume_from) if args.resume_from else None,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
