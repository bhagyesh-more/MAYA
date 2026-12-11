"""MAYA Free-GPU Distributed Training Runner (Kaggle GPU T4 x2 / Colab Compatible).

Targets Kaggle's free tier:
- Hardware: Dual NVIDIA T4 (2 x 16 GB VRAM), no credit card required (phone verified)
- Quota: ~30 GPU hours/week, max 12-hour single session
- Exports checkpoints directly into MAYA's CheckpointManager (.npz + tokenizer.json + manifest.json)
  for zero-external-API runtime inference.

Usage on Kaggle (after cloning MAYA & installing PyTorch already present in Kaggle image):
  python infrastructure/training/kaggle_train.py --dataset data/maya_train.jsonl --preset small --epochs 3 --version v0.2.0-t4
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time


def run_kaggle_training(
    dataset_path: Path,
    checkpoint_root: Path,
    version: str,
    preset: str = "small",
    epochs: int = 3,
    batch_size: int = 8,
    lr: float = 3e-4,
    vocab_size: int = 16384,
) -> None:
    import torch
    import torch.nn.functional as F

    from intelligence.checkpoints.manager import CheckpointManager
    from intelligence.data.pipeline import DatasetPipeline, build_maya_bootstrap_corpus
    from intelligence.model.config import MayaModelConfig
    from intelligence.model.torch_backend import build_torch_model
    from intelligence.model.transformer import MayaTransformerLM
    from intelligence.tokenizer.bpe import MayaBPETokenizer

    pipeline = DatasetPipeline()
    if dataset_path.is_file():
        raw = pipeline.load_jsonl(dataset_path)
    else:
        raw = build_maya_bootstrap_corpus()
    examples, report = pipeline.clean_and_validate(raw)
    print(f"Dataset ready: {report}")

    tokenizer = MayaBPETokenizer()
    tokenizer.train([ex.format_full() for ex in examples], target_vocab_size=vocab_size, min_frequency=2)

    if preset == "base":
        cfg = MayaModelConfig.base_kaggle_t4(vocab_size=tokenizer.vocab_size)
    elif preset == "small":
        cfg = MayaModelConfig.small_kaggle_t4(vocab_size=tokenizer.vocab_size)
    else:
        cfg = MayaModelConfig.nano_cpu(vocab_size=tokenizer.vocab_size)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_model = build_torch_model(cfg).to(device)
    if device == "cuda" and torch.cuda.device_count() > 1:
        print(f"Using DataParallel across {torch.cuda.device_count()} GPUs (e.g. Kaggle T4 x2).")
        net = torch.nn.DataParallel(torch_model)
    else:
        net = torch_model

    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    encoded = [tokenizer.encode(ex.format_full())[: cfg.max_seq_len + 1] for ex in examples]
    encoded = [seq for seq in encoded if len(seq) >= 2]

    start = time.perf_counter()
    final_loss = 0.0
    net.train()
    for epoch in range(epochs):
        total_loss = 0.0
        steps = 0
        for i in range(0, len(encoded), batch_size):
            batch = encoded[i : i + batch_size]
            max_t = max(len(s) for s in batch)
            inp = torch.full((len(batch), max_t - 1), tokenizer.pad_id, dtype=torch.long, device=device)
            tgt = torch.full((len(batch), max_t - 1), tokenizer.pad_id, dtype=torch.long, device=device)
            for b_idx, seq in enumerate(batch):
                t_len = len(seq) - 1
                inp[b_idx, :t_len] = torch.tensor(seq[:-1], dtype=torch.long)
                tgt[b_idx, :t_len] = torch.tensor(seq[1:], dtype=torch.long)

            optimizer.zero_grad()
            logits = net(inp)
            loss = F.cross_entropy(logits.view(-1, cfg.vocab_size), tgt.view(-1), ignore_index=tokenizer.pad_id)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())
            steps += 1
        final_loss = total_loss / max(1, steps)
        print(f"Epoch {epoch + 1}/{epochs} | loss={final_loss:.4f}")

    # Export weights to portable MAYA .npz checkpoint
    base_module = net.module if hasattr(net, "module") else net
    np_model = MayaTransformerLM(cfg)
    np_model.params = base_module.export_numpy_params()

    mgr = CheckpointManager(checkpoint_root)
    manifest = mgr.save_checkpoint(
        version=version,
        model=np_model,
        tokenizer=tokenizer,
        capability_status="gpu_trained" if device == "cuda" else "micro_baseline_cpu",
        training_metrics={
            "final_loss": round(final_loss, 4),
            "epochs": epochs,
            "device": device,
            "duration_seconds": round(time.perf_counter() - start, 2),
        },
        notes="Trained with MAYA kaggle_train.py",
    )
    print(f"Saved checkpoint {manifest.version} ({manifest.capability_status}) sha256={manifest.weights_sha256[:12]}...")


def main() -> None:
    parser = argparse.ArgumentParser(description="MAYA Free-GPU Training Script")
    parser.add_argument("--dataset", type=Path, default=Path("data/maya_train.jsonl"))
    parser.add_argument("--checkpoints", type=Path, default=Path("data/checkpoints"))
    parser.add_argument("--version", type=str, default="v0.2.0-kaggle")
    parser.add_argument("--preset", choices=["nano", "small", "base"], default="small")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--vocab-size", type=int, default=16384)
    args = parser.parse_args()
    run_kaggle_training(
        dataset_path=args.dataset,
        checkpoint_root=args.checkpoints,
        version=args.version,
        preset=args.preset,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        vocab_size=args.vocab_size,
    )


if __name__ == "__main__":
    main()
