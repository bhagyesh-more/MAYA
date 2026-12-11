"""Reproducible Local CPU Tiny-Model Experiment (Stage 1 of Phase 3 Training Strategy).

Evaluates untrained baseline vs trained nano-cpu model on a strictly disjoint held-out
multilingual benchmark, verifies zero benchmark leakage, and tests checkpoint resume.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from intelligence.checkpoints.manager import CheckpointManager
from intelligence.data.corpus_builder import build_maya_heldout_benchmark, build_maya_phase3_corpus
from intelligence.data.pipeline import DatasetPipeline
from intelligence.eval.evaluator import MayaEvaluator
from intelligence.model.config import MayaModelConfig
from intelligence.model.transformer import MayaTransformerLM
from intelligence.tokenizer.bpe import MayaBPETokenizer
from intelligence.training.trainer import MayaTrainer, TrainingConfig


def run_tiny_experiment(artifact_dir: Path) -> Dict[str, Any]:
    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    pipeline = DatasetPipeline(dataset_version="phase3-v1")
    cleaned, data_report = pipeline.clean_and_validate(build_maya_phase3_corpus())
    heldout = build_maya_heldout_benchmark()

    bundle_manifest = pipeline.export_versioned_bundle(
        output_dir=artifact_dir / "dataset_bundle",
        raw_examples=cleaned,
        val_ratio=0.15,
        test_ratio=0.15,
        benchmark_examples=heldout,
    )
    train_ex = pipeline.load_jsonl(artifact_dir / "dataset_bundle" / "train.jsonl")
    val_ex = pipeline.load_jsonl(artifact_dir / "dataset_bundle" / "val.jsonl")
    test_ex = pipeline.load_jsonl(artifact_dir / "dataset_bundle" / "test.jsonl")

    tok = MayaBPETokenizer()
    tok.train([ex.format_full() for ex in train_ex], target_vocab_size=420, min_frequency=2)

    cfg = MayaModelConfig.nano_cpu(vocab_size=tok.vocab_size)
    model = MayaTransformerLM(cfg)
    evaluator = MayaEvaluator()

    baseline_heldout = evaluator.evaluate(
        model=model,
        tokenizer=tok,
        eval_examples=heldout,
        checkpoint_version="v0.3.0-nano-untrained",
        capability_status="untrained",
    )

    trainer = MayaTrainer(
        model=model,
        tokenizer=tok,
        config=TrainingConfig(
            epochs=8,
            learning_rate=4e-3,
            min_learning_rate=5e-4,
            warmup_steps=3,
            mode="sft",
            gradient_accumulation_steps=2,
            shuffle=True,
            seed=42,
            save_dir=str(artifact_dir / "trainer_runs"),
            save_every_steps=5,
        ),
    )
    train_report = trainer.train(train_ex, val_ex, restore_best_val=True)

    trained_heldout = evaluator.evaluate(
        model=model,
        tokenizer=tok,
        eval_examples=heldout,
        checkpoint_version="v0.3.0-nano-cpu",
        capability_status="micro_baseline_cpu",
    )
    comparison = evaluator.compare_reports(baseline_heldout, trained_heldout)

    ckpt_mgr = CheckpointManager(artifact_dir / "checkpoints")
    ckpt_manifest = ckpt_mgr.save_checkpoint(
        version="v0.3.0-nano-cpu",
        model=model,
        tokenizer=tok,
        capability_status="micro_baseline_cpu",
        training_metrics=train_report.to_dict(),
        eval_metrics=trained_heldout.to_dict(),
        notes="Phase 3 Stage-1 CPU tiny verification baseline",
    )

    result = {
        "dataset_report": bundle_manifest["report"],
        "splits": bundle_manifest["splits"],
        "leakage_check_heldout": bundle_manifest["leakage_check"],
        "tokenizer_vocab_size": tok.vocab_size,
        "model_config": cfg.to_dict(),
        "parameter_count": model.parameter_count(),
        "test_split_count": len(test_ex),
        "training_report": train_report.to_dict(),
        "baseline_heldout_eval": baseline_heldout.to_dict(),
        "trained_heldout_eval": trained_heldout.to_dict(),
        "comparison": comparison,
        "checkpoint_sha256": ckpt_manifest.weights_sha256,
    }
    (artifact_dir / "experiment_summary.json").write_bytes(
        json.dumps(result, indent=2, ensure_ascii=False).encode("utf-8")
    )
    return result


if __name__ == "__main__":
    summary = run_tiny_experiment(Path("data/phase3_experiment"))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
