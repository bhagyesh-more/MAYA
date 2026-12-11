"""Reproducible CLI Command for MAYA Dataset Manifest Export & Bundle Preparation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

from intelligence.data.adapters import ingest_jsonl_with_adapter
from intelligence.data.corpus_builder import build_maya_heldout_benchmark, build_maya_phase3_corpus
from intelligence.data.dataset_manifest import export_machine_readable_manifest
from intelligence.data.pipeline import DatasetPipeline, MayaExample, MixtureBalancer


def prepare_bundle(
    output_dir: Path,
    dataset_version: str = "phase4-v1",
    extra_jsonl: Optional[Path] = None,
    adapter_type: str = "instruction",
    source: str = "local_jsonl",
    license_id: str = "ODC-By-1.0",
    attribution: str = "External Source",
    balance_mixture: bool = False,
    dry_run: bool = False,
) -> dict:
    raw: List[MayaExample] = list(build_maya_phase3_corpus())
    if extra_jsonl is not None and extra_jsonl.is_file():
        raw.extend(
            ingest_jsonl_with_adapter(
                extra_jsonl,
                adapter_type=adapter_type,
                source=source,
                license_id=license_id,
                attribution=attribution,
            )
        )

    pipeline = DatasetPipeline(dataset_version=dataset_version)
    cleaned, report = pipeline.clean_and_validate(raw)
    if balance_mixture:
        cleaned = MixtureBalancer().balance(cleaned)

    heldout = build_maya_heldout_benchmark()
    leakage = pipeline.check_benchmark_leakage(cleaned, heldout)
    if not leakage["clean"]:
        raise ValueError(f"Benchmark leakage detected prior to export: {leakage}")

    if dry_run:
        return {
            "dry_run": True,
            "dataset_version": dataset_version,
            "accepted": report.accepted,
            "rejected_empty": report.rejected_empty,
            "rejected_low_quality": report.rejected_low_quality,
            "duplicates_removed": report.duplicates_removed,
            "near_duplicates_removed": report.near_duplicates_removed,
            "language_counts": report.language_counts,
            "license_counts": report.license_counts,
            "leakage_check": leakage,
        }

    return pipeline.export_versioned_bundle(
        output_dir=output_dir,
        raw_examples=cleaned,
        val_ratio=0.15,
        test_ratio=0.15,
        benchmark_examples=heldout,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="MAYA Phase 4 Dataset Preparation & Manifest CLI")
    parser.add_argument("--mode", choices=["export-manifest", "local-bundle"], default="local-bundle")
    parser.add_argument("--manifest-path", default="intelligence/data/manifest.json")
    parser.add_argument("--output-dir", default="data/prepared_bundle")
    parser.add_argument("--dataset-version", default="phase4-v1")
    parser.add_argument("--extra-jsonl", default="")
    parser.add_argument("--adapter-type", choices=["pretrain", "instruction", "sharegpt", "gsm8k", "mbpp"], default="instruction")
    parser.add_argument("--source", default="local_jsonl")
    parser.add_argument("--license-id", default="ODC-By-1.0")
    parser.add_argument("--attribution", default="External Source")
    parser.add_argument("--balance-mixture", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.mode == "export-manifest":
        out = export_machine_readable_manifest(Path(args.manifest_path), dataset_version=args.dataset_version)
        print(json.dumps({"manifest_written": str(out), "dataset_version": args.dataset_version}, indent=2))
        return

    res = prepare_bundle(
        output_dir=Path(args.output_dir),
        dataset_version=args.dataset_version,
        extra_jsonl=Path(args.extra_jsonl) if args.extra_jsonl else None,
        adapter_type=args.adapter_type,
        source=args.source,
        license_id=args.license_id,
        attribution=args.attribution,
        balance_mixture=args.balance_mixture,
        dry_run=args.dry_run,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
