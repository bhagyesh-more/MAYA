# MAYA Dataset Preparation & Reproducibility Guide

## 1. Pipeline Architecture (`intelligence/data/`)
All Phase 4 preparation extends the Phase 3 module cleanly without duplicating pipelines:
- [dataset_manifest.py](file:///D:/Projects/MAYA/intelligence/data/dataset_manifest.py) + [manifest.json](file:///D:/Projects/MAYA/intelligence/data/manifest.json): Canonical audited source registry, SPDX licenses, attribution clauses, and mixture proportions.
- [adapters.py](file:///D:/Projects/MAYA/intelligence/data/adapters.py): Schema adapters (`pretrain`, `instruction`, `sharegpt`, `gsm8k`, `mbpp`) with test-split quarantine (`_check_split_allowed`) and license/attribution preservation.
- [pipeline.py](file:///D:/Projects/MAYA/intelligence/data/pipeline.py): Unicode NFC + HTML normalization (`normalize_text`), `detect_language` (`en`/`hi`/`mr`), secret & PII scrubbing (`scrub_pii_and_secrets`), quality scoring (`score_example_quality`), exact SHA-256 + 64-bit SimHash Jaccard near-deduplication (`NearDuplicateDetector`), language/synthetic-capped balancing (`MixtureBalancer`), 3-way splits (`split_three_way`), leakage checks (`check_benchmark_leakage`), and versioned bundle export.
- [prepare.py](file:///D:/Projects/MAYA/intelligence/data/prepare.py): Reproducible CLI runner.

---

## 2. Reproducible Local Commands (Zero External Downloads)

### 2.1 Regenerate the Machine-Readable Manifest
```powershell
.\venv\Scripts\python.exe -m intelligence.data.prepare --mode export-manifest --manifest-path intelligence/data/manifest.json --dataset-version phase4-v1
```

### 2.2 Validate Local Bundle Preparation (Dry-Run)
```powershell
.\venv\Scripts\python.exe -m intelligence.data.prepare --mode local-bundle --dry-run --balance-mixture
```

### 2.3 Export a Versioned Local Dataset Bundle
Writes UTF-8 LF `train.jsonl`, `val.jsonl`, `test.jsonl`, and `dataset_manifest.json` with SHA-256 digests and attribution metadata into gitignored `data/prepared_bundle/`:
```powershell
.\venv\Scripts\python.exe -m intelligence.data.prepare --mode local-bundle --output-dir data/prepared_bundle --dataset-version phase4-v1
```

### 2.4 Ingest Approved Local JSONL Extracts (Post-Approval)
Once the owner approves downloading a subset JSONL extract from an audited Hugging Face dataset:
```powershell
.\venv\Scripts\python.exe -m intelligence.data.prepare `
  --mode local-bundle `
  --extra-jsonl data/downloads/gsm8k_train.jsonl `
  --adapter-type gsm8k `
  --source openai/gsm8k `
  --license-id MIT `
  --attribution "OpenAI GSM8K (MIT)" `
  --output-dir data/prepared_bundle
```

---

## 3. Verification Rules Before Any Bundle Enters Training
1. `leakage_check["clean"]` MUST be `True` (`exact_overlap_count == 0`, `prompt_overlap_count == 0`, `ngram_overlap_count == 0`).
2. `report["license_counts"]` MUST exclude ShareAlike `CC-BY-SA-3.0` sets unless a ShareAlike-licensed release is explicitly chosen.
3. Every `.jsonl` SHA-256 in `dataset_manifest.json` MUST match UTF-8 disk bytes before uploading or syncing shards to Kaggle.
