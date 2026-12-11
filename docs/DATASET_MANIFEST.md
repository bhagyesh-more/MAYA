# MAYA Training Data System & Open Dataset Manifest

## 1. Architecture Overview (`intelligence/data/`)
- **`pipeline.py`**: `DatasetPipeline` handles structural validation (`min_chars`, `max_chars`), low-quality repetition/control-char filtering (`_is_low_quality`), API secret + PII redaction (`scrub_pii_and_secrets`: emails, phone numbers, Windows/Linux user paths), EN/HI/MR language classification (`detect_language`), SHA-256 content deduplication, deterministic 3-way splits (`split_three_way`), 5-gram + hash leakage detection (`check_benchmark_leakage`), and versioned bundle export (`export_versioned_bundle`).
- **`corpus_builder.py`**:
  - `build_maya_phase3_corpus()`: 24 original multi-domain examples spanning English (`19`), Hindi (`2`), and Marathi (`3`) across identity, greeting, QA, instruction following, multi-turn conversation, math reasoning, logic reasoning, coding, DAG planning, `<|tool|>` calling, and safety/permission refusals.
  - `build_maya_heldout_benchmark()`: 6 disjoint held-out benchmark examples verified to have `0` exact and `0` 5-gram overlap against `build_maya_phase3_corpus()`.
- **`dataset_manifest.py`**: Registry (`OPEN_DATASET_CATALOG`) of verified openly licensed datasets for future GPU runs.

---

## 2. Verified Open-License Dataset Manifest (External GPU Stage)

> **Policy:** No external dataset is downloaded automatically. Every dataset requires owner approval before downloading and retaining license attribution. Datasets with unverified licenses are excluded.

| Dataset | Maintainer | Verified License | Languages | Approx. Size | Intended MAYA Usage |
|---|---|---|---|---|---|
| `FineWeb / FineWeb-2` | Hugging Face | `ODC-By` | `en`, `hi`, `mr` | 100M–1B token filtered subsets | Base pretraining |
| `Sangraha` | AI4Bharat | `CC-BY-4.0` | `hi`, `mr` | Filtered HI/MR shards | Indic pretraining & BPE vocabulary |
| `OpenAssistant (OASST1 / OASST2)` | LAION / OpenAssistant | `Apache-2.0` | `en`, `hi`, `mr` | ~135K messages (~60 MB) | Multi-turn conversational SFT |
| `Databricks Dolly-15k` | Databricks | `CC-BY-SA-3.0` | `en` | 15,011 rows (~13 MB) | Instruction following & QA SFT *(ShareAlike obligation if redistributed)* |
| `GSM8K` | OpenAI | `MIT` | `en` | 8,792 math word problems (~4 MB) | Math reasoning SFT & held-out eval |
| `MBPP (Sanitized)` | Google Research | `CC-BY-4.0` | `en` | ~974 Python tasks (~1 MB) | Python coding SFT |

---

## 3. Data Provenance, Safety & Leakage Rules
1. Every `MayaExample` records `source`, `license`, and `dataset_version`.
2. Training bundles emit UTF-8 LF `train.jsonl`, `val.jsonl`, and `test.jsonl` alongside `dataset_manifest.json` with SHA-256 digests matching disk bytes.
3. Held-out benchmarks must pass `DatasetPipeline.check_benchmark_leakage(..., ngram_size=5)["clean"] == True` prior to model evaluation.
