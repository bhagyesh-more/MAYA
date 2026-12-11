# MAYA Phase 4 — Dataset License & Compliance Audit

> **Audit Principle:** Publicly downloadable does NOT imply unrestricted use. Every candidate below was verified against its official Hugging Face license metadata, SPDX license terms, attribution requirements, and redistribution constraints.

---

## 1. Master License Verification Table

| Dataset | Official License | SPDX ID | Commercial Use | Redistribution ShareAlike? | Attribution Required? | Audit Decision |
|---|---|---|---|---|---|---|
| `HuggingFaceFW/fineweb` | Open Data Commons Attribution v1.0 | `ODC-By-1.0` | Allowed | No | **Yes** (ODC-By attribution notice) | **APPROVED** (pretrain subset) |
| `HuggingFaceFW/fineweb-2` | Open Data Commons Attribution v1.0 | `ODC-By-1.0` | Allowed | No | **Yes** | **APPROVED** (HI/MR subset) |
| `HuggingFaceTB/smollm-corpus` | Open Data Commons Attribution v1.0 | `ODC-By-1.0` | Allowed | No | **Yes** | **APPROVED** (cap synthetic `cosmopedia-v2`) |
| `ai4bharat/sangraha` | Creative Commons Attribution 4.0 | `CC-BY-4.0` | Allowed | No | **Yes** (cite AI4Bharat Sangraha) | **APPROVED** (`verified` HI/MR splits) |
| `OpenAssistant/oasst1` & `oasst2` | Apache License 2.0 | `Apache-2.0` | Allowed | No | **Yes** (NOTICE / Apache-2.0 text) | **APPROVED** (`rank == 0` paths) |
| `ai4bharat/indic-align` | Creative Commons Attribution 4.0 | `CC-BY-4.0` | Allowed | No | **Yes** (+ review upstream sub-splits) | **APPROVED (Conditional)** — exclude `Dolly_T` |
| `databricks/databricks-dolly-15k` | Creative Commons Attribution-ShareAlike 3.0 | `CC-BY-SA-3.0` | Allowed | **YES (ShareAlike)** | **Yes** (Databricks + Wikipedia notices) | **QUARANTINED** from default bundle |
| `openai/gsm8k` | MIT License | `MIT` | Allowed | No | **Yes** (MIT copyright notice) | **APPROVED** (`train` split only; `test` excluded) |
| `google-research-datasets/mbpp` | Creative Commons Attribution 4.0 | `CC-BY-4.0` | Allowed | No | **Yes** (Google Research MBPP) | **APPROVED** (`train` split only; `test`/`prompt` excluded) |
| `glaiveai/glaive-function-calling-v2` | Apache License 2.0 | `Apache-2.0` | Allowed | No | **Yes** | **APPROVED** (synthetic; cap share & validate schemas) |
| `NousResearch/hermes-function-calling-v1` | Apache License 2.0 | `Apache-2.0` | Allowed | No | **Yes** | **APPROVED** (synthetic; cap share & validate schemas) |

---

## 2. Specific Compliance Rules Enforced in Code

1. **ShareAlike Quarantine (`CC-BY-SA-3.0`):** `databricks/databricks-dolly-15k` and `ai4bharat/indic-align` (`Dolly_T` subset) carry `CC-BY-SA-3.0` / upstream ShareAlike terms: redistributing any blended dataset containing them triggers ShareAlike across the combined dataset file. Therefore:
   - `dolly_15k` has `recommended_mixture_share = 0.0` in [dataset_manifest.py](file:///D:/Projects/MAYA/intelligence/data/dataset_manifest.py) and is quarantined (`sharealike_quarantined_datasets: ["dolly_15k"]`).
   - `Dolly_T` is listed in `excluded_splits` for `indic_align`.
2. **Mandatory Source & Attribution Preservation:** `MayaExample` and `DatasetPipeline.clean_and_validate()` preserve `source`, `license`, `attribution`, and `is_synthetic` per record and emit an aggregated `attribution_sources` registry inside `dataset_manifest.json` on every export.
3. **Evaluation Benchmark Exclusion:** `intelligence/data/adapters.py` (`_check_split_allowed`) blocks `test`, `eval`, `evaluation`, and `prompt` splits automatically during `gsm8k`, `mbpp`, `instruction`, and `sharegpt` ingestion so held-out test benchmarks cannot enter training sets.
4. **Personal & Credential Compliance:** CommonCrawl/web datasets can surface emails, API keys, phone numbers, IP addresses, or home paths. Every ingested record passes through `scrub_pii_and_secrets()` prior to serialization.
