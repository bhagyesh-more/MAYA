# MAYA Phase 4 — Dataset Research Report

> **Verification Policy:** All source URLs, formats, sizes, languages, and licenses below were verified against official Hugging Face repositories (`huggingface.co/datasets/...`) prior to inclusion. Zero external datasets were downloaded locally. Machine-readable catalog: [manifest.json](file:///D:/Projects/MAYA/intelligence/data/manifest.json).

---

## 1. Audited Candidate Datasets

### 1.1 `FineWeb` & `FineWeb-2`
- **Official Repositories:** `https://huggingface.co/datasets/HuggingFaceFW/fineweb` and `https://huggingface.co/datasets/HuggingFaceFW/fineweb-2`
- **Maintainer / Format:** Hugging Face (`HuggingFaceFW`) | Parquet / Arrow
- **Full Size:** `FineWeb` ~15 trillion tokens (~54.8 TB across 96 CommonCrawl snapshots); `FineWeb-2` ~5B documents (~20 TB across 1,800+ languages).
- **Languages & Categories:** General English web prose (`fineweb`); 1,800+ multilingual subsets including Hindi (`hin_Deva`) and Marathi (`mar_Deva`) (`fineweb-2`).
- **Quality & Limitations:** Web-crawled text contains HTML/navigation boilerplate, contact details/PII, spam domains, and potential public benchmark spillover; requires filtered subset streaming (~300M–500M tokens) rather than full mirrors.
- **Suitability for MAYA:** Strong English base fluency and secondary Indic coverage (`FineWeb-2`) when streamed and scrubbed via MAYA's quality/PII/near-dedup pipeline.

### 1.2 `SmolLM-Corpus` *(High-Value Addition)*
- **Official Repository:** `https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus`
- **Maintainer / Format:** Hugging Face (`HuggingFaceTB`) | Parquet / Arrow
- **Full Size:** ~470–673 GB total across 3 subsets (`fineweb-edu-dedup`: ~220B tokens; `cosmopedia-v2`: ~28B synthetic tokens / 39M items; `python-edu`: educational Python code).
- **Languages & Categories:** English educational web (`fineweb-edu-dedup`), Python educational scripts (`python-edu`), synthetic educational textbooks/blogs (`cosmopedia-v2`, generated via `Mixtral-8x7B-Instruct-v0.1`).
- **Quality & Limitations:** Significantly higher information density per token than raw CommonCrawl for sub-150M models; however `cosmopedia-v2` is 100% LLM-synthetic and must be capped to prevent synthetic style repetition.
- **Suitability for MAYA:** High value for `small` (~38.3M) pretraining via `fineweb-edu-dedup` + `python-edu`, with `cosmopedia-v2` capped <= 10%.

### 1.3 `Sangraha`
- **Official Repository:** `https://huggingface.co/datasets/ai4bharat/sangraha`
- **Maintainer / Format:** AI4Bharat | Parquet
- **Full Size:** ~251B tokens total across 22 Indic languages (including multi-billion-token `hi` and `mr` Devanagari splits).
- **Languages & Categories:** Hindi (`hi`) and Marathi (`mr`) general web, books, news, and verified cultural/encyclopedic documents across `verified`, `unverified`, and `synthetic` splits.
- **Quality & Limitations:** Selecting `synthetic` or `unverified` splits introduces machine-translation noise. Prioritize **`verified`** splits only.
- **Suitability for MAYA:** Primary open Indic corpus for Hindi & Marathi pretraining and BPE tokenizer vocabulary training.

### 1.4 `IndicAlign` *(High-Value Addition)*
- **Official Repository:** `https://huggingface.co/datasets/ai4bharat/indic-align`
- **Maintainer / Format:** AI4Bharat | Arrow / Parquet
- **Full Size:** ~74.7M–97.4M total prompt-response rows across 14 Indic languages + English (`IndicAlign-Instruct` and `IndicAlign-Toxic`).
- **Languages & Categories:** Hindi & Marathi instruction chat (`Anudesh`, `Wiki_Chat`, `WikiHow`, `OpenAssistant_T`, `Dolly_T`) and toxicity/safety refusal pairs (`HHRLHF_T`, `Toxic_Matrix`).
- **Quality & Limitations:** Contains translated subsets (`Dolly_T`) whose upstream origin (Databricks Dolly-15k) carries ShareAlike obligations, and synthetic generations. MAYA excludes `Dolly_T` and deduplicates translations.
- **Suitability for MAYA:** Critical bridge for Hindi & Marathi instruction SFT and Indic safety boundaries.

### 1.5 `OpenAssistant (OASST1 / OASST2)`
- **Official Repositories:** `https://huggingface.co/datasets/OpenAssistant/oasst1` & `https://huggingface.co/datasets/OpenAssistant/oasst2`
- **Maintainer / Format:** LAION / OpenAssistant Contributors | Parquet & `.jsonl.gz`
- **Full Size:** `oasst1`: 161,443 messages / >10K trees (~40–50 MB compressed); `oasst2`: 100K–1M row scale across 35+ languages.
- **Quality & Limitations:** Crowd-sourced multi-turn trees include low-quality or rejected branches unless filtered (`rank == 0`); English heavily outnumbers Hindi/Marathi rows.
- **Suitability for MAYA:** Primary multi-turn human conversational backbone for English SFT.

### 1.6 `Databricks Dolly-15k`
- **Official Repository:** `https://huggingface.co/datasets/databricks/databricks-dolly-15k`
- **Maintainer / Format:** Databricks, Inc. | JSONL / Parquet
- **Full Size:** `15,011` human-written rows (~13 MB).
- **Quality & Limitations:** Clean human-authored English QA/brainstorming/summarization, **but** carries `CC-BY-SA-3.0` ShareAlike terms if redistributed as part of a dataset bundle. No multi-turn or HI/MR coverage.
- **Suitability for MAYA:** Quarantined/optional (`recommended_mixture_share=0.0` in main Apache/ODC-By/CC-BY bundle). See [DATASET_LICENSE_AUDIT.md](file:///D:/Projects/MAYA/docs/DATASET_LICENSE_AUDIT.md).

### 1.7 `GSM8K`
- **Official Repository:** `https://huggingface.co/datasets/openai/gsm8k`
- **Maintainer / Format:** OpenAI | Parquet (`main` & `socratic` configs)
- **Full Size:** `8,792` rows total (`7,473` train / `1,319` test; ~4 MB).
- **Quality & Limitations:** English-only grade-school arithmetic word problems; small sample count creates high risk of memorization and benchmark contamination if `test` is not quarantined.
- **Suitability for MAYA:** Train split (`7,473` rows) for multi-step math CoT SFT; `1,319` test rows strictly excluded for held-out evaluation.

### 1.8 `MBPP`
- **Official Repository:** `https://huggingface.co/datasets/google-research-datasets/mbpp`
- **Maintainer / Format:** Google Research | Parquet
- **Full Size:** `~974–1,000` Python programming tasks (<2 MB).
- **Quality & Limitations:** Very small task count (especially sanitized train split); must be paired with `python-edu` to build genuine Python syntax generalization. `test`/`prompt` splits must never enter training.
- **Suitability for MAYA:** Train split only for Python function synthesis SFT.

### 1.9 `Glaive Function Calling v2` & `NousResearch Hermes Function Calling v1` *(High-Value Additions)*
- **Official Repositories:** `https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2` (~113K samples) & `https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1` (~12K samples)
- **Maintainer / Format:** Glaive AI / NousResearch | Parquet / JSON (ShareGPT format)
- **Quality & Limitations:** Model-generated tool schemas must be validated against JSON Schema and adapted onto MAYA's `<|tool|>...<|/tool|>` tags + `PermissionEngine` Risk Level 0–4 guardrails so external tool conventions cannot bypass owner approval.
- **Suitability for MAYA:** Structured JSON & tool-invocation syntax training alongside MAYA-authored permission/refusal trajectories.
