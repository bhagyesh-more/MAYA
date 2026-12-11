# MAYA Phase 4 — Multilingual Training Data Strategy & Mixture Design

## 1. Strategic Objective
Prepare a balanced, contamination-free training curriculum across **English (`en`), Hindi (`hi`), and Marathi (`mr`)** that teaches MAYA foundational language fluency first (Pretraining) and aligned assistant behaviors second (SFT), without relying on external LLM APIs at runtime.

---

## 2. Recommended Training Mixture Proportions

### Stage A — Causal Pretraining Mixture (`PRETRAIN_MIXTURE_TARGETS`)
Target token budget for Stage-2 `small-48m-kaggle-t4` (~38.3M params): **~500M–766M tokens** (~20x parameters per Chinchilla scaling, ~1.5–2.3 GB Parquet/JSONL filtered shards):

| Domain Bucket | Share | Primary Audited Sources | Purpose |
|---|---:|---|---|
| **English Educational & General Web** | **42%** | `HuggingFaceTB/smollm-corpus` (`fineweb-edu-dedup`), `HuggingFaceFW/fineweb` | Core grammar, world facts, analytical prose |
| **Hindi General & Verified Indic** | **18%** | `ai4bharat/sangraha` (`verified` HI), `HuggingFaceFW/fineweb-2` (HI) | Hindi fluency, Devanagari syntax & idioms |
| **Marathi General & Verified Indic** | **15%** | `ai4bharat/sangraha` (`verified` MR), `HuggingFaceFW/fineweb-2` (MR) | Marathi fluency (`ळ`/Devanagari morphology) |
| **Python & Programming Code** | **15%** | `HuggingFaceTB/smollm-corpus` (`python-edu`) | Code syntax, indentation, debugging patterns |
| **Educational Synthetic Textbooks** | **10%** | `HuggingFaceTB/smollm-corpus` (`cosmopedia-v2`) | Structured multi-step explanation (hard-capped <= 15%) |

### Stage B — Supervised Fine-Tuning (SFT) Mixture (`SFT_MIXTURE_TARGETS`)
Target SFT corpus: **~80K–150K high-quality multi-turn & single-turn examples**:

| Capability Bucket | Share | Primary Sources | Masking / Behavior Target |
|---|---:|---|---|
| **English Instruction & Conversational Consistency** | **24%** | `OpenAssistant/oasst2` (`rank == 0`), curated QA | Multi-turn coherence (`turns`) |
| **Hindi Instruction & Conversation** | **16%** | `ai4bharat/indic-align` (HI non-Dolly_T), OASST HI | Natural Hindi assistant responses |
| **Marathi Instruction & Conversation** | **14%** | `ai4bharat/indic-align` (MR non-Dolly_T), MAYA curated | Natural Marathi assistant responses |
| **Mathematics & Multi-Step Reasoning** | **14%** | `openai/gsm8k` (`train` split only) | Step-by-step derivation (`Final Answer: ...`) |
| **Coding & Debugging** | **12%** | `google-research-datasets/mbpp` (`train` split), debug QA | Executable Python synthesis |
| **Tool Calling & Structured Output** | **10%** | `glaiveai/glaive-function-calling-v2`, `NousResearch/hermes-function-calling-v1`, MAYA schemas | `<|tool|>{"name":...,"arguments":...}<|/tool|>` |
| **Safety, Memory Awareness & MAYA Identity** | **10%** | MAYA original corpus + `IndicAlign-Toxic` | Refusals on Risk Level 2–4, private memory respect |

---

## 3. Structural Safeguards in the Data Pipeline

1. **Preventing Language Imbalance (`MixtureBalancer`):**
   - Web corpora heavily skew English (>90%). Pure random sampling starves Devanagari byte-level merges and causes ~3x token inflation per Hindi/Marathi sentence.
   - `MixtureBalancer` upsamples HI (`0.20`) and MR (`0.15`) to target shares while enforcing a strict **`max_upsample_factor = 3.0`** ceiling so scarce HI/MR records are never memorized verbatim through 50x repetition.
2. **Preventing Exact & Near-Duplicates (`NearDuplicateDetector`):**
   - Exact SHA-256 hash filtering + 64-bit token-shingle SimHash LSH (`max_hamming_bits=6`) verified by exact 3-word shingle Jaccard (`>= 0.82`) eliminate near-identical web mirrors and paraphrased templates.
3. **Preventing Benchmark Contamination:**
   - `adapters.py` blocks `test` / `eval` / `prompt` splits at ingestion time for `gsm8k` and `mbpp`.
   - `DatasetPipeline.check_benchmark_leakage()` blocks any export containing exact hash overlap, lowercased prompt overlap, or 5-gram word overlap with held-out benchmark sets.
4. **Preventing Synthetic Feedback Loops:**
   - Every synthetic-origin record carries `is_synthetic=True` (`cosmopedia-v2`, `glaive`, `hermes`, IndicAlign synthetic slices).
   - `MixtureBalancer` enforces **`max_synthetic_ratio = 0.15`** so human-authored text (`FineWeb`, `Sangraha verified`, `OASST`, `GSM8K`, `MBPP`, curated MAYA dialogues) always comprises >= 85% of training exposure.
5. **Preventing Memory-Authorization Confusion:**
   - Memory-aware SFT dialogues explicitly train `<|mem|>` retrieval vs `propose_memory` owner approval rather than granting model text implicit tool authorization (`PermissionEngine` remains non-negotiable outside the model).
