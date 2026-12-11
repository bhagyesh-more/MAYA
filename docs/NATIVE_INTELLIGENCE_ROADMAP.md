# MAYA Independent Intelligence Architecture & Free-GPU Roadmap

## 1. Permanent Architectural Principle

MAYA must ultimately think, reason, and answer using its **own independently developed neural model** (`MayaTransformerLM` + `MayaBPETokenizer`), with **zero mandatory runtime dependency** on Gemini, OpenAI, Claude, or external LLM APIs. External models or free GPUs are strictly offline research/training tools.

---

## 2. Implemented Capabilities vs Experimental Boundaries

| Capability | Current Status | Honest Technical Boundary |
| :--- | :--- | :--- |
| **`MayaBPETokenizer`** (`intelligence/tokenizer/bpe.py`) | **Implemented & CPU-tested** | Lossless UTF-8 byte-level BPE supporting `en`, `hi`, `mr` and MAYA control tokens (`<|sys|>`, `<|usr|>`, `<|ast|>`, `<|tool|>`, `<|obs|>`, `<|mem|>`). |
| **`MayaTransformerLM`** (`intelligence/model/transformer.py`) | **Implemented & CPU-tested** | Real decoder-only Transformer (RMSNorm, Causal MHA, GELU MLP) with analytical backpropagation verified against finite differences. |
| **`MayaTrainer` & `CheckpointManager`** (`intelligence/training/`, `checkpoints/`) | **Implemented & CPU-tested** | Real AdamW + cosine schedule training, SHA-256 integrity checks, and explicit capability labels (`untrained`, `micro_baseline_cpu`, `gpu_trained`, `verified_release`). |
| **`MayaNativeLLMProvider`** (`providers/llm/maya_native.py`) | **Implemented & CPU-tested** | Runs checkpoints locally with zero external APIs. **Untrained or CPU micro checkpoints are NOT general-purpose conversational models**; they exist to validate the pipeline until GPU-trained weights are produced. |
| **Persistent Knowledge & DAG Planner** (`capabilities/knowledge/`, `core/planning/`) | **Implemented & DB-tested** | SQLite/PostgreSQL chunked ingestion, hybrid vector+lexical citations, and DAG cycle/risk validation. |
| **Large-Scale Model Training** (`infrastructure/training/kaggle_train.py`) | **Ready for Owner Free-GPU Execution** | Targets `small-48m-kaggle-t4` (48M params) and `base-160m-kaggle-t4` (160M params). Not executed yet (requires owner Kaggle account & dataset). |

---

## 3. Free Distributed GPU Strategy (₹0, No Card, No AWS)

Verified Kaggle Free Tier specifications:
- **Accelerator:** **GPU T4 x2** (`2 × NVIDIA T4`, 16 GB VRAM each = 32 GB total VRAM; P100 retired).
- **Quota:** ~**30 GPU hours/week** (1:1 consumption on `T4 x2`), **12 hours max** per continuous session.
- **Billing Requirement:** **No credit card** required (mandatory phone verification only).

### Training Pipeline Stages
1. **Stage A (Tokenizer & Corpus Prep):** Curate & scrub multilingual (`en`/`hi`/`mr`), tool-use, planning, and safety-refusal datasets via `DatasetPipeline` -> `data/maya_train.jsonl`.
2. **Stage B (Pre-training / Mid-training on Kaggle T4 x2):** Run `infrastructure/training/kaggle_train.py --preset small` (or `base`) using PyTorch `DataParallel` across both T4 GPUs, checkpointing every epoch under 12-hour session limits.
3. **Stage C (SFT & Alignment):** Fine-tune on MAYA ChatML + `<|tool|>` format with prompt-loss masking and safety refusal examples.
4. **Stage D (Evaluation & Export):** Export `.npz` + `tokenizer.json` + `manifest.json` (`capability_status="gpu_trained"`), verify via `MayaEvaluator` and `CheckpointManager.verify_integrity()`, and enable via `MAYA_NATIVE_VERSION` in `.env`.
