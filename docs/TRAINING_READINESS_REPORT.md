# MAYA Phase 4 — Training Readiness & Compute Feasibility Report

> **Honesty Commitment:** Section 1 states **measured** Phase 3/4 CPU baseline telemetry. Section 2 states **engineering estimates** computed via [config.py](file:///D:/Projects/MAYA/intelligence/model/config.py) and [kaggle_train.py](file:///D:/Projects/MAYA/infrastructure/training/kaggle_train.py) — GPU models have NOT been trained yet.

---

## 1. Measured Local Baseline (`nano-cpu`, Pure NumPy)
Executed locally via `.\venv\Scripts\python.exe -m infrastructure.training.run_tiny_experiment`:
- **Model:** `nano-cpu` (`vocab=420`, `d_model=64`, `n_layers=2`, `n_heads=4`, `d_ff=128`, `max_seq_len=256`, **`136,000` parameters**, `0.519 MB` weights).
- **Throughput:** `2,653.16 tokens/sec` training on CPU; `745.63–1,851.47 tokens/sec` greedy inference on CPU.
- **Result:** Train loss dropped `5.8047 -> 3.8018`; disjoint held-out loss dropped `6.0399 -> 4.9930` (`perplexity 419.86 -> 147.38`), **but** generative math/coding/tool-call accuracy scored **`0.0`**.
- **Conclusion:** Pipeline correctness is proven; intelligence is **NOT** yet achieved at `136K` params / `24` local items.

---

## 2. Estimated Scaling & Resource Analysis (`small` vs. `base`)

### 2.1 Parameter Counts & Tokenizer Requirements
| Configuration | Exact Untied Params | Recommended BPE Vocab | Indic Tokenizer Consideration |
|---|---:|---:|---|
| **`nano-cpu`** *(Stage 1)* | `136,000` (at `vocab=420`) | `420–512` | Byte-level UTF-8 only; high token inflation on HI/MR |
| **`small-48m-kaggle-t4`** *(Stage 2)* | **`38,281,728`** (~38.3M) | **`16,384`** | **Must train BPE merges on ~40% balanced HI/MR Devanagari text** so 3-byte UTF-8 Devanagari chars merge cleanly (~1.4x vs ~3.0x bytes/char without merges). |
| **`base-160m-kaggle-t4`** *(Stage 3)* | **`127,421,184`** (~127.4M) | **`32,768`** | Larger Hindi/Marathi subword coverage + Python/JSON symbols; higher embedding/LM-head VRAM cost. |

### 2.2 Minimum Useful Dataset & Disk Storage Estimates (Estimate)
- **`nano-cpu`:** Used only as an automated regression smoke test (~`24–500` examples, `< 1 MB`). Not useful for general reasoning.
- **`small-48m-kaggle-t4` (~38.3M params):**
  - Minimum meaningful pretraining: **~500M–766M tokens** (~20x parameters per Chinchilla ratio).
  - Pretrain shard storage (compressed Parquet / JSONL + tokenized shards): **~2.5–4.5 GB** disk.
  - SFT corpus (`80K–150K` multilingual + GSM8K/MBPP/Tool pairs): **~150–300 MB** JSONL.
  - Checkpoints (`FP32 weights.npz` = **`146.03 MB`** per export; PyTorch resume `.pt` ~`600 MB` with AdamW FP32 states). Fits comfortably inside Kaggle's `/kaggle/working` ~20 GB ephemeral disk.
- **`base-160m-kaggle-t4` (~127.4M params):**
  - Chinchilla-optimal pretraining: **~2.55B tokens** (~8–12 GB cleaned text shards + ~4 GB tokenized cache).
  - Checkpoints (`FP32 weights.npz` = **`486.07 MB`**; resume `.pt` ~`2.0 GB`). Tighter on disk if storing multiple snapshots.

### 2.3 GPU VRAM, Throughput & Free Hosting Feasibility (₹0 Budget, No Card, AWS Excluded)
Computed using `MayaModelConfig.estimate_training_memory_mb()` & `kaggle_train.py --dry-run-plan`:

| Platform & Tier | Card Req. | Weekly / Session Limits | `small` (~38.3M, FP16 `bs=4, seq=1024`) | `base` (~127.4M, FP16 `bs=2, seq=2048, grad_ckpt`) | Feasibility |
|---|---|---|---|---|---|
| **Kaggle GPU T4 x2** (`2 x 16 GB VRAM`) | No *(phone verif.)* | **~30 GPU hrs/week**, max 12h session | **`2,568.13 MB`** VRAM/GPU; ~`0.77` hrs / 50M tokens (~`11.8` hrs for 766M tokens at est. `18,000 tok/s`) | **`4,657.09 MB`** VRAM/GPU; ~`1.85` hrs / 50M tokens (~`94.3` hrs for 2.55B tokens at est. `7,500 tok/s`) | **Primary Host for Stage 2 (`small`)**; Stage 3 (`base`) requires 3–4 weeks of multi-session checkpoint resume. |
| **Google Colab Free (T4 16 GB)** | No | Dynamic quota, 12h max, ~90m idle cutoff | Fits VRAM (~2.57 GB); ~half throughput of T4 x2 | Fits VRAM (~4.66 GB); impractical wall-time for full pretrain | Good for tokenizer building & short SFT fine-tuning runs. |
| **Lightning AI Free Tier** | No | ~15–22 GPU hrs/month credit + CPU Studio | Fits VRAM; limited monthly GPU quota | Insufficient monthly GPU hours | Secondary SFT / evaluation host. |
| **AWS (SageMaker / EC2)** | — | **Strictly Excluded by Policy** | Excluded | Excluded | Disallowed. |

---

## 3. Staged Execution Recommendation
A **staged training progression** is strictly more practical than jumping directly to `base-160m`:
1. **Stage 1 (Done Locally):** `nano-cpu` verifies gradient math, pipeline integrity, resume recovery, and strict native-only serving.
2. **Stage 2A (Tokenizer + Pretrain `small` on Kaggle T4 x2):** Train `16,384`-vocab EN/HI/MR tokenizer first, then pretrain `small` on `500M–766M` tokens from audited subsets (`FineWeb-Edu`, `Sangraha verified HI/MR`, `python-edu`, capped `cosmopedia-v2`). Fits inside **~1–2 Kaggle sessions** (`< 15` hrs).
3. **Stage 2B (SFT `small`):** Fine-tune `small` on `80K–150K` OASST2 + IndicAlign + GSM8K + MBPP + Tool + MAYA Safety/Memory pairs (`~1–2` hrs), then benchmark against held-out suite (`GSM8K test`, `MBPP test`, `build_maya_heldout_benchmark()`, and EN/HI/MR coherence).
4. **Stage 3 (`base-160m`, Deferred Gate):** Proceed to `base-160m` **only after** Stage 2 demonstrates healthy validation loss convergence, low Indic token inflation, and passing safety/tool-schema benchmarks.
