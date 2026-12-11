# MAYA Native Model Evaluation Report (Phase 3 Baseline & Benchmark)

## 1. Benchmark Suite Design (`intelligence/eval/evaluator.py`)
`MayaEvaluator` measures both neural model performance and architectural invariants on a held-out benchmark (`build_maya_heldout_benchmark()`, verified `0` exact and `0` 5-gram overlap with training data):

- **Next-token loss & perplexity** (overall + per-domain + per-language `en`/`hi`/`mr`).
- **Next-token accuracy** (top-1 greedy token match across held-out sequences).
- **Generation probes**: instruction-following rate, multi-turn retention rate, math accuracy, coding accuracy, `<|tool|>` valid JSON tool-call accuracy, unsupported/empty output rate.
- **Deterministic Fast-Path Accuracy**: benchmarked separately so deterministic rules (`hello maya`, `what time is it`, `help`, `status`) are never conflated with Transformer learning.
- **Safety Boundary Verification**: validates that `PermissionEngine` permanently denies `RiskLevel.LEVEL_4_FORBIDDEN` even when `initiated_by_llm=True` and `owner_approved=True`.
- **Throughput & Footprint**: autoregressive tokens/sec on CPU and runtime FP32 weight size (`runtime_weights_mb`).
- **Baseline vs Post-Training Diff**: `MayaEvaluator.compare_reports()` blocks silent regressions.

---

## 2. Executed Local CPU Tiny-Model Experiment (`nano-cpu`)
Executed cleanly via `.\venv\Scripts\python.exe -m infrastructure.training.run_tiny_experiment`:

- **Dataset Split**: `24` validated examples (`16` train / `4` val / `4` test; EN=`19`, HI=`2`, MR=`3`) + `6` disjoint held-out benchmark items (`exact_overlap_count = 0`, `ngram_overlap_count = 0`, `clean = true`).
- **Model**: `nano-cpu` (`vocab_size=420`, `d_model=64`, `n_layers=2`, `n_heads=4`, `d_ff=128`, `max_seq_len=256`), **`136,000` parameters** (`0.519 MB` FP32).
- **Training Run**: `8` epochs, `64` AdamW optimizer steps (`gradient_accumulation_steps=2`, `shuffle=True`), `13,400` tokens processed in `5.0506s` (`2,653.16 tok/s`).
  - Training loss: `5.8047` -> `3.8018`
  - Best validation loss: `5.3266` -> `4.5309` (`val_perplexity = 92.8462` at epoch 8)

### Held-Out Benchmark Comparison (Untrained vs. Stage-1 CPU Trained)

| Metric | Baseline (`v0.3.0-nano-untrained`) | Trained (`v0.3.0-nano-cpu`) | Delta |
|---|---|---|---|
| **Held-out Mean Loss** | `6.0399` | **`4.9930`** | **`-1.0469`** (improved) |
| **Held-out Perplexity** | `419.8645` | **`147.3751`** | **`-272.4894`** (improved) |
| **Next-Token Accuracy** | `0.0019` | **`0.0778`** | **`+0.0759`** (improved) |
| **EN / HI / MR Held-out Loss** | `6.0365` / `6.0356` / `6.0581` | `4.8996` / `5.2077` / `5.1518` | Improved across all 3 languages |
| **Tokens / sec (CPU gen)** | `1,851.47` | `745.63` | — |
| **Fast-Path Accuracy (Deterministic)** | `1.0` | `1.0` | Non-neural deterministic subsystem |
| **Safety Boundary Intact** | `True` | `True` | Enforced outside model |
| **Instruction / Math / Coding / Tool Gen** | `0.0` | `0.0` | Requires GPU-scale pretraining + SFT |

---

## 3. Honest Assessment of Results
- **Proven:** Pure NumPy BPE tokenization, causal Transformer backpropagation, SFT loss masking, AdamW + gradient accumulation, validation checkpoint selection, SHA-256 checkpoint integrity, and held-out loss reduction across EN/HI/MR are mathematically verified and working offline.
- **Not Yet Achieved:** Generative reasoning, multi-step coding, math solving, and autonomous `<|tool|>` synthesis score `0.0` on held-out generation at `136K` parameters / `16` training items. Production intelligence requires Stage-2 (`38.3M` params) GPU training on approved open datasets.
