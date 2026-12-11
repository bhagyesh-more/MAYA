# MAYA Native Intelligence Status & Capability Matrix

> **Honesty Commitment:** MAYA distinguishes between verified infrastructure, small-scale local CPU baselines, external GPU readiness, and capabilities that are still blocked pending approved GPU compute & dataset downloads.

---

## 1. Runtime Independence Status

- **Default LLM Provider:** `maya_native` (`MAYA_DEFAULT_LLM_PROVIDER=maya_native`).
- **External Adapters Disabled by Default:** `MAYA_ALLOW_EXTERNAL_PROVIDERS=false`.
- **No Silent Takeover:** `LLMRouter` (`allow_external_fallback=False`) blocks fallback to `gemini`, `openai`, or `groq` when `maya_native` is unavailable or fails. Unloaded native state surfaces via `OfflineFallbackProvider` with explicit `metadata["external_fallback_blocked"] = True` and `metadata["native_unavailable"] = True`.

---

## 2. Capability Classification Matrix

| Capability | Classification | Evidence / Current State |
|---|---|---|
| Byte-level multilingual BPE tokenizer (`en`/`hi`/`mr`) | **Fully Implemented & Tested** | Lossless UTF-8 round-trip, merge training, SHA-256 save/load verified by unit tests. |
| Pure NumPy Transformer (`MayaTransformerLM`) | **Fully Implemented & Tested** | Analytical forward/backward gradients match finite differences across all parameter groups. |
| CPU Trainer (`MayaTrainer`) | **Fully Implemented & Tested** | Gradient accumulation, SFT prompt masking, cosine LR, best-val tracking, early stopping, optimizer resume state (`m`, `v`, `step`). |
| Dataset & Leakage Pipeline (`DatasetPipeline`) | **Fully Implemented & Tested** | EN/HI/MR detection, secret/PII scrubbing, deduplication, 3-way splits, 5-gram leakage verification, SHA-256 bundle manifest. |
| Free-GPU PyTorch Backend & Kaggle Script | **Implemented / Untested on Real CUDA Locally** | AMP FP16, `GradScaler`, gradient checkpointing, resume checkpoints, VRAM estimator, and `--dry-run-plan` verified on CPU; CUDA execution blocked until owner approves Kaggle GPU session & PyTorch GPU environment. |
| Checkpoint Integrity & Native Inference Adapter | **Fully Implemented & Tested** | SHA-256 verified weights + streaming `<|tool|>` extraction; refuses inference on `"untrained"` status. |
| Cognitive Orchestration (`Planner` -> `Native LLM` -> `ResponseVerifier` -> `PermissionEngine`) | **Fully Implemented & Tested** | Execution traces log `PLANNING`, `RESPONSE_VERIFIED`, `TOOL_EVALUATION`; hallucinated tool calls dropped before `PermissionEngine`. |
| Held-out Model Evaluation Suite (`MayaEvaluator`) | **Fully Implemented & Tested** | Verified real loss/perplexity reduction (`6.0399 -> 4.9930`) on disjoint held-out EN/HI/MR benchmark for `nano-cpu`. |
| Conversational Fluency, Math, Coding & Tool Synthesis at Scale | **Not Yet Trained (Blocked on Approved GPU Compute & Open Datasets)** | Stage-1 `136K`-param CPU experiment scored `0.0` on held-out generation; requires Stage-2 (`38.3M`) GPU pretraining/SFT. |

---

## 3. Approval Gates Required Before Stage-2 Training
1. Owner approval to launch a free Kaggle GPU T4 x2 notebook session (phone verification required by Kaggle).
2. Owner approval to download verified open-license datasets (`FineWeb`, `Sangraha` HI/MR, `OASST2`, `GSM8K`, `MBPP`).
3. Owner review & import of the exported GPU checkpoint into `data/checkpoints/` with `MAYA_NATIVE_VERSION` configured.
