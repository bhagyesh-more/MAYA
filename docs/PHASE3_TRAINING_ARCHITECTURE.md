# MAYA Phase 3 — Native Training & Cognitive Architecture

## 1. Purpose & Non-Negotiable Principle
MAYA's permanent runtime requirement is **model independence**: MAYA must think, reason, plan, and respond using its own neural model (`MayaTransformerLM` + `MayaBPETokenizer`) without mandatory runtime dependency on Gemini, ChatGPT/OpenAI, Groq, or Claude.

External LLM providers remain strictly optional (`MAYA_ALLOW_EXTERNAL_PROVIDERS=false` by default) and `LLMRouter` enforces native isolation (`allow_external_fallback=False` when `default_provider="maya_native"`), preventing external APIs from silently taking over when the native checkpoint is unloaded or fails.

---

## 2. Phase 3 Architecture Audit Findings

| Component | Audit Finding | Phase 3 Resolution |
|---|---|---|
| `intelligence/model/config.py` | `small-48m-kaggle-t4` docstring stated `~48M`, while actual untied formula gives **`38,281,728` (~38.3M)** params; `base-160m-kaggle-t4` untied formula gives **`127,421,184` (~127.4M)** params. Missing VRAM/activation estimator. | Added `estimate_training_memory_mb()` and `estimate_gpu_hours()`; documented exact parameter & VRAM math. |
| `intelligence/model/torch_backend.py` | Lacked gradient checkpointing and NumPy-to-PyTorch import for cross-session resume. | Added `use_grad_checkpoint` (`torch.utils.checkpoint.checkpoint`) and `import_numpy_params()`. |
| `intelligence/training/trainer.py` | Lacked gradient accumulation, early stopping, resume state (`m`/`v`/`step`), and structured manifests. | Added `gradient_accumulation_steps`, `early_stopping_patience`, `save_resume_state()` / `load_resume_state()`, `training_manifest.json`, and `training_metrics.jsonl`. |
| `infrastructure/training/kaggle_train.py` | Lacked FP16 AMP, `GradScaler`, grad accumulation, interval `.pt` checkpoints, resume support, and VRAM profiling. | Added `torch.amp.autocast('cuda', fp16)`, `GradScaler`, `--grad-accum`, `--grad-checkpoint`, `--save-every-steps`, `--resume-from`, `--dry-run-plan`, and `torch.cuda.max_memory_allocated()`. |
| `intelligence/data/pipeline.py` | Only had 10-item bootstrap, no EN/HI/MR detector, no PII scrubber, no 3-way split or benchmark leakage check. | Added `corpus_builder.py` (24 train/val/test + 6 held-out), `dataset_manifest.py`, `detect_language()`, `scrub_pii_and_secrets()`, `_is_low_quality()`, `split_three_way()`, `check_benchmark_leakage()`, and `export_versioned_bundle()`. |
| `intelligence/eval/evaluator.py` | Did not evaluate per-domain losses, EN/HI/MR breakdown, next-token accuracy, or before/after regression. | Expanded `EvaluationReport` and added `MayaEvaluator.compare_reports()`. |
| `core/config.py` & `apps/api/deps.py` & `providers/llm/registry.py` | Previously defaulted `MAYA_DEFAULT_LLM_PROVIDER` to `"gemini"` and registered external providers alongside native. | Switched default to `maya_native`, `MAYA_ALLOW_EXTERNAL_PROVIDERS=false`, external adapters disabled unless opted in, no silent external takeover. |
| `core/reasoning/orchestrator.py` | `TaskPlanner` existed on `AppContainer` (`apps/api/deps.py`) but was not integrated into `process_turn()` trace; missing structured tool verifier. | Added `TurnPhase.PLANNING`, `core/reasoning/verifier.py` (`ResponseVerifier`), and `TurnPhase.RESPONSE_VERIFIED` prior to `PermissionEngine`. |

---

## 3. Native Cognitive Turn Workflow

Every non-fast-path turn in `MayaOrchestrator.process_turn()` follows this deterministic, security-bounded pipeline:

1. **Input Normalization & Persistence**: Persist user turn via `ConversationService` and log trace start (`TurnPhase.RECEIVED`).
2. **Deterministic Fast Path (Clearly Separated from Neural Intelligence)**: Exact greetings, clock, help, and status match `FastPathRouter` (`TurnPhase.FAST_PATH`) without falsely attributing rule matches to Transformer reasoning.
3. **Token-Budgeted Context Assembly (`TurnPhase.CONTEXT_ASSEMBLED`)**: `ContextAssembler` combines identity system prompt, conversation summary, approved `MemoryStore` snippets (strictly tagged non-authoritative), `KnowledgeService` hybrid citations, and recent turns within `max_context_tokens`.
4. **DAG Planning Pre-Classification (`TurnPhase.PLANNING`)**: `TaskPlanner.build_plan()` infers step DAG and flags Risk Levels before model execution.
5. **Native Inference (`TurnPhase.LLM_REASONING`)**: `LLMRouter` invokes `MayaNativeLLMProvider` (`MayaTransformerLM` + `MayaBPETokenizer`). External providers are excluded when `allow_external_providers=false`.
6. **Structured Response Verification (`TurnPhase.RESPONSE_VERIFIED`)**: `ResponseVerifier.verify()` strips special tokens (`<|bos|>`, `<|eos|>`, etc.), validates `<|tool|>` calls against `ToolRegistry`, drops unknown/hallucinated tool names, and checks knowledge grounding overlap.
7. **Permission Enforcement (`TurnPhase.TOOL_EVALUATION`)**: Validated tool calls pass through `PermissionEngine`:
   - Level 0–1 execute within policy.
   - Level 2–3 create `ApprovalRequest` records and wait for explicit owner approval.
   - Level 4 is permanently denied even if model output requests override.
8. **Execution Traces & Memory Candidate Extraction**: Full turn trace recorded in SQL (`AuditRecord`) and assistant message metadata; candidate memories remain unapproved (`user_approved=False`) until explicit owner confirmation.
