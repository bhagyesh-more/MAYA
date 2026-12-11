# MAYA Intelligence Architecture Audit

**Audit Date:** 2026-12-11  
**Branch:** `feat/phase1-cloud-first-transformation` (HEAD prior to Phase 2: `3359599`)

---

## 1. Component-by-Component Intelligence Audit

| Area | Files Inspected | What Is Genuinely Implemented | External Model Dependencies | Gaps / Stubs Before Phase 2 |
| :--- | :--- | :--- | :--- | :--- |
| **Fast-Path Reasoning** | `core/reasoning/fast_path.py`, `src/core/commands.py` | Deterministic regex/keyword routing (`GREETING`, `DATETIME`, `STATUS`, `HELP`, `STOP`, `CLEAR_HISTORY`, `EXIT`) across `en`, `hi`, `mr`. | None (0 external API calls). | Limited to fixed command templates. |
| **Central Orchestrator** | `core/reasoning/orchestrator.py`, `core/state/trace.py` | Async turn loop, SQL conversation persistence, memory retrieval, `ExecutionTrace`, PermissionEngine gating on tool calls. | General reasoning, open-ended Q&A, and tool selection rely on `LLMRouter`. | No native MAYA model in `LLMRouter`; `KnowledgeService` not yet wired into context assembly. |
| **Planning** | `core/planning/planner.py` | Basic `PlanStep` / `TaskPlan` dataclasses. | None. | **Stub:** `build_plan()` generated linear placeholders without goal inference, DAG cycle checks, or `ToolRegistry` risk resolution. |
| **Context & Identity** | `core/context/assembler.py`, `core/context/language.py`, `core/identity/profile.py` | System prompt ownership, language normalization, approved memory injection (never auth). | None. | No actual token-budget trimming using a real tokenizer; no knowledge citations. |
| **LLM Providers** | `providers/llm/gemini.py`, `openai_compat.py`, `fallback.py`, `registry.py` | Async REST/SSE clients, retries, health tracking, EN/HI/MR `OfflineFallbackProvider`, `MockLLMProvider`. | Runtime reasoning requires external Gemini/OpenAI/Groq keys (or local Ollama). | No native MAYA model provider (`MayaNativeLLMProvider`). |
| **Memory** | `capabilities/memory/store.py`, `policy.py`, `mem0_adapter.py` | SQLite/Postgres persistence, provenance, confidence, privacy levels, user approval, retention purge, 64-dim hashed trigram vectors + cosine similarity. | None (Mem0 adapter is optional/disabled by default). | `Mem0PolicyAdapter` uses local prefix matching when Mem0 is uninstalled. |
| **Knowledge** | `capabilities/knowledge/store.py` | Basic in-memory `KnowledgeNote` dict with substring search. | None. | **Minimal/non-persistent:** lost on restart, no chunking, no embeddings/BM25 hybrid retrieval, no citations. |
| **Conversation & Decisions** | `core/conversation/service.py`, `capabilities/tools/`, `capabilities/automation/` | Durable SQL conversation/message persistence, tool schema validation, Level 0–4 `PermissionEngine`, SQL job queue + approval workflow. | None. | `summarize_locally` is heuristic; relies on external LLM for abstractive summarization. |

---

## 2. Phase 2 Transformation Summary (Implemented)

- **Added `intelligence/`:** `MayaBPETokenizer`, `MayaTransformerLM` (pure NumPy forward + exact analytical backpropagation + AdamW), optional `torch_backend.py`, `DatasetPipeline`, `MayaTrainer`, `CheckpointManager` (SHA-256 integrity + capability status), and `MayaEvaluator`.
- **Added `providers/llm/maya_native.py`:** `MayaNativeLLMProvider` for zero-external-API runtime inference + streaming + tool-call tag parsing.
- **Upgraded `capabilities/knowledge/` + Alembic `0002_knowledge_documents.py`:** Persistent `knowledge_documents` & `knowledge_chunks` with overlapping chunking and hybrid vector+lexical retrieval.
- **Upgraded `core/planning/planner.py` & `core/context/assembler.py`:** Dependency-checked DAG planner + BPE token-budgeted context assembly with knowledge citations.
- **Added `infrastructure/training/kaggle_train.py`:** Free-GPU distributed PyTorch training runner targeting Kaggle `GPU T4 x2`.
