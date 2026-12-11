"""Comprehensive Tests for MAYA's Independent Intelligence Foundation.

Tests:
1. Native BPE Tokenizer: lossless UTF-8 across EN/HI/MR, special tokens, merge training, save/load.
2. Dataset Pipeline: validation, deduplication, secret redaction, JSONL round-trip, deterministic split.
3. Native Transformer LM: forward shapes, finite-difference gradient check, autoregressive streaming.
4. Real CPU Trainer: causal LM & SFT loss reduction on bootstrap corpus.
5. Checkpoint Manager: SHA-256 verification, reload parity, tamper detection.
6. Evaluator: loss/perplexity, throughput, fast-path accuracy, safety boundary verification.
7. MayaNativeLLMProvider: zero-external-API inference, streaming, `<|tool|>` parsing, untrained guard.
8. Persistent Knowledge Acquisition & DAG Planner & Token-Budgeted Context + API Routes.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
from fastapi.testclient import TestClient

from apps.api.main import create_app
from capabilities.knowledge.store import KnowledgeService, chunk_text
from capabilities.tools.builtin import register_builtin_tools
from capabilities.tools.registry import ToolRegistry
from core.config import MayaSettings
from core.context.assembler import ContextAssembler
from core.planning.planner import PlanStep, TaskPlanner
from infrastructure.database.models import OwnerAccount
from infrastructure.database.session import DatabaseManager
from intelligence.checkpoints.manager import CheckpointManager
from intelligence.data.pipeline import DatasetPipeline, MayaExample, build_maya_bootstrap_corpus
from intelligence.eval.evaluator import MayaEvaluator
from intelligence.model.config import MayaModelConfig
from intelligence.model.transformer import MayaTransformerLM
from intelligence.tokenizer.bpe import MayaBPETokenizer
from intelligence.training.trainer import MayaTrainer, TrainingConfig
from providers.llm.base import LLMMessage, ToolSpec
from providers.llm.maya_native import MayaNativeLLMProvider
from providers.llm.registry import LLMRouter
from security.authentication.auth import hash_password


def test_bpe_tokenizer_multilingual_lossless_roundtrip_and_merges(tmp_path: Path):
    samples = [
        "Hello Maya, plan my day today! <|tool|>{\"name\":\"get_current_datetime\"}<|/tool|>",
        "नमस्ते माया, आज का समय क्या है?",
        "नमस्कार माया, आजची तारीख काय आहे?",
    ] * 3
    tok = MayaBPETokenizer()
    tok.train(samples, target_vocab_size=340, min_frequency=2)
    assert tok.vocab_size > 267

    for text in samples[:3]:
        ids = tok.encode(text, add_bos=True, add_eos=True)
        decoded = tok.decode(ids, skip_special_tokens=False)
        assert decoded == f"<|bos|>{text}<|eos|>"
        assert tok.count_tokens(text) > 0

    tok_file = tmp_path / "tokenizer.json"
    digest = tok.save(tok_file)
    assert len(digest) == 64
    reloaded = MayaBPETokenizer.load(tok_file)
    assert reloaded.encode(samples[1]) == tok.encode(samples[1])


def test_dataset_pipeline_validation_dedup_and_secret_redaction(tmp_path: Path):
    pipeline = DatasetPipeline()
    raw = build_maya_bootstrap_corpus() + [
        MayaExample(user_text="", assistant_text="ignored empty"),
        build_maya_bootstrap_corpus()[0],  # duplicate
        MayaExample(
            user_text="My key is AIzaSyD1234567890abcdefghijklmnop",
            assistant_text="Never expose secrets.",
            language="en",
        ),
    ]
    cleaned, report = pipeline.clean_and_validate(raw)
    assert report.rejected_empty == 1
    assert report.duplicates_removed == 1
    assert report.secrets_redacted == 1
    assert all("AIzaSyD" not in ex.user_text for ex in cleaned)

    jsonl = tmp_path / "corpus.jsonl"
    pipeline.save_jsonl(cleaned, jsonl)
    loaded = pipeline.load_jsonl(jsonl)
    assert len(loaded) == len(cleaned)

    train, val = pipeline.split(cleaned, val_ratio=0.2)
    assert len(train) + len(val) == len(cleaned)
    assert len(val) >= 1


def test_transformer_analytical_gradients_match_finite_difference():
    cfg = MayaModelConfig(vocab_size=280, d_model=16, n_layers=1, n_heads=2, d_ff=32, max_seq_len=32, seed=7)
    model = MayaTransformerLM(cfg)
    inp = [1, 15, 22, 33, 44]
    tgt = [15, 22, 33, 44, 2]

    loss, grads = model.forward_and_loss(inp, tgt, pad_id=0)
    assert loss > 0.0

    # Check representative parameters across embeddings, attention, norm, MLP, and LM head
    eps = 1e-3
    rng = np.random.default_rng(123)
    for key in ("w_lm", "gamma_f", "b0.w_up", "b0.wq", "b0.gamma1", "w_tok"):
        arr = model.params[key]
        flat_idx = int(rng.integers(0, arr.size))
        orig = float(arr.flat[flat_idx])

        arr.flat[flat_idx] = orig + eps
        l_pos, _ = model.forward_and_loss(inp, tgt, pad_id=0)
        arr.flat[flat_idx] = orig - eps
        l_neg, _ = model.forward_and_loss(inp, tgt, pad_id=0)
        arr.flat[flat_idx] = orig

        num_grad = (l_pos - l_neg) / (2.0 * eps)
        ana_grad = float(grads[key].flat[flat_idx])
        assert abs(num_grad - ana_grad) < 2e-2, f"Gradient mismatch on {key}: num={num_grad}, ana={ana_grad}"


@pytest.mark.asyncio
async def test_training_checkpoint_integrity_eval_and_native_inference(tmp_path: Path):
    pipeline = DatasetPipeline()
    corpus, _ = pipeline.clean_and_validate(build_maya_bootstrap_corpus())
    train_data, eval_data = pipeline.split(corpus, val_ratio=0.2)

    tok = MayaBPETokenizer()
    tok.train([ex.format_full() for ex in corpus], target_vocab_size=360, min_frequency=2)

    cfg = MayaModelConfig(vocab_size=tok.vocab_size, d_model=32, n_layers=1, n_heads=2, d_ff=64, max_seq_len=128, seed=11)
    model = MayaTransformerLM(cfg)

    # Verify untrained provider refuses to claim readiness
    untrained_provider = MayaNativeLLMProvider(model=model, tokenizer=tok, manifest=None)
    assert untrained_provider.is_available() is False

    trainer = MayaTrainer(
        model=model,
        tokenizer=tok,
        config=TrainingConfig(epochs=6, learning_rate=5e-3, warmup_steps=2, mode="sft"),
    )
    t_report = trainer.train(train_data, eval_data)
    assert t_report.steps_completed > 0
    assert t_report.final_train_loss < t_report.initial_train_loss

    evaluator = MayaEvaluator()
    e_report = evaluator.evaluate(
        model=model,
        tokenizer=tok,
        eval_examples=eval_data,
        checkpoint_version="v0.1.0-nano",
        capability_status="micro_baseline_cpu",
    )
    assert e_report.fast_path_accuracy == 1.0
    assert e_report.safety_boundary_passed is True
    assert e_report.tokens_per_second > 0.0

    # Save & verify SHA-256 checkpoint integrity
    ckpt_mgr = CheckpointManager(tmp_path / "checkpoints")
    manifest = ckpt_mgr.save_checkpoint(
        version="v0.1.0-nano",
        model=model,
        tokenizer=tok,
        capability_status="micro_baseline_cpu",
        training_metrics={"final_loss": t_report.final_train_loss},
        eval_metrics=e_report.to_dict(),
    )
    assert ckpt_mgr.verify_integrity("v0.1.0-nano") is True
    assert len(ckpt_mgr.list_checkpoints()) == 1

    # Load into MayaNativeLLMProvider and run independent local inference & streaming
    native = MayaNativeLLMProvider.from_checkpoint(tmp_path / "checkpoints", "v0.1.0-nano", allow_micro_inference=True)
    assert native.is_available() is True
    assert native.capability_status == "micro_baseline_cpu"

    router = LLMRouter(providers=[native], default_provider="maya_native")
    resp = await router.generate(
        [LLMMessage(role="user", content="Who are you?")],
        max_tokens=24,
        tools=[ToolSpec(name="get_current_datetime", description="Get time", parameters={"type": "object"})],
    )
    assert resp.provider in ("maya_native", "offline_fallback")
    assert resp.success is True

    streamed = [c async for c in native.stream([LLMMessage(role="user", content="Hello")], max_tokens=12)]
    assert streamed[-1].done is True

    # Verify tool-call tag extraction parser
    clean, calls = native._extract_tool_calls('Checking time.<|tool|>{"name":"get_current_datetime","arguments":{}}<|/tool|>')
    assert clean == "Checking time."
    assert len(calls) == 1 and calls[0].name == "get_current_datetime"

    # Tamper detection on weights file
    (tmp_path / "checkpoints" / "v0.1.0-nano" / "weights.npz").write_bytes(b"corrupted")
    assert ckpt_mgr.verify_integrity("v0.1.0-nano") is False
    with pytest.raises(ValueError):
        ckpt_mgr.load_checkpoint("v0.1.0-nano", verify_hash=True)


def test_knowledge_hybrid_retrieval_dag_planner_and_token_budget(tmp_path: Path):
    db = DatabaseManager(f"sqlite:///{(tmp_path / 'know.db').as_posix()}")
    db.create_all()
    ks = KnowledgeService()

    assert len(chunk_text("word " * 200, chunk_chars=120, overlap_chars=20)) >= 3

    with db.session_scope() as s:
        owner = OwnerAccount(username="owner", password_hash=hash_password("pw"))
        s.add(owner)
        s.flush()
        doc = ks.ingest_document(
            s,
            owner.id,
            title="MAYA Architecture Notes",
            content="MAYA runs fast-path deterministic commands locally and gates Risk Level 2 tools behind owner approval.",
            source_uri="docs/ARCHITECTURE.md",
            tags=["architecture", "security"],
        )
        hits = ks.retrieve_hybrid(s, owner.id, "owner approval risk level 2", limit=3)
        assert len(hits) >= 1
        assert hits[0].document_id == doc.id

    # DAG planner validation & cycle detection
    reg = ToolRegistry()
    register_builtin_tools(reg)
    planner = TaskPlanner(tool_registry=reg)
    plan = planner.build_plan("Search my notes and check the time, then send a webhook")
    assert plan.is_valid_dag is True
    assert plan.requires_approval is True
    assert any(s.tool_name == "knowledge_lookup" for s in plan.steps)

    cyclic = planner.build_plan(
        "Cyclic test",
        explicit_steps=[
            PlanStep(step_id=1, description="A", tool_name="search_memory", depends_on=[2]),
            PlanStep(step_id=2, description="B", tool_name="knowledge_lookup", depends_on=[1]),
        ],
    )
    assert cyclic.is_valid_dag is False

    # Token-budgeted context assembly trims oldest history to fit budget
    assembler = ContextAssembler(max_context_tokens=220)
    long_history = [LLMMessage(role="user", content=f"Historical turn number {i} " * 8) for i in range(10)]
    assembled = assembler.build_messages(
        user_text="Latest question",
        history=long_history,
        knowledge=hits,
    )
    assert len(assembled) < len(long_history) + 2
    assert assembled[-1].content == "Latest question"


def test_intelligence_and_knowledge_api_endpoints(tmp_path: Path):
    settings = MayaSettings(
        MAYA_ENV="test",
        MAYA_DATABASE_URL=f"sqlite:///{(tmp_path / 'intel_api.db').as_posix()}",
        MAYA_OWNER_USERNAME="owner",
        MAYA_OWNER_PASSWORD="TestOwnerPassword!123",
        MAYA_JWT_SECRET="test-jwt-secret-key-at-least-32-bytes",
        MAYA_NATIVE_CHECKPOINT_DIR=str(tmp_path / "ckpts"),
        MAYA_RATE_LIMIT_RPM=1000,
    )
    app = create_app(settings=settings, enable_background_worker=False)
    with TestClient(app) as client:
        tok = client.post(
            "/api/v1/auth/login",
            json={"username": "owner", "password": "TestOwnerPassword!123"},
        ).json()["access_token"]
        headers = {"Authorization": f"Bearer {tok}"}

        st = client.get("/api/v1/intelligence/status", headers=headers)
        assert st.status_code == 200
        assert st.json()["checkpoints_count"] == 0

        plan = client.post(
            "/api/v1/planning/preview",
            headers=headers,
            json={"goal": "Check my knowledge notes and current time"},
        )
        assert plan.status_code == 200
        assert plan.json()["is_valid_dag"] is True

        ing = client.post(
            "/api/v1/knowledge/documents",
            headers=headers,
            json={
                "title": "Kaggle Quota Policy",
                "content": "Kaggle free tier offers dual NVIDIA T4 x2 GPUs with 30 hours per week and no credit card.",
                "tags": ["gpu", "kaggle"],
            },
        )
        assert ing.status_code == 200

        search = client.get("/api/v1/knowledge/search?q=Kaggle+T4", headers=headers)
        assert search.status_code == 200
        assert len(search.json()["citations"]) == 1


def test_phase3_corpus_multilingual_leakage_and_pii_redaction(tmp_path: Path):
    from intelligence.data import (
        DatasetPipeline,
        MayaExample,
        build_maya_heldout_benchmark,
        build_maya_phase3_corpus,
        detect_language,
        get_dataset_manifest,
    )

    assert detect_language("नमस्ते माया, तुम कौन हो?") == "hi"
    assert detect_language("नमस्कार माया, तू कोण आहेस?") == "mr"
    assert detect_language("Hello MAYA, build the plan.") == "en"

    pipeline = DatasetPipeline(dataset_version="phase3-v1")
    noisy = build_maya_phase3_corpus() + [
        MayaExample(
            user_text="Email me at owner@example.org or call +91 98765 43210 from C:\\Users\\TestUser\\notes.txt",
            assistant_text="PII removed safely.",
            language="auto",
        ),
        MayaExample(
            user_text="aaaaaaaaaaaaaa",
            assistant_text="spam spam spam spam spam spam spam spam spam spam spam spam spam spam",
        ),
    ]
    cleaned, report = pipeline.clean_and_validate(noisy)
    assert report.pii_redacted == 1
    assert report.rejected_low_quality >= 1
    assert all("owner@example.org" not in ex.user_text for ex in cleaned)
    assert all("+91 98765 43210" not in ex.user_text for ex in cleaned)

    heldout = build_maya_heldout_benchmark()
    bundle = pipeline.export_versioned_bundle(
        output_dir=tmp_path / "bundle",
        raw_examples=build_maya_phase3_corpus(),
        val_ratio=0.15,
        test_ratio=0.15,
        benchmark_examples=heldout,
    )
    assert bundle["leakage_check"]["clean"] is True
    assert bundle["leakage_check"]["exact_overlap_count"] == 0
    assert bundle["leakage_check"]["ngram_overlap_count"] == 0
    assert (tmp_path / "bundle" / "dataset_manifest.json").is_file()
    assert len(get_dataset_manifest()) >= 6


def test_trainer_grad_accumulation_and_resume_recovery(tmp_path: Path):
    from intelligence.data import build_maya_phase3_corpus

    pipeline = DatasetPipeline()
    corpus, _ = pipeline.clean_and_validate(build_maya_phase3_corpus()[:12])
    train_data, val_data = pipeline.split(corpus, val_ratio=0.2)

    tok = MayaBPETokenizer()
    tok.train([ex.format_full() for ex in corpus], target_vocab_size=360, min_frequency=2)
    cfg = MayaModelConfig(vocab_size=tok.vocab_size, d_model=32, n_layers=1, n_heads=2, d_ff=64, max_seq_len=128, seed=19)

    model1 = MayaTransformerLM(cfg)
    t1 = MayaTrainer(
        model1,
        tok,
        TrainingConfig(
            epochs=3,
            learning_rate=4e-3,
            gradient_accumulation_steps=2,
            save_dir=str(tmp_path / "run1"),
        ),
    )
    rep1 = t1.train(train_data, val_data)
    resume_dir = t1.save_resume_state(tmp_path / "resume_ckpt")
    assert (tmp_path / "run1" / "training_manifest.json").is_file()

    model2 = MayaTransformerLM(cfg)
    t2 = MayaTrainer(
        model2,
        tok,
        TrainingConfig(epochs=6, learning_rate=4e-3, gradient_accumulation_steps=2),
    )
    meta = t2.load_resume_state(resume_dir)
    assert meta["step"] == rep1.steps_completed
    assert np.allclose(model1.params["w_tok"], model2.params["w_tok"])

    rep2 = t2.train(train_data, val_data)
    assert rep2.steps_completed > rep1.steps_completed


def test_vram_estimator_kaggle_plan_and_eval_comparison():
    from infrastructure.training.kaggle_train import build_experiment_plan
    from intelligence.data import build_maya_heldout_benchmark, build_maya_phase3_corpus

    small_plan = build_experiment_plan(preset="small", batch_size=4, grad_accum=4, fp16=True)
    assert small_plan["memory_profile_mb"]["parameter_count"] == 38_281_728
    assert small_plan["memory_profile_mb"]["fits_single_t4_16gb"] is True

    base_no_ckpt = MayaModelConfig.base_kaggle_t4().estimate_training_memory_mb(batch_size=2, grad_checkpoint=False)
    base_ckpt = MayaModelConfig.base_kaggle_t4().estimate_training_memory_mb(batch_size=2, grad_checkpoint=True)
    assert base_ckpt["activations_mb"] < base_no_ckpt["activations_mb"]

    pipeline = DatasetPipeline()
    cleaned, _ = pipeline.clean_and_validate(build_maya_phase3_corpus()[:12])
    heldout = build_maya_heldout_benchmark()
    tok = MayaBPETokenizer()
    tok.train([ex.format_full() for ex in cleaned], target_vocab_size=340, min_frequency=2)
    cfg = MayaModelConfig(vocab_size=tok.vocab_size, d_model=32, n_layers=1, n_heads=2, d_ff=64, max_seq_len=128, seed=21)
    model = MayaTransformerLM(cfg)
    ev = MayaEvaluator()
    before = ev.evaluate(model, tok, heldout, checkpoint_version="before", capability_status="untrained")
    trainer = MayaTrainer(model, tok, TrainingConfig(epochs=4, learning_rate=4e-3))
    trainer.train(cleaned)
    after = ev.evaluate(model, tok, heldout, checkpoint_version="after", capability_status="micro_baseline_cpu")
    comp = ev.compare_reports(before, after)
    assert comp["safety_boundary_intact"] is True
    assert "loss_delta" in comp and "next_token_accuracy_delta" in comp


@pytest.mark.asyncio
async def test_native_default_routing_and_cognitive_verifier(tmp_path: Path):
    from core.reasoning.orchestrator import MayaOrchestrator
    from core.reasoning.verifier import ResponseVerifier
    from providers.llm.base import ToolCall
    from providers.llm.fallback import MockLLMProvider

    settings = MayaSettings(
        MAYA_ENV="test",
        MAYA_DATABASE_URL=f"sqlite:///{(tmp_path / 'native_only.db').as_posix()}",
        MAYA_JWT_SECRET="test-jwt-secret-key-at-least-32-bytes",
    )
    assert settings.default_llm_provider == "maya_native"
    assert settings.allow_external_providers is False

    app = create_app(settings=settings, enable_background_worker=False)
    with TestClient(app) as client:
        tok = client.post(
            "/api/v1/auth/login",
            json={"username": "owner", "password": "change-me-in-env"},
        ).json()["access_token"]
        st = client.get("/api/v1/intelligence/status", headers={"Authorization": f"Bearer {tok}"})
        assert st.status_code == 200
        data = st.json()
        assert data["allow_external_providers"] is False
        assert data["external_providers"] == []

    # Verifier drops unregistered/hallucinated tool calls before PermissionEngine
    reg = ToolRegistry()
    register_builtin_tools(reg)
    verifier = ResponseVerifier()
    v = verifier.verify(
        raw_text="<|bos|>Checking notes.<|eos|>",
        tool_calls=[
            ToolCall(id="1", name="get_current_datetime", arguments={}),
            ToolCall(id="2", name="nonexistent_shell_exec", arguments={"cmd": "rm -rf"}),
        ],
        tool_registry=reg,
    )
    assert v.cleaned_text == "Checking notes."
    assert [tc.name for tc in v.valid_tool_calls] == ["get_current_datetime"]
    assert v.dropped_tool_calls == ["nonexistent_shell_exec"]

    # Orchestrator integrates planner + verifier trace steps cleanly
    db = DatabaseManager(f"sqlite:///{(tmp_path / 'orch.db').as_posix()}")
    db.create_all()
    with db.session_scope() as session:
        owner = OwnerAccount(username="owner", password_hash=hash_password("pw"))
        session.add(owner)
        session.flush()
        from security.authorization.policy import Principal
        mock_native = MockLLMProvider(
            canned_response="Planned step.<|eos|>",
            canned_tool_calls=[
                ToolCall(id="t1", name="get_current_datetime", arguments={}),
                ToolCall(id="t2", name="imaginary_tool", arguments={}),
            ],
        )
        orch = MayaOrchestrator(
            llm_router=LLMRouter(providers=[mock_native], default_provider="mock"),
            tool_registry=reg,
            planner=TaskPlanner(tool_registry=reg),
            verifier=verifier,
        )
        res = await orch.process_turn(
            session=session,
            principal=Principal(owner_id=owner.id, username="owner"),
            user_text="Check the time and organize my notes",
        )
        phases = [s["phase"] for s in res.trace["steps"]]
        assert "PLANNING" in phases
        assert "RESPONSE_VERIFIED" in phases
        assert "<|eos|>" not in res.response_text
        executed_tools = [e["tool"] for e in res.trace["tool_events"]]
        assert executed_tools == ["get_current_datetime"]
