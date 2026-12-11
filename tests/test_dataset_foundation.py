"""Tests for MAYA Phase 4 Dataset Foundation: Adapters, Quality Scoring, Near-Dedup, Mixture, Manifest & CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from intelligence.data import (
    DatasetPipeline,
    MayaExample,
    MixtureBalancer,
    NearDuplicateDetector,
    adapt_gsm8k_row,
    adapt_instruction_pair,
    adapt_mbpp_row,
    adapt_pretraining_document,
    adapt_sharegpt_conversation,
    build_machine_readable_manifest,
    build_maya_heldout_benchmark,
    export_machine_readable_manifest,
    ingest_jsonl_with_adapter,
    normalize_text,
    score_example_quality,
)
from intelligence.data.prepare import prepare_bundle


def test_adapters_preserve_attribution_and_block_test_splits(tmp_path: Path):
    pre = adapt_pretraining_document(
        {"text": "<div>Python functions allow clean modularity and reuse.</div>"},
        source="HuggingFaceFW/fineweb",
        license_id="ODC-By-1.0",
        attribution="HuggingFaceFW FineWeb",
        language="en",
    )
    assert pre is not None
    assert pre.license == "ODC-By-1.0"
    assert pre.attribution == "HuggingFaceFW FineWeb"

    instr = adapt_instruction_pair(
        {"instruction": "Summarize photosynthesis.", "input": "Plants use sunlight.", "output": "Plants convert light into energy."},
        source="ai4bharat/indic-align",
        license_id="CC-BY-4.0",
        attribution="AI4Bharat IndicAlign",
    )
    assert instr is not None and "Context:" in instr.user_text

    sg = adapt_sharegpt_conversation(
        {
            "conversations": [
                {"from": "system", "value": "You are MAYA."},
                {"from": "human", "value": "Check time now"},
                {"from": "gpt", "value": "Checking UTC clock.", "tool_call": {"name": "get_current_datetime", "arguments": {}}},
            ]
        },
        source="NousResearch/hermes-function-calling-v1",
        license_id="Apache-2.0",
        attribution="NousResearch",
        is_synthetic=True,
    )
    assert sg is not None and sg.turns is not None and len(sg.turns) == 2
    assert sg.tool_call_json is not None and "get_current_datetime" in sg.tool_call_json
    assert sg.is_synthetic is True

    # Strictly quarantine held-out test splits in GSM8K and MBPP
    assert adapt_gsm8k_row({"question": "2+2?", "answer": "#### 4", "split": "test"}) is None
    gsm_train = adapt_gsm8k_row({"question": "What is 5+7?", "answer": "5 + 7 = 12. #### 12", "split": "train"})
    assert gsm_train is not None and "Final Answer: 12" in gsm_train.assistant_text

    assert adapt_mbpp_row({"text": "Write square", "code": "def sq(x): return x*x", "split": "test"}) is None
    mbpp_train = adapt_mbpp_row({"text": "Write square", "code": "def sq(x):\n    return x*x", "split": "train"})
    assert mbpp_train is not None and mbpp_train.domain == "coding"

    # JSONL ingestion round-trip
    jpath = tmp_path / "rows.jsonl"
    jpath.write_text(
        json.dumps({"question": "10+5?", "answer": "15 #### 15", "split": "train"}) + "\n"
        + json.dumps({"question": "held out", "answer": "99 #### 99", "split": "test"}) + "\n",
        encoding="utf-8",
    )
    ingested = ingest_jsonl_with_adapter(jpath, "gsm8k", source="openai/gsm8k", license_id="MIT", attribution="OpenAI")
    assert len(ingested) == 1


def test_quality_scoring_unicode_normalization_and_near_dedup():
    assert normalize_text("<p>Hello&nbsp;&amp; welcome</p>") == "Hello & welcome"
    # Code indentation preserved
    code = "def f():\n    return <div>1</div>"
    assert "    return" in normalize_text(code, domain="coding")

    good_score, good_reasons = score_example_quality("What is FastAPI?", "FastAPI is a modern Python web framework.")
    assert good_score == 1.0 and good_reasons == []

    bad_score, bad_reasons = score_example_quality(
        "Check http://a.example http://b.example http://c.example http://d.example now!",
        "spam \ufffd bad",
    )
    assert bad_score < 0.45
    assert "assistant_mojibake_replacement_char" in bad_reasons

    # Near-duplicate SimHash + Jaccard filter catches minor paraphrases
    nd = NearDuplicateDetector(jaccard_threshold=0.75, max_hamming_bits=7)
    t1 = "MAYA enforces independent PermissionEngine security checks on every tool invocation before execution."
    t2 = "MAYA enforces independent PermissionEngine security checks on every tool invocation before execution today."
    assert nd.is_duplicate_or_add(t1) is False
    assert nd.is_duplicate_or_add(t2) is True

    pipeline = DatasetPipeline(enable_near_dedup=True, near_dedup_threshold=0.80)
    cleaned, report = pipeline.clean_and_validate([
        MayaExample(user_text="Explain MAYA security checks.", assistant_text=t1, language="en"),
        MayaExample(user_text="Explain MAYA security checks.", assistant_text=t2, language="en"),
    ])
    assert report.near_duplicates_removed == 1
    assert len(cleaned) == 1


def test_mixture_balancer_caps_upsampling_and_synthetic_ratio():
    examples = (
        [MayaExample(user_text=f"EN prompt {i}", assistant_text=f"EN answer {i}", language="en") for i in range(20)]
        + [MayaExample(user_text=f"HI prompt {i}", assistant_text=f"नमस्ते उत्तर {i}", language="hi") for i in range(2)]
        + [MayaExample(user_text=f"SYN prompt {i}", assistant_text=f"Synth {i}", language="en", is_synthetic=True) for i in range(15)]
    )
    balanced = MixtureBalancer(max_upsample_factor=3.0, max_synthetic_ratio=0.15, seed=7).balance(
        examples,
        language_targets={"en": 0.70, "hi": 0.30},
        total_size=30,
    )
    hi_count = sum(1 for e in balanced if e.language == "hi")
    syn_count = sum(1 for e in balanced if e.is_synthetic)
    # 2 HI records * max_upsample_factor(3.0) = max 6 HI samples even if desired 30% of 30 (=9)
    assert hi_count <= 6
    assert syn_count / max(1, len(balanced)) <= 0.20


def test_leakage_prompt_prefix_detection_manifest_and_cli_prepare(tmp_path: Path):
    pipeline = DatasetPipeline()
    heldout = build_maya_heldout_benchmark()
    # Prompt-normalized duplicate must fail leakage check even if assistant text differs
    leaked_train = [MayaExample(user_text=heldout[0].user_text.upper(), assistant_text="Different wording")]
    leak_res = pipeline.check_benchmark_leakage(leaked_train, heldout)
    assert leak_res["clean"] is False
    assert leak_res["prompt_overlap_count"] == 1

    # Machine-readable manifest exports & validates ShareAlike quarantine
    manifest_obj = build_machine_readable_manifest("phase4-v1")
    assert manifest_obj["policy"]["aws_excluded"] is True
    assert manifest_obj["policy"]["auto_download_disabled"] is True
    assert "dolly_15k" in manifest_obj["policy"]["sharealike_quarantined_datasets"]

    m_file = export_machine_readable_manifest(tmp_path / "manifest.json", dataset_version="phase4-v1")
    assert m_file.is_file()
    loaded = json.loads(m_file.read_text(encoding="utf-8"))
    assert len(loaded["datasets"]) >= 11

    dry = prepare_bundle(output_dir=tmp_path / "out", dry_run=True)
    assert dry["dry_run"] is True
    assert dry["leakage_check"]["clean"] is True

    exported = prepare_bundle(output_dir=tmp_path / "out_full", dry_run=False)
    assert exported["leakage_check"]["clean"] is True
    assert (tmp_path / "out_full" / "train.jsonl").is_file()
    assert (tmp_path / "out_full" / "dataset_manifest.json").is_file()
