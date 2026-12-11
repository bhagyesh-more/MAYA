"""Dataset Format Adapters for Heterogeneous Open Corpora.

Maps approved upstream schemas (FineWeb/Sangraha pretraining docs, Instruction pairs,
ShareGPT/Hermes conversations, OASST1/2 ranked paths, GSM8K math, MBPP coding) into
MAYA's canonical MayaExample while preserving original source, license, and attribution
and automatically blocking held-out test splits from training ingestion.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from intelligence.data.pipeline import ConversationTurn, MayaExample


BLOCKED_BENCHMARK_SPLITS = frozenset({"test", "eval", "evaluation", "prompt"})


def _check_split_allowed(record: Dict[str, Any], allow_test_split: bool = False) -> bool:
    if allow_test_split:
        return True
    split = str(record.get("split") or record.get("_split") or "train").strip().lower()
    return split not in BLOCKED_BENCHMARK_SPLITS


def adapt_pretraining_document(
    record: Dict[str, Any],
    source: str,
    license_id: str,
    attribution: str,
    language: str = "auto",
    is_synthetic: bool = False,
) -> Optional[MayaExample]:
    """Adapt plain causal-LM document records (FineWeb, FineWeb-2, Sangraha, SmolLM-Corpus)."""
    text = (record.get("text") or record.get("content") or "").strip()
    if len(text) < 20:
        return None
    return MayaExample(
        user_text="Continue the following text coherently.",
        assistant_text=text,
        system_text="Pretraining document stream.",
        language=record.get("language") or language,
        domain="pretrain_text",
        source=source,
        license=license_id,
        attribution=attribution,
        is_synthetic=is_synthetic,
    )


def adapt_instruction_pair(
    record: Dict[str, Any],
    source: str,
    license_id: str,
    attribution: str,
    language: str = "auto",
    domain: str = "instruction_following",
    is_synthetic: bool = False,
) -> Optional[MayaExample]:
    """Adapt Alpaca / IndicAlign / Dolly-style instruction-input-output records."""
    if not _check_split_allowed(record):
        return None
    instr = (record.get("instruction") or record.get("prompt") or record.get("question") or "").strip()
    ctx = (record.get("context") or record.get("input") or "").strip()
    out = (record.get("response") or record.get("output") or record.get("answer") or "").strip()
    if not instr or not out:
        return None
    user_text = f"{instr}\nContext: {ctx}" if ctx else instr
    return MayaExample(
        user_text=user_text,
        assistant_text=out,
        language=record.get("language") or language,
        domain=record.get("category") or domain,
        source=source,
        license=license_id,
        attribution=attribution,
        is_synthetic=is_synthetic,
    )


def adapt_sharegpt_conversation(
    record: Dict[str, Any],
    source: str,
    license_id: str,
    attribution: str,
    language: str = "auto",
    is_synthetic: bool = False,
) -> Optional[MayaExample]:
    """Adapt ShareGPT / Hermes / Glaive multi-turn conversations + optional tool-call JSON."""
    if not _check_split_allowed(record):
        return None
    convs = record.get("conversations") or record.get("messages") or []
    turns: List[ConversationTurn] = []
    sys_txt = "You are MAYA, an independent personal AI assistant."
    first_user = ""
    last_ast = ""
    first_tool_json: Optional[str] = None

    for item in convs:
        role_raw = str(item.get("from") or item.get("role") or "").strip().lower()
        val = str(item.get("value") or item.get("content") or "").strip()
        if not val:
            continue
        if role_raw == "system":
            sys_txt = val
            continue
        if role_raw in ("human", "user"):
            turns.append(ConversationTurn(role="user", content=val))
            if not first_user:
                first_user = val
        elif role_raw in ("gpt", "assistant", "model"):
            tool_json: Optional[str] = None
            raw_tc = item.get("tool_call") or item.get("function_call")
            if isinstance(raw_tc, dict) and raw_tc.get("name"):
                tool_json = json.dumps({"name": raw_tc["name"], "arguments": raw_tc.get("arguments", {})})
                if first_tool_json is None:
                    first_tool_json = tool_json
            turns.append(ConversationTurn(role="assistant", content=val, tool_call_json=tool_json))
            last_ast = val

    if len(turns) < 2 or not first_user or not last_ast:
        return None
    domain = "tool_use" if first_tool_json else "multi_turn"
    return MayaExample(
        user_text=first_user,
        assistant_text=last_ast,
        system_text=sys_txt,
        language=record.get("language") or language,
        domain=domain,
        tool_call_json=first_tool_json,
        source=source,
        license=license_id,
        attribution=attribution,
        is_synthetic=is_synthetic,
        turns=turns,
    )


def adapt_gsm8k_row(
    record: Dict[str, Any],
    source: str = "openai/gsm8k",
    license_id: str = "MIT",
    attribution: str = "OpenAI GSM8K (MIT)",
) -> Optional[MayaExample]:
    """Adapt GSM8K math word problem (train split only; test split strictly blocked)."""
    if not _check_split_allowed(record, allow_test_split=False):
        return None
    q = (record.get("question") or "").strip()
    a = (record.get("answer") or "").strip()
    if not q or not a:
        return None
    cleaned_a = a.replace("#### ", "Final Answer: ")
    return MayaExample(
        user_text=q,
        assistant_text=cleaned_a,
        language="en",
        domain="math_reasoning",
        source=source,
        license=license_id,
        attribution=attribution,
        is_synthetic=False,
    )


def adapt_mbpp_row(
    record: Dict[str, Any],
    source: str = "google-research-datasets/mbpp",
    license_id: str = "CC-BY-4.0",
    attribution: str = "Google Research MBPP (CC-BY-4.0)",
) -> Optional[MayaExample]:
    """Adapt MBPP Python synthesis problem (train split only; test/prompt splits blocked)."""
    if not _check_split_allowed(record, allow_test_split=False):
        return None
    prompt = (record.get("prompt") or record.get("text") or "").strip()
    code = (record.get("code") or "").strip()
    if not prompt or not code:
        return None
    return MayaExample(
        user_text=prompt,
        assistant_text=code,
        language="en",
        domain="coding",
        source=source,
        license=license_id,
        attribution=attribution,
        is_synthetic=False,
    )


def adapt_records(
    records: Iterable[Dict[str, Any]],
    adapter_type: str,
    source: str,
    license_id: str,
    attribution: str,
    language: str = "auto",
    is_synthetic: bool = False,
) -> List[MayaExample]:
    """Ingest an iterable of raw dataset dictionaries via the selected canonical adapter."""
    out: List[MayaExample] = []
    for rec in records:
        ex: Optional[MayaExample] = None
        if adapter_type == "pretrain":
            ex = adapt_pretraining_document(rec, source, license_id, attribution, language=language, is_synthetic=is_synthetic)
        elif adapter_type == "instruction":
            ex = adapt_instruction_pair(rec, source, license_id, attribution, language=language, is_synthetic=is_synthetic)
        elif adapter_type == "sharegpt":
            ex = adapt_sharegpt_conversation(rec, source, license_id, attribution, language=language, is_synthetic=is_synthetic)
        elif adapter_type == "gsm8k":
            ex = adapt_gsm8k_row(rec, source=source, license_id=license_id, attribution=attribution)
        elif adapter_type == "mbpp":
            ex = adapt_mbpp_row(rec, source=source, license_id=license_id, attribution=attribution)
        else:
            raise ValueError(f"Unsupported adapter_type '{adapter_type}'.")
        if ex is not None:
            out.append(ex)
    return out


def ingest_jsonl_with_adapter(
    path: Path,
    adapter_type: str,
    source: str,
    license_id: str,
    attribution: str,
    language: str = "auto",
    is_synthetic: bool = False,
) -> List[MayaExample]:
    """Read local JSONL rows and map them cleanly through adapt_records."""
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return adapt_records(
        rows,
        adapter_type=adapter_type,
        source=source,
        license_id=license_id,
        attribution=attribution,
        language=language,
        is_synthetic=is_synthetic,
    )
