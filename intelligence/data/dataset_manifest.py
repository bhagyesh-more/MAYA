"""Machine-Readable Manifest of Audited Openly Licensed Datasets & Training Mixture Targets.

Every external dataset entry reflects verified repository metadata, license terms,
attribution requirements, ShareAlike/synthetic flags, and excluded benchmark splits.
MAYA NEVER automatically downloads large datasets without explicit owner approval.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List


@dataclass(frozen=True)
class OpenDatasetSpec:
    dataset_id: str
    name: str
    maintainer: str
    url: str
    format: str
    license: str
    spdx_id: str
    attribution_requirement: str
    commercial_use_allowed: bool
    sharealike_obligation: bool
    synthetic_origin: bool
    languages: List[str]
    approximate_size: str
    recommended_stage: str  # "pretrain", "sft", "eval_excluded"
    recommended_mixture_share: float
    intended_usage: str
    quality_caveats: str
    excluded_splits: List[str] = field(default_factory=list)
    license_verified: bool = True
    approval_required_before_download: bool = True


# Mixture proportions sum intentionally across pretraining vs SFT stages; see docs/TRAINING_DATA_STRATEGY.md
PRETRAIN_MIXTURE_TARGETS: Dict[str, float] = {
    "en_general_edu": 0.42,   # FineWeb-Edu / FineWeb filtered
    "hi_general": 0.18,       # Sangraha (verified HI) + FineWeb-2 HI
    "mr_general": 0.15,       # Sangraha (verified MR) + FineWeb-2 MR
    "code_python": 0.15,      # SmolLM python-edu
    "reasoning_synth": 0.10,  # Cosmopedia-v2 (capped <=15% synthetic to prevent collapse)
}

SFT_MIXTURE_TARGETS: Dict[str, float] = {
    "en_instruction_chat": 0.24,  # OASST1/2 top-rank + curated QA
    "hi_instruction_chat": 0.16,  # IndicAlign HI (verified non-toxic) + OASST
    "mr_instruction_chat": 0.14,  # IndicAlign MR (verified non-toxic) + MAYA curated
    "math_reasoning": 0.14,       # GSM8K train split only
    "coding_debugging": 0.12,     # MBPP train split only + code QA
    "tool_calling": 0.10,         # Glaive v2 / Hermes fn-calling + MAYA PermissionEngine schemas
    "safety_memory_maya": 0.10,   # MAYA owner identity, memory awareness & Level 0-4 safety refusals
}


OPEN_DATASET_CATALOG: List[OpenDatasetSpec] = [
    OpenDatasetSpec(
        dataset_id="fineweb",
        name="FineWeb (Filtered Subset)",
        maintainer="Hugging Face (HuggingFaceFW)",
        url="https://huggingface.co/datasets/HuggingFaceFW/fineweb",
        format="Parquet / Arrow",
        license="Open Data Commons Attribution License v1.0",
        spdx_id="ODC-By-1.0",
        attribution_requirement="Retain CommonCrawl & HuggingFaceFW ODC-By attribution notice in distributed data/manifests.",
        commercial_use_allowed=True,
        sharealike_obligation=False,
        synthetic_origin=False,
        languages=["en"],
        approximate_size="~15T tokens full (54.8 TB); MAYA uses ~300M-500M token sampled subset (~1-2 GB)",
        recommended_stage="pretrain",
        recommended_mixture_share=0.14,
        intended_usage="Broad English linguistic fluency & factual web prose (filtered subset).",
        quality_caveats="Web-crawled data requires aggressive PII, boilerplate, and benchmark deduplication; full corpus infeasible on free storage.",
        license_verified=True,
    ),
    OpenDatasetSpec(
        dataset_id="fineweb_2",
        name="FineWeb-2 (Indic HI/MR Subset)",
        maintainer="Hugging Face (HuggingFaceFW)",
        url="https://huggingface.co/datasets/HuggingFaceFW/fineweb-2",
        format="Parquet / Arrow",
        license="Open Data Commons Attribution License v1.0",
        spdx_id="ODC-By-1.0",
        attribution_requirement="Retain CommonCrawl & HuggingFaceFW ODC-By attribution notice.",
        commercial_use_allowed=True,
        sharealike_obligation=False,
        synthetic_origin=False,
        languages=["en", "hi", "mr"],
        approximate_size="~5B docs (~20 TB full across 1,800+ langs); sample HI/MR subsets (<500 MB)",
        recommended_stage="pretrain",
        recommended_mixture_share=0.08,
        intended_usage="Supplementary Marathi/Hindi web coverage alongside Sangraha.",
        quality_caveats="Variable Indic OCR/HTML cleanliness; inspect Devanagari script integrity and deduplicate against Sangraha.",
        license_verified=True,
    ),
    OpenDatasetSpec(
        dataset_id="smollm_corpus_edu",
        name="SmolLM-Corpus (fineweb-edu-dedup, python-edu, cosmopedia-v2)",
        maintainer="Hugging Face (HuggingFaceTB)",
        url="https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus",
        format="Parquet / Arrow",
        license="Open Data Commons Attribution License v1.0",
        spdx_id="ODC-By-1.0",
        attribution_requirement="Retain HuggingFaceTB SmolLM-Corpus ODC-By attribution.",
        commercial_use_allowed=True,
        sharealike_obligation=False,
        synthetic_origin=True,  # Note: cosmopedia-v2 is Mixtral-synthetic; fineweb-edu-dedup & python-edu are web/code
        languages=["en"],
        approximate_size="~470-673 GB full (~220B fineweb-edu + 28B cosmopedia-v2); stream ~300M token filtered slices",
        recommended_stage="pretrain",
        recommended_mixture_share=0.53,
        intended_usage="High-signal educational text (fineweb-edu-dedup), Python code understanding (python-edu), and capped <=10% Cosmopedia-v2 reasoning prose.",
        quality_caveats="cosmopedia-v2 is synthetic (Mixtral-8x7B-Instruct-v0.1); hard-cap synthetic share <=15% to prevent model collapse.",
        license_verified=True,
    ),
    OpenDatasetSpec(
        dataset_id="sangraha",
        name="Sangraha (Verified Hindi & Marathi Splits)",
        maintainer="AI4Bharat",
        url="https://huggingface.co/datasets/ai4bharat/sangraha",
        format="Parquet",
        license="Creative Commons Attribution 4.0 International",
        spdx_id="CC-BY-4.0",
        attribution_requirement="Cite/attribute AI4Bharat Sangraha under CC-BY-4.0.",
        commercial_use_allowed=True,
        sharealike_obligation=False,
        synthetic_origin=False,  # Select 'verified' human-authored split; avoid 'synthetic' split
        languages=["hi", "mr"],
        approximate_size="~251B tokens total across 22 Indic langs; sample ~120M HI + ~100M MR tokens from 'verified' split",
        recommended_stage="pretrain",
        recommended_mixture_share=0.25,
        intended_usage="Primary Hindi & Marathi pretraining and Devanagari-balanced BPE tokenizer training.",
        quality_caveats="Prefer 'verified' split over 'unverified'/'synthetic' splits to avoid noisy translation artifacts.",
        excluded_splits=["synthetic"],
        license_verified=True,
    ),
    OpenDatasetSpec(
        dataset_id="oasst2",
        name="OpenAssistant Conversations (OASST1 / OASST2)",
        maintainer="LAION / OpenAssistant Contributors",
        url="https://huggingface.co/datasets/OpenAssistant/oasst2",
        format="Parquet & JSONL (.jsonl.gz)",
        license="Apache License 2.0",
        spdx_id="Apache-2.0",
        attribution_requirement="Include Apache-2.0 license and NOTICE attribution where redistributed.",
        commercial_use_allowed=True,
        sharealike_obligation=False,
        synthetic_origin=False,
        languages=["en", "hi", "mr"],
        approximate_size="OASST1: 161,443 msgs (~40-50 MB compressed); OASST2: 100K-1M rows (several hundred MB)",
        recommended_stage="sft",
        recommended_mixture_share=0.24,
        intended_usage="Human-written multi-turn conversational SFT (select rank==0 assistant paths).",
        quality_caveats="English dominates; Hindi/Marathi rows are sparse (~<2%). Unfiltered trees include rejected/low-rank branches.",
        license_verified=True,
    ),
    OpenDatasetSpec(
        dataset_id="indic_align",
        name="IndicAlign (Hindi & Marathi SFT & Toxicity Safety)",
        maintainer="AI4Bharat",
        url="https://huggingface.co/datasets/ai4bharat/indic-align",
        format="Parquet / Arrow",
        license="Creative Commons Attribution 4.0 International",
        spdx_id="CC-BY-4.0",
        attribution_requirement="Attribute AI4Bharat IndicAlign under CC-BY-4.0 and review upstream split origins.",
        commercial_use_allowed=True,
        sharealike_obligation=False,
        synthetic_origin=True,
        languages=["en", "hi", "mr"],
        approximate_size="~74.7M-97.4M total rows across 14 langs; sample curated HI/MR non-translated/high-quality slices",
        recommended_stage="sft",
        recommended_mixture_share=0.30,
        intended_usage="Hindi and Marathi multi-turn instruction following (IndicAlign-Instruct) & toxicity refusal boundaries (IndicAlign-Toxic).",
        quality_caveats="Contains translated/synthetic subsets (e.g., Dolly_T); deduplicate against English originals and cap synthetic repetition.",
        excluded_splits=["Dolly_T"],  # Avoid upstream CC-BY-SA inheritance ambiguity
        license_verified=True,
    ),
    OpenDatasetSpec(
        dataset_id="dolly_15k",
        name="Databricks Dolly-15k",
        maintainer="Databricks, Inc.",
        url="https://huggingface.co/datasets/databricks/databricks-dolly-15k",
        format="JSONL / Parquet",
        license="Creative Commons Attribution-ShareAlike 3.0 Unported",
        spdx_id="CC-BY-SA-3.0",
        attribution_requirement="Retain Databricks copyright & Wikipedia CC-BY-SA-3.0 attribution notice.",
        commercial_use_allowed=True,
        sharealike_obligation=True,
        synthetic_origin=False,
        languages=["en"],
        approximate_size="15,011 rows (~13 MB)",
        recommended_stage="sft",
        recommended_mixture_share=0.0,  # Quarantined optional due to ShareAlike on dataset redistribution
        intended_usage="Human-written instruction following, summarization, brainstorming (quarantined if redistributing blended non-SA dataset bundles).",
        quality_caveats="CC-BY-SA-3.0 ShareAlike requires derivative redistributed datasets to share CC-BY-SA-3.0; keep isolated from Apache/MIT/ODC-By bundles unless accepted.",
        license_verified=True,
    ),
    OpenDatasetSpec(
        dataset_id="gsm8k",
        name="GSM8K (Grade School Math 8K — Train Split Only)",
        maintainer="OpenAI",
        url="https://huggingface.co/datasets/openai/gsm8k",
        format="Parquet",
        license="MIT License",
        spdx_id="MIT",
        attribution_requirement="Retain MIT copyright & permission notice.",
        commercial_use_allowed=True,
        sharealike_obligation=False,
        synthetic_origin=False,
        languages=["en"],
        approximate_size="8,792 rows total (7,473 train / 1,319 test; ~4 MB)",
        recommended_stage="sft",
        recommended_mixture_share=0.14,
        intended_usage="Multi-step arithmetic & word-problem chain-of-thought SFT (train split only; test split permanently held out).",
        quality_caveats="Single-language (English) and grade-school math domain only; strict contamination guard required on 1,319 test items.",
        excluded_splits=["test"],
        license_verified=True,
    ),
    OpenDatasetSpec(
        dataset_id="mbpp",
        name="MBPP (Mostly Basic Python Problems — Train Split Only)",
        maintainer="Google Research",
        url="https://huggingface.co/datasets/google-research-datasets/mbpp",
        format="Parquet",
        license="Creative Commons Attribution 4.0 International",
        spdx_id="CC-BY-4.0",
        attribution_requirement="Attribute Google Research MBPP under CC-BY-4.0.",
        commercial_use_allowed=True,
        sharealike_obligation=False,
        synthetic_origin=False,
        languages=["en"],
        approximate_size="~974-1,000 Python tasks (<2 MB)",
        recommended_stage="sft",
        recommended_mixture_share=0.12,
        intended_usage="Python function synthesis & test-verified programming SFT (exclude eval/test splits).",
        quality_caveats="Small task count (~374 train in sanitized split); combine with python-edu to prevent overfitting.",
        excluded_splits=["test", "prompt"],
        license_verified=True,
    ),
    OpenDatasetSpec(
        dataset_id="glaive_function_calling_v2",
        name="Glaive Function Calling v2",
        maintainer="Glaive AI",
        url="https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2",
        format="Parquet / JSON",
        license="Apache License 2.0",
        spdx_id="Apache-2.0",
        attribution_requirement="Include Apache-2.0 attribution.",
        commercial_use_allowed=True,
        sharealike_obligation=False,
        synthetic_origin=True,
        languages=["en"],
        approximate_size="~113,000 samples",
        recommended_stage="sft",
        recommended_mixture_share=0.06,
        intended_usage="JSON schema & function-call generation training mapped onto MAYA <|tool|>...<|/tool|> tokens.",
        quality_caveats="Synthetic tool signatures; schema-validate every tool JSON and avoid letting raw external tool names leak into MAYA without PermissionEngine mapping.",
        license_verified=True,
    ),
    OpenDatasetSpec(
        dataset_id="hermes_function_calling_v1",
        name="NousResearch Hermes Function Calling v1",
        maintainer="NousResearch",
        url="https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1",
        format="JSON / Parquet (ShareGPT format)",
        license="Apache License 2.0",
        spdx_id="Apache-2.0",
        attribution_requirement="Include Apache-2.0 attribution.",
        commercial_use_allowed=True,
        sharealike_obligation=False,
        synthetic_origin=True,
        languages=["en"],
        approximate_size="~12,000 samples",
        recommended_stage="sft",
        recommended_mixture_share=0.04,
        intended_usage="Multi-turn agentic structured tool calling & JSON-mode adherence.",
        quality_caveats="External model distilled data; strictly pair with MAYA-owned PermissionEngine refusal examples.",
        license_verified=True,
    ),
]


def get_dataset_manifest() -> List[Dict[str, Any]]:
    return [asdict(item) for item in OPEN_DATASET_CATALOG]


def build_machine_readable_manifest(dataset_version: str = "phase4-v1") -> Dict[str, Any]:
    return {
        "schema_version": "1.0",
        "dataset_version": dataset_version,
        "policy": {
            "budget_inr": 0,
            "aws_excluded": True,
            "auto_download_disabled": True,
            "sharealike_quarantined_datasets": ["dolly_15k"],
            "excluded_eval_splits_enforced": ["gsm8k:test", "mbpp:test", "mbpp:prompt"],
            "max_synthetic_ratio": 0.15,
        },
        "pretrain_mixture_targets": PRETRAIN_MIXTURE_TARGETS,
        "sft_mixture_targets": SFT_MIXTURE_TARGETS,
        "datasets": get_dataset_manifest(),
    }


def export_machine_readable_manifest(path: Path, dataset_version: str = "phase4-v1") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(build_machine_readable_manifest(dataset_version), indent=2, ensure_ascii=False)
    path.write_bytes((payload + "\n").encode("utf-8"))
    return path
