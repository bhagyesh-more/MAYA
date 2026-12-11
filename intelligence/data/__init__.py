"""MAYA Dataset Pipeline, Adapters, Manifest & Preparation Package."""

from intelligence.data.adapters import (
    adapt_gsm8k_row,
    adapt_instruction_pair,
    adapt_mbpp_row,
    adapt_pretraining_document,
    adapt_records,
    adapt_sharegpt_conversation,
    ingest_jsonl_with_adapter,
)
from intelligence.data.corpus_builder import (
    build_maya_heldout_benchmark,
    build_maya_phase3_corpus,
)
from intelligence.data.dataset_manifest import (
    OPEN_DATASET_CATALOG,
    PRETRAIN_MIXTURE_TARGETS,
    SFT_MIXTURE_TARGETS,
    OpenDatasetSpec,
    build_machine_readable_manifest,
    export_machine_readable_manifest,
    get_dataset_manifest,
)
from intelligence.data.pipeline import (
    ConversationTurn,
    DatasetPipeline,
    DatasetReport,
    MayaExample,
    MixtureBalancer,
    NearDuplicateDetector,
    build_maya_bootstrap_corpus,
    detect_language,
    normalize_text,
    score_example_quality,
    scrub_pii_and_secrets,
)

__all__ = [
    "ConversationTurn",
    "DatasetPipeline",
    "DatasetReport",
    "MayaExample",
    "MixtureBalancer",
    "NearDuplicateDetector",
    "OPEN_DATASET_CATALOG",
    "OpenDatasetSpec",
    "PRETRAIN_MIXTURE_TARGETS",
    "SFT_MIXTURE_TARGETS",
    "adapt_gsm8k_row",
    "adapt_instruction_pair",
    "adapt_mbpp_row",
    "adapt_pretraining_document",
    "adapt_records",
    "adapt_sharegpt_conversation",
    "build_machine_readable_manifest",
    "build_maya_bootstrap_corpus",
    "build_maya_heldout_benchmark",
    "build_maya_phase3_corpus",
    "detect_language",
    "export_machine_readable_manifest",
    "get_dataset_manifest",
    "ingest_jsonl_with_adapter",
    "normalize_text",
    "score_example_quality",
    "scrub_pii_and_secrets",
]
