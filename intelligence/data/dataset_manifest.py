"""Manifest of Verified Openly Licensed External Datasets for Future GPU Training.

MAYA does NOT automatically download large datasets without explicit owner approval.
Unverified or restrictive licenses are never treated as permission to train.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List


@dataclass(frozen=True)
class OpenDatasetSpec:
    name: str
    maintainer: str
    url: str
    license: str
    languages: List[str]
    approximate_size: str
    intended_usage: str
    license_verified: bool
    approval_required_before_download: bool = True


OPEN_DATASET_CATALOG: List[OpenDatasetSpec] = [
    OpenDatasetSpec(
        name="FineWeb / FineWeb-2 (subset)",
        maintainer="Hugging Face",
        url="https://huggingface.co/datasets/HuggingFaceFW/fineweb-2",
        license="ODC-By",
        languages=["en", "hi", "mr"],
        approximate_size="Multi-TB full; 100M-1B token filtered subsets",
        intended_usage="Base causal language model pretraining (English, Hindi, Marathi)",
        license_verified=True,
    ),
    OpenDatasetSpec(
        name="Sangraha",
        maintainer="AI4Bharat",
        url="https://huggingface.co/datasets/ai4bharat/sangraha",
        license="CC-BY-4.0",
        languages=["hi", "mr"],
        approximate_size="251B tokens across Indic languages (select verified HI/MR shards)",
        intended_usage="Indic (Hindi & Marathi) pretraining & tokenizer training",
        license_verified=True,
    ),
    OpenDatasetSpec(
        name="OpenAssistant (OASST1 / OASST2)",
        maintainer="LAION / OpenAssistant",
        url="https://huggingface.co/datasets/OpenAssistant/oasst2",
        license="Apache-2.0",
        languages=["en", "hi", "mr"],
        approximate_size="~135K messages (~60 MB)",
        intended_usage="Multi-turn conversational assistant SFT",
        license_verified=True,
    ),
    OpenDatasetSpec(
        name="Databricks Dolly-15k",
        maintainer="Databricks",
        url="https://huggingface.co/datasets/databricks/databricks-dolly-15k",
        license="CC-BY-SA-3.0",
        languages=["en"],
        approximate_size="15,011 examples (~13 MB)",
        intended_usage="Instruction following, QA, summarization (note ShareAlike obligation if redistributed)",
        license_verified=True,
    ),
    OpenDatasetSpec(
        name="GSM8K",
        maintainer="OpenAI (open benchmark/train)",
        url="https://huggingface.co/datasets/openai/gsm8k",
        license="MIT",
        languages=["en"],
        approximate_size="8,792 grade-school math word problems (~4 MB)",
        intended_usage="Step-by-step mathematical reasoning SFT & held-out math eval",
        license_verified=True,
    ),
    OpenDatasetSpec(
        name="MBPP (Sanitized)",
        maintainer="Google Research",
        url="https://huggingface.co/datasets/google-research-datasets/mbpp",
        license="CC-BY-4.0",
        languages=["en"],
        approximate_size="~974 Python programming tasks (~1 MB)",
        intended_usage="Python coding SFT & execution-verified eval",
        license_verified=True,
    ),
]


def get_dataset_manifest() -> List[Dict[str, object]]:
    return [asdict(item) for item in OPEN_DATASET_CATALOG]
