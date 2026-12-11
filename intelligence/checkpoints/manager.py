"""MAYA Model Versioning, Integrity Checksums, Resume Helpers & Checkpoint Manager."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

from intelligence.model.config import MayaModelConfig
from intelligence.model.transformer import MayaTransformerLM
from intelligence.tokenizer.bpe import MayaBPETokenizer


VALID_CAPABILITY_STATUSES = (
    "untrained",
    "micro_baseline_cpu",
    "gpu_trained",
    "verified_release",
)


@dataclass
class CheckpointManifest:
    version: str
    preset_name: str
    capability_status: str
    parameter_count: int
    vocab_size: int
    weights_sha256: str
    tokenizer_sha256: str
    parent_version: Optional[str] = None
    training_metrics: Dict[str, Any] = field(default_factory=dict)
    eval_metrics: Dict[str, Any] = field(default_factory=dict)
    notes: str = ""
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class CheckpointManager:
    """Versioned checkpoint registry with SHA-256 verification and lineage tracking."""

    def __init__(self, root_dir: Path):
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def checkpoint_dir(self, version: str) -> Path:
        return self.root_dir / version

    def save_checkpoint(
        self,
        version: str,
        model: MayaTransformerLM,
        tokenizer: MayaBPETokenizer,
        capability_status: str = "micro_baseline_cpu",
        parent_version: Optional[str] = None,
        training_metrics: Optional[Dict[str, Any]] = None,
        eval_metrics: Optional[Dict[str, Any]] = None,
        notes: str = "",
        training_config: Optional[Dict[str, Any]] = None,
    ) -> CheckpointManifest:
        if capability_status not in VALID_CAPABILITY_STATUSES:
            raise ValueError(f"Invalid capability_status '{capability_status}'.")

        cdir = self.checkpoint_dir(version)
        cdir.mkdir(parents=True, exist_ok=True)

        weights_path = cdir / "weights.npz"
        np.savez(weights_path, **model.params)
        weights_sha = _sha256_file(weights_path)

        tok_path = cdir / "tokenizer.json"
        tok_sha = tokenizer.save(tok_path)

        cfg_path = cdir / "config.json"
        cfg_path.write_bytes(json.dumps(model.config.to_dict(), indent=2).encode("utf-8"))

        if training_config is not None:
            (cdir / "training_config.json").write_bytes(json.dumps(training_config, indent=2).encode("utf-8"))

        manifest = CheckpointManifest(
            version=version,
            preset_name=model.config.preset_name,
            capability_status=capability_status,
            parameter_count=model.parameter_count(),
            vocab_size=tokenizer.vocab_size,
            weights_sha256=weights_sha,
            tokenizer_sha256=tok_sha,
            parent_version=parent_version,
            training_metrics=training_metrics or {},
            eval_metrics=eval_metrics or {},
            notes=notes,
        )
        manifest_path = cdir / "manifest.json"
        manifest_path.write_bytes(json.dumps(asdict(manifest), indent=2).encode("utf-8"))
        return manifest

    def save_from_numpy_dict(
        self,
        version: str,
        config: MayaModelConfig,
        params: Dict[str, np.ndarray],
        tokenizer: MayaBPETokenizer,
        capability_status: str = "gpu_trained",
        parent_version: Optional[str] = None,
        training_metrics: Optional[Dict[str, Any]] = None,
        eval_metrics: Optional[Dict[str, Any]] = None,
        notes: str = "",
    ) -> CheckpointManifest:
        """Import GPU-exported NumPy parameter dictionary directly into a verified MAYA checkpoint."""
        model = MayaTransformerLM(config)
        for k in model.params:
            if k not in params:
                raise ValueError(f"Missing weight '{k}' in exported NumPy parameters.")
            model.params[k] = params[k].astype(np.float32)
        return self.save_checkpoint(
            version=version,
            model=model,
            tokenizer=tokenizer,
            capability_status=capability_status,
            parent_version=parent_version,
            training_metrics=training_metrics,
            eval_metrics=eval_metrics,
            notes=notes,
        )

    def list_checkpoints(self) -> List[CheckpointManifest]:
        out: List[CheckpointManifest] = []
        if not self.root_dir.exists():
            return out
        for child in sorted(self.root_dir.iterdir()):
            mpath = child / "manifest.json"
            if child.is_dir() and mpath.is_file():
                data = json.loads(mpath.read_text(encoding="utf-8"))
                out.append(CheckpointManifest(**data))
        return out

    def verify_integrity(self, version: str) -> bool:
        cdir = self.checkpoint_dir(version)
        mpath = cdir / "manifest.json"
        wpath = cdir / "weights.npz"
        tpath = cdir / "tokenizer.json"
        if not (mpath.is_file() and wpath.is_file() and tpath.is_file()):
            return False
        manifest = CheckpointManifest(**json.loads(mpath.read_text(encoding="utf-8")))
        return (
            _sha256_file(wpath) == manifest.weights_sha256
            and _sha256_file(tpath) == manifest.tokenizer_sha256
        )

    def load_checkpoint(
        self,
        version: str,
        verify_hash: bool = True,
    ) -> tuple[MayaTransformerLM, MayaBPETokenizer, CheckpointManifest]:
        cdir = self.checkpoint_dir(version)
        if not (cdir / "manifest.json").is_file():
            raise FileNotFoundError(f"Checkpoint '{version}' not found in {self.root_dir}")
        if verify_hash and not self.verify_integrity(version):
            raise ValueError(f"Checkpoint '{version}' failed SHA-256 integrity verification.")

        manifest = CheckpointManifest(**json.loads((cdir / "manifest.json").read_text(encoding="utf-8")))
        cfg = MayaModelConfig.from_dict(json.loads((cdir / "config.json").read_text(encoding="utf-8")))
        tokenizer = MayaBPETokenizer.load(cdir / "tokenizer.json")
        model = MayaTransformerLM(cfg)
        with np.load(cdir / "weights.npz") as npz:
            for k in model.params:
                if k not in npz:
                    raise ValueError(f"Missing weight tensor '{k}' in checkpoint '{version}'.")
                model.params[k] = npz[k].astype(np.float32)
        return model, tokenizer, manifest
