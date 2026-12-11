"""Isolated Wake-Word Detector Wrapper for MAYA.

Wraps the local Sherpa-ONNX keyword spotter for offline, low-CPU keyword detection
("MAYA", "HEY MAYA").

Key Architectural Invariants:
1. Isolated Component: Independent of MayaAssistant, AudioCapture, and production voice loop.
2. Safe Initialization: Construction does NOT load model weights or access hardware.
   Loading occurs only upon explicit `initialize()`.
3. Low CPU Footprint: Configured to 1 inference thread by default (num_threads=1).
4. Deterministic State & Reset: Stream reset after detection is explicit and deterministic.
5. Windows DLL Isolation: Resolves virtual environment ONNX Runtime DLL directory dynamically
   before importing sherpa_onnx to avoid Windows System32 collision.
6. Offline & Zero Download: Uses only pre-existing local model files; fails cleanly if files are missing.

Author: Senior Python Audio-Systems Engineer
Milestone: Milestone 3
"""

from dataclasses import dataclass
import logging
import os
from pathlib import Path
import sys
import threading
import time
from typing import Callable, Optional, Union
import numpy as np

logger = logging.getLogger("MAYA.WakeDetector")

# Default model directory path
DEFAULT_MODEL_DIR = (
    Path(__file__).resolve().parent.parent.parent
    / ".cache"
    / "models"
    / "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
)

DEFAULT_KEYWORDS_PATH = (
    Path(__file__).resolve().parent.parent.parent
    / ".cache"
    / "models"
    / "phase_6r2_diagnostics"
    / "keywords.txt"
)


def _ensure_onnx_dll_directory():
    """Ensures virtual environment ONNX Runtime DLL is preferred over System32 on Windows."""
    if sys.platform != "win32":
        return

    # Locate onnxruntime/capi in active venv or sys.path
    venv_site = Path(sys.prefix) / "Lib" / "site-packages" / "onnxruntime" / "capi"
    if venv_site.is_dir() and hasattr(os, "add_dll_directory"):
        try:
            os.add_dll_directory(str(venv_site))
            import ctypes
            dll_path = venv_site / "onnxruntime.dll"
            if dll_path.is_file():
                ctypes.CDLL(str(dll_path))
        except Exception as e:
            logger.debug(f"Note on DLL pre-load: {e}")


@dataclass(frozen=True)
class WakeDetectorConfig:
    """Configuration for Sherpa-ONNX keyword spotter."""
    model_dir: Path = DEFAULT_MODEL_DIR
    keywords_file: Path = DEFAULT_KEYWORDS_PATH
    sample_rate: int = 16000
    num_threads: int = 1
    keywords_score: float = 1.0
    keywords_threshold: float = 0.25
    use_int8: bool = False
    provider: str = "cpu"

    @classmethod
    def from_defaults(cls, **kwargs) -> "WakeDetectorConfig":
        """Creates config with default paths and optional overrides."""
        return cls(**kwargs)

    def validate_files(self):
        """Verifies that all required model assets exist on disk without downloading.

        Raises:
            FileNotFoundError: If any model file is missing.
        """
        if not self.model_dir.is_dir():
            raise FileNotFoundError(f"Model directory not found: {self.model_dir}")

        tokens = self.model_dir / "tokens.txt"
        if not tokens.is_file():
            raise FileNotFoundError(f"Missing tokens file: {tokens}")

        if self.use_int8:
            encoder = self.model_dir / "encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx"
            decoder = self.model_dir / "decoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx"
            joiner = self.model_dir / "joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx"
        else:
            encoder = self.model_dir / "encoder-epoch-12-avg-2-chunk-16-left-64.onnx"
            decoder = self.model_dir / "decoder-epoch-12-avg-2-chunk-16-left-64.onnx"
            joiner = self.model_dir / "joiner-epoch-12-avg-2-chunk-16-left-64.onnx"

        for p, name in ((encoder, "encoder"), (decoder, "decoder"), (joiner, "joiner")):
            if not p.is_file():
                raise FileNotFoundError(f"Missing ONNX model file for {name}: {p}")

        if not self.keywords_file.is_file():
            # Fall back to keywords.txt in model_dir if diag keywords file not present
            fallback = self.model_dir / "keywords.txt"
            if not fallback.is_file():
                raise FileNotFoundError(f"Keywords file not found: {self.keywords_file}")


@dataclass(frozen=True)
class WakeDetectionResult:
    """Structured result of processing an audio chunk through the spotter."""
    detected: bool
    keyword: str = ""
    timestamp: float = 0.0
    sample_count: int = 0


class WakeDetector:
    """Thread-safe, isolated wrapper for Sherpa-ONNX KeywordSpotter."""

    def __init__(
        self,
        config: Optional[WakeDetectorConfig] = None,
        spotter_factory: Optional[Callable[..., object]] = None,
    ):
        """Initializes wrapper configuration.

        IMPORTANT: Construction does NOT load the model or open hardware devices.
        Call `initialize()` explicitly to load model weights.

        Args:
            config: Optional configuration dataclass.
            spotter_factory: Optional factory callable for dependency injection in unit tests.
        """
        self.config = config or WakeDetectorConfig.from_defaults()
        self._spotter_factory = spotter_factory

        self._lock = threading.Lock()
        self._spotter: Optional[object] = None
        self._stream: Optional[object] = None
        self._is_initialized: bool = False
        self._total_samples_fed: int = 0
        self._detection_count: int = 0

    @property
    def is_initialized(self) -> bool:
        """Returns True if the underlying model is loaded and ready."""
        with self._lock:
            return self._is_initialized

    @property
    def configured_threads(self) -> int:
        """Returns the configured CPU inference thread count."""
        return self.config.num_threads

    @property
    def detection_count(self) -> int:
        """Returns the total number of keyword detection events."""
        with self._lock:
            return self._detection_count

    @property
    def total_samples_fed(self) -> int:
        """Returns the cumulative samples fed to the spotter."""
        with self._lock:
            return self._total_samples_fed

    def initialize(self):
        """Loads model weights and initializes the keyword spotter stream.

        Thread-safe and idempotent: if already initialized, does nothing.

        Raises:
            FileNotFoundError: If local model files are missing.
            ImportError: If sherpa_onnx is not installed.
            RuntimeError: If model instantiation fails.
        """
        with self._lock:
            if self._is_initialized:
                return

            if self._spotter_factory is not None:
                # Use injected factory for unit tests
                self._spotter = self._spotter_factory(self.config)
                if hasattr(self._spotter, "create_stream"):
                    self._stream = self._spotter.create_stream()
                self._is_initialized = True
                logger.info("WakeDetector initialized using custom spotter factory.")
                return

            # 1. Validate local model files exist without downloading
            self.config.validate_files()

            # 2. Ensure DLL isolation before importing sherpa_onnx on Windows
            _ensure_onnx_dll_directory()

            try:
                import sherpa_onnx
            except ImportError as e:
                raise ImportError(
                    f"sherpa_onnx is not installed in the environment: {e}"
                ) from e

            # 3. Determine model paths
            tokens = str(self.config.model_dir / "tokens.txt")
            if self.config.use_int8:
                encoder = str(self.config.model_dir / "encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx")
                decoder = str(self.config.model_dir / "decoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx")
                joiner = str(self.config.model_dir / "joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx")
            else:
                encoder = str(self.config.model_dir / "encoder-epoch-12-avg-2-chunk-16-left-64.onnx")
                decoder = str(self.config.model_dir / "decoder-epoch-12-avg-2-chunk-16-left-64.onnx")
                joiner = str(self.config.model_dir / "joiner-epoch-12-avg-2-chunk-16-left-64.onnx")

            kw_file = self.config.keywords_file
            if not kw_file.is_file():
                kw_file = self.config.model_dir / "keywords.txt"

            # 4. Instantiate KeywordSpotter
            try:
                self._spotter = sherpa_onnx.KeywordSpotter(
                    tokens=tokens,
                    encoder=encoder,
                    decoder=decoder,
                    joiner=joiner,
                    keywords_file=str(kw_file),
                    num_threads=self.config.num_threads,
                    keywords_score=self.config.keywords_score,
                    keywords_threshold=self.config.keywords_threshold,
                    provider=self.config.provider,
                )
                self._stream = self._spotter.create_stream()
                self._is_initialized = True
                logger.info(
                    f"Sherpa-ONNX KeywordSpotter initialized successfully "
                    f"(num_threads={self.config.num_threads}, provider='{self.config.provider}')."
                )
            except Exception as e:
                self._spotter = None
                self._stream = None
                self._is_initialized = False
                raise RuntimeError(f"Failed to instantiate Sherpa-ONNX KeywordSpotter: {e}") from e

    def process_samples(self, samples: Union[np.ndarray, list, tuple]) -> WakeDetectionResult:
        """Feeds audio samples into the spotter and checks for keyword detection.

        Args:
            samples: 1D NumPy array of float32 samples at 16,000 Hz (or 2D single-column (N, 1)).

        Returns:
            WakeDetectionResult containing detection boolean, keyword, and metadata.

        Raises:
            RuntimeError: If called before `initialize()`.
            ValueError: If samples are empty or invalid shape/dtype.
        """
        if not self._is_initialized:
            raise RuntimeError("WakeDetector is not initialized. Call initialize() before processing samples.")

        # Input validation
        if not isinstance(samples, np.ndarray):
            try:
                samples = np.asarray(samples, dtype=np.float32)
            except Exception as e:
                raise ValueError(f"Cannot convert samples to NumPy array: {e}") from e

        if samples.size == 0:
            raise ValueError("Cannot process empty sample array.")

        if samples.ndim == 1:
            data = samples
        elif samples.ndim == 2 and samples.shape[1] == 1:
            data = samples[:, 0]
        else:
            raise ValueError(f"Expected mono 1D or (N, 1) array, got shape: {samples.shape}")

        if data.dtype != np.float32:
            data = data.astype(np.float32)

        num_samples = len(data)
        detected_keyword = ""

        with self._lock:
            self._total_samples_fed += num_samples

            try:
                # 1. Feed waveform to stream
                self._stream.accept_waveform(self.config.sample_rate, data)

                # 2. Run decoding while spotter is ready
                while self._spotter.is_ready(self._stream):
                    self._spotter.decode_stream(self._stream)
                    result = self._spotter.get_result(self._stream)
                    if result:
                        detected_keyword = result.strip()
                        self._detection_count += 1
                        logger.info(f"Keyword detected: '{detected_keyword}'")
                        # Reset stream immediately upon detection to prevent duplicate firing
                        self._spotter.reset_stream(self._stream)
                        break

            except Exception as e:
                logger.error(f"Error during keyword spotter inference: {e}")
                raise RuntimeError(f"Keyword spotter inference exception: {e}") from e

            now = time.time()
            if detected_keyword:
                return WakeDetectionResult(
                    detected=True,
                    keyword=detected_keyword,
                    timestamp=now,
                    sample_count=num_samples,
                )
            return WakeDetectionResult(
                detected=False,
                keyword="",
                timestamp=now,
                sample_count=num_samples,
            )

    def reset(self):
        """Resets the spotter stream state deterministically.

        Idempotent and thread-safe.
        """
        with self._lock:
            if self._is_initialized and self._spotter is not None and self._stream is not None:
                try:
                    self._spotter.reset_stream(self._stream)
                    logger.debug("WakeDetector stream reset.")
                except Exception as e:
                    logger.warning(f"Exception during stream reset: {e}")

    def close(self):
        """Releases owned spotter and stream handles idempotently."""
        with self._lock:
            self._stream = None
            self._spotter = None
            self._is_initialized = False
            logger.info("WakeDetector closed.")
