"""MAYA Offline Text-to-Speech Engines.

Providers:
1. PiperTTSEngine: High-performance local neural TTS using ONNX Runtime.
   - English: `en_US-lessac-medium`
   - Hindi: `hi_IN-priyamvada-medium`
2. WindowsTTSEngine: Native Windows SAPI5 / OneCore voice provider via pyttsx3.
   - Used for OS-installed voices and graceful fallback.
"""

from pathlib import Path
import time
from typing import Optional
import numpy as np

try:
    import piper
except ImportError:
    piper = None

try:
    import pyttsx3
except ImportError:
    pyttsx3 = None

from config.settings import PIPER_CACHE_DIR, PIPER_VOICE_EN, PIPER_VOICE_HI
from src.tts.base import BaseTTS, TTSResult


class PiperTTSEngine(BaseTTS):
    """Local Piper ONNX neural voice engine for English and Hindi."""

    VOICE_MODELS = {
        "en": PIPER_VOICE_EN,
        "hi": PIPER_VOICE_HI,
    }

    def __init__(self, cache_dir: Optional[Path] = None):
        self.cache_dir = Path(cache_dir) if cache_dir is not None else PIPER_CACHE_DIR
        self._loaded_voices: dict[str, piper.PiperVoice] = {}

    def _get_model_path(self, language: str) -> Optional[Path]:
        """Resolves local path for the given language model."""
        model_name = self.VOICE_MODELS.get(language)
        if not model_name:
            return None
        # Check if already has .onnx extension or append it
        fname = model_name if model_name.endswith(".onnx") else f"{model_name}.onnx"
        model_path = self.cache_dir / fname
        if model_path.exists():
            return model_path
        return None

    def is_available(self, language: str = "en") -> bool:
        """Checks if piper is installed and the requested model is downloaded."""
        if piper is None:
            return False
        model_path = self._get_model_path(language)
        return model_path is not None and model_path.exists()

    def supported_languages(self) -> list[str]:
        """Returns the list of languages with downloaded models available."""
        return [lang for lang in self.VOICE_MODELS if self.is_available(lang)]

    def _load_voice(self, language: str) -> piper.PiperVoice:
        """Loads and caches the PiperVoice instance."""
        if language in self._loaded_voices:
            return self._loaded_voices[language]

        model_path = self._get_model_path(language)
        if not model_path:
            raise FileNotFoundError(f"Piper model for language '{language}' not found in {self.cache_dir}")

        voice = piper.PiperVoice.load(model_path)
        self._loaded_voices[language] = voice
        return voice

    def synthesize(self, text: str, language: str = "en") -> TTSResult:
        """Synthesizes text using Piper neural voice."""
        if not self.is_available(language):
            return TTSResult(
                audio_data=np.array([], dtype=np.int16),
                sample_rate=22050,
                duration_seconds=0.0,
                inference_time_seconds=0.0,
                real_time_factor=0.0,
                provider="piper",
                voice_id=self.VOICE_MODELS.get(language, "unknown"),
                language=language,
                success=False,
                error_message=f"Piper voice model for '{language}' is not available locally.",
            )

        start_time = time.perf_counter()
        try:
            voice = self._load_voice(language)
            chunks = list(voice.synthesize(text))
            if not chunks:
                return TTSResult(
                    audio_data=np.array([], dtype=np.int16),
                    sample_rate=voice.config.sample_rate,
                    duration_seconds=0.0,
                    inference_time_seconds=time.perf_counter() - start_time,
                    real_time_factor=0.0,
                    provider="piper",
                    voice_id=self.VOICE_MODELS.get(language, "piper"),
                    language=language,
                    success=False,
                    error_message="Synthesis produced empty audio stream.",
                )

            # Concatenate int16 audio arrays
            audio_array = np.concatenate([c.audio_int16_array for c in chunks])
            sample_rate = voice.config.sample_rate
            duration = len(audio_array) / sample_rate
            infer_time = time.perf_counter() - start_time
            rtf = infer_time / duration if duration > 0 else 0.0

            return TTSResult(
                audio_data=audio_array,
                sample_rate=sample_rate,
                duration_seconds=duration,
                inference_time_seconds=infer_time,
                real_time_factor=rtf,
                provider="piper",
                voice_id=self.VOICE_MODELS.get(language, "piper"),
                language=language,
                success=True,
            )
        except Exception as e:
            return TTSResult(
                audio_data=np.array([], dtype=np.int16),
                sample_rate=22050,
                duration_seconds=0.0,
                inference_time_seconds=time.perf_counter() - start_time,
                real_time_factor=0.0,
                provider="piper",
                voice_id=self.VOICE_MODELS.get(language, "piper"),
                language=language,
                success=False,
                error_message=f"Piper synthesis error: {str(e)}",
            )


class WindowsTTSEngine(BaseTTS):
    """Native Windows SAPI5 voice engine via pyttsx3."""

    def __init__(self):
        self._installed_voices = self._discover_voices()

    def _discover_voices(self) -> dict[str, list[dict]]:
        """Discovers installed SAPI5 voices grouped by language code."""
        if pyttsx3 is None:
            return {}
        try:
            engine = pyttsx3.init()
            voices = engine.getProperty("voices")
            lang_map: dict[str, list[dict]] = {}
            for v in voices:
                v_langs = [l.lower() for l in v.languages] if hasattr(v, "languages") and v.languages else []
                # Fallback check on voice id / name
                name_lower = v.name.lower()
                id_lower = v.id.lower()

                assigned_lang = "en"
                if "hindi" in name_lower or "hi_in" in id_lower or "kalpana" in name_lower:
                    assigned_lang = "hi"
                elif "marathi" in name_lower or "mr_in" in id_lower or "aarohi" in name_lower:
                    assigned_lang = "mr"
                elif any("en" in l for l in v_langs) or "english" in name_lower or "zira" in name_lower or "david" in name_lower:
                    assigned_lang = "en"

                lang_map.setdefault(assigned_lang, []).append({
                    "id": v.id,
                    "name": v.name,
                    "gender": getattr(v, "gender", None),
                })
            engine.stop()
            return lang_map
        except Exception:
            return {}

    def get_installed_voice_summary(self) -> dict[str, list[str]]:
        """Returns readable summary of installed voices per language."""
        return {
            lang: [v["name"] for v in voice_list]
            for lang, voice_list in self._installed_voices.items()
        }

    def is_available(self, language: str = "en") -> bool:
        """Checks if a voice is installed for the requested language."""
        return language in self._installed_voices and len(self._installed_voices[language]) > 0

    def supported_languages(self) -> list[str]:
        """Returns languages for which a Windows voice is installed."""
        return list(self._installed_voices.keys())

    def synthesize(self, text: str, language: str = "en") -> TTSResult:
        """Synthesizes text using the best installed Windows voice for the language."""
        if not self.is_available(language):
            return TTSResult(
                audio_data=np.array([], dtype=np.int16),
                sample_rate=22050,
                duration_seconds=0.0,
                inference_time_seconds=0.0,
                real_time_factor=0.0,
                provider="windows_sapi",
                voice_id="none",
                language=language,
                success=False,
                error_message=f"No native Windows voice installed for language '{language}'. Available languages: {self.supported_languages()}",
            )

        start_time = time.perf_counter()
        import tempfile
        import scipy.io.wavfile as wavfile

        temp_wav = Path(tempfile.gettempdir()) / f"maya_sapi_{int(time.time() * 1000)}.wav"

        try:
            engine = pyttsx3.init()
            # Select target voice (prefer female voice e.g. Zira / Aarohi / Kalpana)
            candidate_voices = self._installed_voices[language]
            selected_voice = candidate_voices[0]["id"]
            for v in candidate_voices:
                if any(k in v["name"].lower() for k in ("zira", "aarohi", "kalpana", "female")):
                    selected_voice = v["id"]
                    break

            engine.setProperty("voice", selected_voice)
            engine.save_to_file(text, str(temp_wav))
            engine.runAndWait()

            if not temp_wav.exists() or temp_wav.stat().st_size == 0:
                raise RuntimeError("pyttsx3 save_to_file did not produce audio output.")

            sample_rate, audio_data = wavfile.read(str(temp_wav))
            # Convert to 16-bit mono PCM if needed
            if audio_data.ndim > 1:
                audio_data = audio_data[:, 0]
            if audio_data.dtype != np.int16:
                audio_data = (np.clip(audio_data, -1.0, 1.0) * 32767).astype(np.int16)

            duration = len(audio_data) / sample_rate
            infer_time = time.perf_counter() - start_time
            rtf = infer_time / duration if duration > 0 else 0.0

            return TTSResult(
                audio_data=audio_data,
                sample_rate=sample_rate,
                duration_seconds=duration,
                inference_time_seconds=infer_time,
                real_time_factor=rtf,
                provider="windows_sapi",
                voice_id=selected_voice,
                language=language,
                success=True,
            )
        except Exception as e:
            return TTSResult(
                audio_data=np.array([], dtype=np.int16),
                sample_rate=22050,
                duration_seconds=0.0,
                inference_time_seconds=time.perf_counter() - start_time,
                real_time_factor=0.0,
                provider="windows_sapi",
                voice_id="error",
                language=language,
                success=False,
                error_message=f"Windows SAPI error: {str(e)}",
            )
        finally:
            if temp_wav.exists():
                try:
                    temp_wav.unlink()
                except Exception:
                    pass
