"""Multilingual STT Benchmark for MAYA using faster-whisper on CPU.

Benchmarks:
1. Model loading time (from local cache on Drive D:).
2. Transcription accuracy, speed, and language detection across:
   - English (Synthesized via Windows SAPI Zira)
   - Hindi (Native human speech from Wikimedia Commons / Lingua Libre)
   - Marathi (Native human speech from Wikimedia Commons / Lingua Libre)
3. Evaluates both Auto-Language Detection and Language-Guided modes.
4. Local-only verification: all audio processing occurs strictly in-memory on CPU.
"""

from pathlib import Path
import sys
import time

# Ensure UTF-8 output on Windows console
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.stt.whisper_engine import WhisperEngine

SAMPLES_DIR = Path(__file__).resolve().parent / "samples"

TEST_CASES = [
    {
        "lang_name": "English",
        "file": SAMPLES_DIR / "en_sample_sapi.wav",
        "ground_truth": "Hello Maya, can you help me plan my day today?",
        "source": "SYNTHESIZED (Windows SAPI Zira Desktop)",
        "expected_lang": "en",
        "initial_prompt": None,
    },
    {
        "lang_name": "Hindi",
        "file": SAMPLES_DIR / "hi_sample_native.wav",
        "ground_truth": "पानी (pānī / water)",
        "source": "NATIVE HUMAN (Wikimedia Commons / Lingua Libre: AryamanA)",
        "expected_lang": "hi",
        "initial_prompt": "हिन्दी",
    },
    {
        "lang_name": "Marathi",
        "file": SAMPLES_DIR / "mr_sample_native.wav",
        "ground_truth": "रायगड (Rāyagaḍ / Raigad)",
        "source": "NATIVE HUMAN (Wikimedia Commons / Lingua Libre: SangeetaRH)",
        "expected_lang": "mr",
        "initial_prompt": "मराठी",
    },
]


def run_benchmark():
    print("=" * 80)
    print("MAYA LOCAL STT BENCHMARK — faster-whisper (small, int8, CPU)")
    print("=" * 80)

    # 1. Initialize Engine
    print("\n[1/3] Initializing WhisperEngine (CPU, int8, 4 threads)...")
    engine = WhisperEngine()
    print(f"Model configured: {engine.model_size} | Compute: {engine.compute_type} | Threads: {engine.cpu_threads}")
    print(f"Download root:    {engine.download_root}")

    # 2. Measure Model Load Time
    print("\n[2/3] Loading model from local cache...")
    load_time = engine.load_model()
    print(f">> Model loaded in: {load_time:.2f} seconds")

    storage_info = engine.get_model_storage_info()
    print(f">> Model Storage on Drive D: {storage_info['total_size_mb']} MB across {storage_info['file_count']} files")

    # 3. Benchmark Multilingual Transcriptions
    print("\n[3/3] Running Multilingual Transcription Tests...")
    results_auto = []
    results_guided = []

    for idx, tc in enumerate(TEST_CASES, 1):
        file_path = tc["file"]
        print("-" * 80)
        print(f"Test #{idx}: {tc['lang_name']}")
        print(f"Source:       {tc['source']}")
        print(f"Audio File:   {file_path.name} ({file_path.stat().st_size} bytes)")
        print(f"Ground Truth: {tc['ground_truth']}")

        if not file_path.exists():
            print(f"ERROR: Audio file not found: {file_path}")
            continue

        # Mode A: Automatic Language Identification
        res_auto = engine.transcribe(
            audio=file_path,
            language=None,
            beam_size=5,
            initial_prompt=tc["initial_prompt"],
        )

        # Mode B: Explicit Language Guided Mode
        res_guided = engine.transcribe(
            audio=file_path,
            language=tc["expected_lang"],
            beam_size=5,
            initial_prompt=tc["initial_prompt"],
        )

        match_status = "MATCH" if res_auto.language == tc["expected_lang"] else f"DETECTED '{res_auto.language}'"

        print(f"  [Auto Mode]   Lang: {res_auto.language:<2} ({res_auto.language_probability:5.1%}) | Text: \"{res_auto.text}\" | RTF: {res_auto.real_time_factor:.2f}x | {match_status}")
        print(f"  [Guided Mode] Lang: {res_guided.language:<2} (Forced) | Text: \"{res_guided.text}\" | RTF: {res_guided.real_time_factor:.2f}x")

        results_auto.append({
            "lang": tc["lang_name"],
            "expected_lang": tc["expected_lang"],
            "detected_lang": res_auto.language,
            "lang_prob": res_auto.language_probability,
            "duration": res_auto.duration_seconds,
            "infer_time": res_auto.inference_time_seconds,
            "rtf": res_auto.real_time_factor,
            "transcribed": res_auto.text,
            "ground_truth": tc["ground_truth"],
        })

        results_guided.append({
            "lang": tc["lang_name"],
            "guided_lang": tc["expected_lang"],
            "transcribed": res_guided.text,
            "duration": res_guided.duration_seconds,
            "infer_time": res_guided.inference_time_seconds,
            "rtf": res_guided.real_time_factor,
        })

    # Summary Table
    print("\n" + "=" * 80)
    print("BENCHMARK COMPARISON TABLE (AUTO vs GUIDED)")
    print("=" * 80)
    print(f"{'Language':<10} | {'Duration':<8} | {'Auto Det':<8} | {'Auto Text':<22} | {'Guided Text':<18} | {'RTF (Auto)'}")
    print("-" * 80)
    for a, g in zip(results_auto, results_guided):
        print(
            f"{a['lang']:<10} | {a['duration']:<7.2f}s | {a['detected_lang']} ({a['lang_prob']:<4.0%}) | "
            f"\"{a['transcribed']}\":<20 | \"{g['transcribed']}\":<16 | {a['rtf']:<5.2f}x"
        )
    print("=" * 80)


if __name__ == "__main__":
    run_benchmark()
