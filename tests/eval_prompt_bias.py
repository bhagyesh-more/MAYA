"""MAYA Controlled Whisper Prompt-Biasing Evaluation Procedure.

Compares:
1. Baseline: Whisper transcription with automatic language detection and NO initial prompt (initial_prompt=None, language=None).
2. Prompt-Biased: Whisper transcription with automatic language detection and conservative prompt:
   "MAYA personal assistant. English, हिन्दी, मराठी." (initial_prompt=DEFAULT_INITIAL_PROMPT, language=None).

Evaluates across local WAV fixtures:
- English (tests/samples/en_sample_sapi.wav)
- Hindi (tests/samples/hi_sample_native.wav)
- Marathi (tests/samples/mr_sample_native.wav)

Metrics compared:
- Transcribed text (character-level and script accuracy)
- Detected language (ISO 639-1 code)
- Detected language confidence probability
- English regression risk (checking if prompt degrades English or adds hallucinated tokens)
- Hindi/Marathi recognition performance
- Inference time & Real-Time Factor (RTF)

NOTE: This script loads the Whisper model and runs CPU inference.
Do NOT run this during phases restricted to offline mocks.
Execute only after separate approval via:
    .\\venv\\Scripts\\python.exe tests/eval_prompt_bias.py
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

from src.stt.whisper_engine import DEFAULT_INITIAL_PROMPT, WhisperEngine

SAMPLES_DIR = Path(__file__).resolve().parent / "samples"

BENCHMARK_CASES = [
    {
        "lang_name": "English",
        "file": SAMPLES_DIR / "en_sample_sapi.wav",
        "ground_truth": "Hello Maya, can you help me plan my day today?",
        "expected_lang": "en",
        "source": "SYNTHESIZED (Windows SAPI Zira Desktop)",
    },
    {
        "lang_name": "Hindi",
        "file": SAMPLES_DIR / "hi_sample_native.wav",
        "ground_truth": "पानी (pānī / water)",
        "expected_lang": "hi",
        "source": "NATIVE HUMAN (Wikimedia Commons / Lingua Libre: AryamanA)",
    },
    {
        "lang_name": "Marathi",
        "file": SAMPLES_DIR / "mr_sample_native.wav",
        "ground_truth": "रायगड (Rāyagaḍ / Raigad)",
        "expected_lang": "mr",
        "source": "NATIVE HUMAN (Wikimedia Commons / Lingua Libre: SangeetaRH)",
    },
]


def run_prompt_bias_comparison():
    print("=" * 90)
    print("MAYA CONTROLLED WHISPER PROMPT-BIASING EVALUATION (OFFLINE)")
    print(f"Test Prompt: \"{DEFAULT_INITIAL_PROMPT}\"")
    print("=" * 90)

    # 1. Initialize Engine with strict local_files_only
    print("\n[1/3] Initializing WhisperEngine (CPU int8, local_files_only=True)...")
    engine = WhisperEngine(local_files_only=True)
    print(f"Model:        {engine.model_size} | Device: {engine.device} | Compute: {engine.compute_type}")
    print(f"Download root:{engine.download_root}")

    # Check cached model files on Drive D: before attempting load
    storage_info = engine.get_model_storage_info()
    print(f"Cache status: {storage_info['total_size_mb']} MB across {storage_info['file_count']} files in {storage_info['download_root']}")

    if storage_info["file_count"] == 0:
        print("ERROR: Cached model files not found on Drive D:! Halting execution to prevent download.")
        sys.exit(1)

    # 2. Load Model strictly from local cache
    print("\n[2/3] Loading cached model from Drive D:...")
    load_start = time.perf_counter()
    engine.load_model(local_files_only=True)
    load_time = time.perf_counter() - load_start
    print(f"Model loaded successfully in {load_time:.2f}s from local cache.")

    # 3. Comparative Evaluation
    print("\n[3/3] Running Comparative Transcriptions (Auto-Detect Mode: language=None)...")
    comparison_records = []

    for idx, case in enumerate(BENCHMARK_CASES, 1):
        file_path = case["file"]
        print("\n" + "-" * 90)
        print(f"Sample #{idx}: {case['lang_name']} | File: {file_path.name}")
        print(f"Source:       {case['source']}")
        print(f"Ground Truth: {case['ground_truth']}")
        print(f"Expected Lng: {case['expected_lang']}")

        if not file_path.exists():
            print(f"ERROR: Sample file not found: {file_path}")
            continue

        # Condition 1: Baseline (No Prompt, Auto-Detect)
        res_baseline = engine.transcribe(
            audio=file_path,
            language=None,
            beam_size=5,
            initial_prompt=None,
        )

        # Condition 2: Prompt-Biased (Multilingual Prompt, Auto-Detect)
        res_prompted = engine.transcribe(
            audio=file_path,
            language=None,
            beam_size=5,
            initial_prompt=DEFAULT_INITIAL_PROMPT,
        )

        print(f"  [Baseline]  Lang: {res_baseline.language:<2} ({res_baseline.language_probability:5.1%}) | "
              f"Time: {res_baseline.inference_time_seconds:.2f}s (RTF: {res_baseline.real_time_factor:.2f}x) | "
              f"Text: \"{res_baseline.text}\"")
        print(f"  [Prompted]  Lang: {res_prompted.language:<2} ({res_prompted.language_probability:5.1%}) | "
              f"Time: {res_prompted.inference_time_seconds:.2f}s (RTF: {res_prompted.real_time_factor:.2f}x) | "
              f"Text: \"{res_prompted.text}\"")

        # Determine outcome classification
        outcome = "INCONCLUSIVE"
        notes = ""

        if case["expected_lang"] == "en":
            # For English: verify no regression (did it match ground truth?)
            base_ok = "hello maya" in res_baseline.text.lower()
            prompt_ok = "hello maya" in res_prompted.text.lower()
            if base_ok and prompt_ok:
                outcome = "NO REGRESSION"
                notes = "English recognized accurately in both; no prompt bleed"
            elif base_ok and not prompt_ok:
                outcome = "REGRESSED"
                notes = "Prompt caused English recognition regression"
            else:
                outcome = "INCONCLUSIVE"
        elif case["expected_lang"] == "hi":
            # For Hindi: ground truth is पानी
            base_has_pani = "पानी" in res_baseline.text or "पानी" in res_baseline.text
            prompt_has_pani = "पानी" in res_prompted.text
            if not base_has_pani and prompt_has_pani:
                outcome = "IMPROVED"
                notes = "Switched to correct Devanagari script (पानी)"
            elif base_has_pani and prompt_has_pani:
                outcome = "PRESERVED"
                notes = "Both recognized Hindi correctly"
            elif res_prompted.language == "hi" and res_baseline.language != "hi":
                outcome = "IMPROVED (LANG)"
                notes = f"Detected language changed from {res_baseline.language} to hi"
            else:
                notes = f"Script: baseline='{res_baseline.text}', prompted='{res_prompted.text}'"
        elif case["expected_lang"] == "mr":
            # For Marathi: ground truth is रायगड
            base_has_devanagari = any('\u0900' <= c <= '\u097f' for c in res_baseline.text)
            prompt_has_devanagari = any('\u0900' <= c <= '\u097f' for c in res_prompted.text)
            prompt_has_raigad = "रायगड" in res_prompted.text

            if prompt_has_raigad and not ("रायगड" in res_baseline.text):
                outcome = "IMPROVED"
                notes = "Correct Marathi word recognized in Devanagari script (रायगड)"
            elif prompt_has_devanagari and not base_has_devanagari:
                outcome = "IMPROVED (SCRIPT)"
                notes = f"Shifted from English '{res_baseline.text}' to Devanagari '{res_prompted.text}'"
            elif res_prompted.language == "mr" and res_baseline.language != "mr":
                outcome = "IMPROVED (LANG)"
                notes = f"Language shifted from {res_baseline.language} to mr"
            else:
                notes = f"Baseline: '{res_baseline.text}', Prompted: '{res_prompted.text}'"

        print(f"  --> Assessment: [{outcome}] {notes}")

        comparison_records.append({
            "lang": case["lang_name"],
            "expected_lang": case["expected_lang"],
            "ground_truth": case["ground_truth"],
            "baseline_text": res_baseline.text,
            "baseline_lang": res_baseline.language,
            "baseline_prob": res_baseline.language_probability,
            "baseline_time": res_baseline.inference_time_seconds,
            "baseline_rtf": res_baseline.real_time_factor,
            "prompted_text": res_prompted.text,
            "prompted_lang": res_prompted.language,
            "prompted_prob": res_prompted.language_probability,
            "prompted_time": res_prompted.inference_time_seconds,
            "prompted_rtf": res_prompted.real_time_factor,
            "outcome": outcome,
            "notes": notes,
        })

    # Summary Report Table
    print("\n" + "=" * 90)
    print("PROMPT-BIASING COMPARISON SUMMARY TABLE")
    print("=" * 90)
    for rec in comparison_records:
        print(f"Fixture:       {rec['lang']} (Expected: {rec['expected_lang']} - \"{rec['ground_truth']}\")")
        print(f"  * Baseline:  [{rec['baseline_lang']}] ({rec['baseline_prob']:.1%} conf) | "
              f"Time: {rec['baseline_time']:.2f}s (RTF: {rec['baseline_rtf']:.2f}x) | "
              f"\"{rec['baseline_text']}\"")
        print(f"  * Prompted:  [{rec['prompted_lang']}] ({rec['prompted_prob']:.1%} conf) | "
              f"Time: {rec['prompted_time']:.2f}s (RTF: {rec['prompted_rtf']:.2f}x) | "
              f"\"{rec['prompted_text']}\"")
        print(f"  * Outcome:   {rec['outcome']} ({rec['notes']})")
        print("-" * 90)

    # Diagnostic Findings
    print("\nKEY FINDINGS & OBSERVATIONS:")
    print("1. English Regression Risk: Check whether English recognized cleanly without prompt bleed.")
    print("2. Indic Script Bias: Check whether Devanagari script is preferred over English transliterations.")
    print("3. Language Detection vs Word Accuracy: Note that language confidence != word accuracy.")
    print("=" * 90)


if __name__ == "__main__":
    run_prompt_bias_comparison()
