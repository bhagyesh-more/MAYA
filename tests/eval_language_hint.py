"""MAYA Phase 6K — Controlled Language-Hint Comparison.

Compares three Whisper transcription conditions across local WAV fixtures:
- Condition A (Baseline): language=None, initial_prompt=None
- Condition B (Prompted): language=None, initial_prompt=DEFAULT_INITIAL_PROMPT
- Condition C (Explicit Hint): language=<expected_lang>, initial_prompt=None

Fixtures evaluated:
1. English: tests/samples/en_sample_sapi.wav ("Hello Maya, can you help me plan my day today?")
2. Hindi:   tests/samples/hi_sample_native.wav ("पानी")
3. Marathi: tests/samples/mr_sample_native.wav ("रायगड")

Safety:
- Loads strictly from local cache on Drive D: (.cache/ctranslate2) with local_files_only=True.
- Zero network/API calls, no package installations, no mic/speaker access.
"""

from pathlib import Path
import sys
import time

# Ensure UTF-8 output on Windows console
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

# Ensure project root in sys.path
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
        "expected_word": "पानी",
        "expected_lang": "hi",
        "source": "NATIVE HUMAN (Wikimedia Commons / Lingua Libre: AryamanA)",
    },
    {
        "lang_name": "Marathi",
        "file": SAMPLES_DIR / "mr_sample_native.wav",
        "ground_truth": "रायगड (Rāyagaḍ / Raigad)",
        "expected_word": "रायगड",
        "expected_lang": "mr",
        "source": "NATIVE HUMAN (Wikimedia Commons / Lingua Libre: SangeetaRH)",
    },
]


def check_word_accuracy(lang: str, text: str, ground_truth: str) -> tuple[bool, str]:
    """Evaluates whether the transcript matches the expected ground truth words."""
    clean_text = text.strip()
    if lang == "en":
        target = "hello maya, can you help me plan my day today?"
        norm_text = clean_text.lower().replace(",", "").replace("?", "").replace(".", "")
        norm_target = target.lower().replace(",", "").replace("?", "").replace(".", "")
        if norm_text == norm_target:
            return True, "Exact match"
        elif "hello maya" in norm_text:
            return True, "Partial match (contains core query)"
        return False, "Mismatch"
    elif lang == "hi":
        if "पानी" in clean_text:
            return True, "Exact match (पानी in Devanagari)"
        elif any('\u0900' <= c <= '\u097f' for c in clean_text):
            return False, f"Devanagari script error ('{clean_text}' != 'पानी')"
        return False, f"Latin script error ('{clean_text}' != 'पानी')"
    elif lang == "mr":
        if "रायगड" in clean_text:
            return True, "Exact match (रायगड in Devanagari)"
        elif any('\u0900' <= c <= '\u097f' for c in clean_text):
            return False, f"Devanagari script error ('{clean_text}' != 'रायगड')"
        return False, f"Latin script error ('{clean_text}' != 'रायगड')"
    return False, "Unknown language"


def run_language_hint_comparison():
    print("=" * 96)
    print("MAYA PHASE 6K — CONTROLLED LANGUAGE-HINT COMPARISON (OFFLINE)")
    print(f"Configured Default Prompt: \"{DEFAULT_INITIAL_PROMPT}\"")
    print("=" * 96)

    # 1. Initialize Engine strictly with local cache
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

    # 3. Comparative Evaluation (Conditions A, B, C)
    print("\n[3/3] Running Comparative Transcriptions (Conditions A, B, C)...")
    all_runs = []

    for idx, case in enumerate(BENCHMARK_CASES, 1):
        file_path = case["file"]
        expected_lang = case["expected_lang"]
        print("\n" + "-" * 96)
        print(f"Sample #{idx}: {case['lang_name']} | File: {file_path.name}")
        print(f"Source:       {case['source']}")
        print(f"Ground Truth: {case['ground_truth']}")
        print(f"Expected Lng: {expected_lang}")

        if not file_path.exists():
            print(f"ERROR: Sample file not found: {file_path}")
            continue

        # Condition A: Baseline (Auto-detect, No Prompt)
        t_a0 = time.perf_counter()
        res_a = engine.transcribe(
            audio=file_path,
            language=None,
            beam_size=5,
            initial_prompt=None,
        )
        t_a = time.perf_counter() - t_a0
        ok_a, note_a = check_word_accuracy(expected_lang, res_a.text, case["ground_truth"])

        # Condition B: Prompted (Auto-detect, Unified Prompt)
        t_b0 = time.perf_counter()
        res_b = engine.transcribe(
            audio=file_path,
            language=None,
            beam_size=5,
            initial_prompt=DEFAULT_INITIAL_PROMPT,
        )
        t_b = time.perf_counter() - t_b0
        ok_b, note_b = check_word_accuracy(expected_lang, res_b.text, case["ground_truth"])

        # Condition C: Explicit Language Hint (Forced Language, No Prompt)
        t_c0 = time.perf_counter()
        res_c = engine.transcribe(
            audio=file_path,
            language=expected_lang,
            beam_size=5,
            initial_prompt=None,
        )
        t_c = time.perf_counter() - t_c0
        ok_c, note_c = check_word_accuracy(expected_lang, res_c.text, case["ground_truth"])

        print(f"  [Condition A - Baseline] Lang: {res_a.language:<2} ({res_a.language_probability:5.1%}) | "
              f"Time: {res_a.inference_time_seconds:.2f}s (RTF: {res_a.real_time_factor:.2f}x) | "
              f"Text: \"{res_a.text}\" | Accuracy: {'CORRECT' if ok_a else 'INCORRECT'} ({note_a})")

        print(f"  [Condition B - Prompted] Lang: {res_b.language:<2} ({res_b.language_probability:5.1%}) | "
              f"Time: {res_b.inference_time_seconds:.2f}s (RTF: {res_b.real_time_factor:.2f}x) | "
              f"Text: \"{res_b.text}\" | Accuracy: {'CORRECT' if ok_b else 'INCORRECT'} ({note_b})")

        print(f"  [Condition C - Explicit] Lang: {res_c.language:<2} ({res_c.language_probability:5.1%}) | "
              f"Time: {res_c.inference_time_seconds:.2f}s (RTF: {res_c.real_time_factor:.2f}x) | "
              f"Text: \"{res_c.text}\" | Accuracy: {'CORRECT' if ok_c else 'INCORRECT'} ({note_c})")

        all_runs.append({
            "fixture": case["lang_name"],
            "expected_lang": expected_lang,
            "ground_truth": case["ground_truth"],
            # Condition A
            "a_lang": res_a.language,
            "a_prob": res_a.language_probability,
            "a_time": res_a.inference_time_seconds,
            "a_rtf": res_a.real_time_factor,
            "a_text": res_a.text,
            "a_correct": ok_a,
            "a_note": note_a,
            # Condition B
            "b_lang": res_b.language,
            "b_prob": res_b.language_probability,
            "b_time": res_b.inference_time_seconds,
            "b_rtf": res_b.real_time_factor,
            "b_text": res_b.text,
            "b_correct": ok_b,
            "b_note": note_b,
            # Condition C
            "c_lang": res_c.language,
            "c_prob": res_c.language_probability,
            "c_time": res_c.inference_time_seconds,
            "c_rtf": res_c.real_time_factor,
            "c_text": res_c.text,
            "c_correct": ok_c,
            "c_note": note_c,
        })

    # Summary Report Table (All 9 Runs)
    print("\n" + "=" * 96)
    print("PHASE 6K COMPREHENSIVE COMPARISON TABLE (9 RUNS)")
    print("=" * 96)
    for r in all_runs:
        print(f"\n>> FIXTURE: {r['fixture']} (Expected: [{r['expected_lang']}] \"{r['ground_truth']}\")")
        print(f"   A — Baseline (auto, no prompt):")
        print(f"       Lang: [{r['a_lang']}] ({r['a_prob']:.1%}) | Time: {r['a_time']:.2f}s (RTF: {r['a_rtf']:.2f}x)")
        print(f"       Transcript: \"{r['a_text']}\"")
        print(f"       Word Accuracy: {'CORRECT' if r['a_correct'] else 'INCORRECT'} ({r['a_note']})")
        print(f"   B — Prompted (auto, unified prompt):")
        print(f"       Lang: [{r['b_lang']}] ({r['b_prob']:.1%}) | Time: {r['b_time']:.2f}s (RTF: {r['b_rtf']:.2f}x)")
        print(f"       Transcript: \"{r['b_text']}\"")
        print(f"       Word Accuracy: {'CORRECT' if r['b_correct'] else 'INCORRECT'} ({r['b_note']})")
        print(f"   C — Explicit Language Hint (forced '{r['expected_lang']}', no prompt):")
        print(f"       Lang: [{r['c_lang']}] ({r['c_prob']:.1%}) | Time: {r['c_time']:.2f}s (RTF: {r['c_rtf']:.2f}x)")
        print(f"       Transcript: \"{r['c_text']}\"")
        print(f"       Word Accuracy: {'CORRECT' if r['c_correct'] else 'INCORRECT'} ({r['c_note']})")

    print("\n" + "=" * 96)
    print("KEY EXPERIMENTAL CONCLUSIONS:")
    print("1. Did explicit language hints improve Hindi/Marathi transcription?")
    print("2. Did they change detected language and confidence?")
    print("3. What happened to English accuracy and latency?")
    print("4. What are the limitations of the short Hindi and Marathi samples?")
    print("=" * 96)


if __name__ == "__main__":
    run_language_hint_comparison()
