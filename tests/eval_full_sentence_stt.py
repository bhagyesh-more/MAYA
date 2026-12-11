"""MAYA Phase 6L — Full-Sentence Multilingual STT Evaluation Harness.

Objective:
Investigate whether Whisper's recognition improves with sentence-level context
compared with isolated single-word tokens.

Evaluates available full-sentence fixtures across three conditions:
  Condition A (Baseline):      language=None,          initial_prompt=None
  Condition B (Prompted):      language=None,          initial_prompt=DEFAULT_INITIAL_PROMPT
  Condition C (Explicit Hint): language=<expected_lang>, initial_prompt=None

Proposed Evaluation Recording Scripts:
  English: "MAYA, help me plan my study schedule for today."
  Hindi:   "माया, आज मुझे पढ़ाई का टाइमटेबल बनाने में मदद करो।"
  Marathi: "माया, मला आजच्या दिवसाचे नियोजन करायला मदत कर."

Available Local Fixtures Status:
  English: tests/samples/en_sample_sapi.wav (Available: 3.89s, synthesized full sentence)
  Hindi:   tests/samples/hi_sentence_sample.wav (Missing - isolated single word 'पानी' exists)
  Marathi: tests/samples/mr_sentence_sample.wav (Missing - isolated single word 'रायगड' exists)

Safety & Restrictions:
  - Local cached model at D:\\Projects\\MAYA\\.cache\\ctranslate2 with local_files_only=True.
  - Zero model downloads, zero API/network calls, zero mic/speaker access.
  - Does not synthesize fake human speech or fabricate audio.
"""

import argparse
from pathlib import Path
import re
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

# Proposed sentence specifications
PROPOSED_SENTENCE_SPECS = {
    "en": {
        "lang_name": "English",
        "expected_lang": "en",
        "proposed_script": "MAYA, help me plan my study schedule for today.",
        "default_fixture": SAMPLES_DIR / "en_sample_sapi.wav",
        "actual_transcript": "Hello Maya, can you help me plan my day today?",
        "source": "SYNTHESIZED (Windows SAPI Zira Desktop)",
    },
    "hi": {
        "lang_name": "Hindi",
        "expected_lang": "hi",
        "proposed_script": "माया, आज मुझे पढ़ाई का टाइमटेबल बनाने में मदद करो।",
        "default_fixture": SAMPLES_DIR / "hi_sentence_sample.wav",
        "actual_transcript": "माया, आज मुझे पढ़ाई का टाइमटेबल बनाने में मदद करो।",
        "source": "USER-PROVIDED (Human speech)",
    },
    "mr": {
        "lang_name": "Marathi",
        "expected_lang": "mr",
        "proposed_script": "माया, मला आजच्या दिवसाचे नियोजन करायला मदत कर.",
        "default_fixture": SAMPLES_DIR / "mr_sentence_sample.wav",
        "actual_transcript": "माया, मला आजच्या दिवसाचे नियोजन करायला मदत कर.",
        "source": "USER-PROVIDED (Human speech)",
    },
}


def clean_words(text: str) -> list[str]:
    """Tokenizes text into normalized words for Word Error Rate (WER) computation."""
    # Remove punctuation across Latin and Devanagari scripts
    cleaned = re.sub(r"[,\.!\?।\:\;\"\'\(\)\-—_]", " ", text)
    return [w.strip().lower() for w in cleaned.split() if w.strip()]


def compute_wer(reference: str, hypothesis: str) -> float:
    """Computes Word Error Rate (WER = (S + D + I) / N) using Levenshtein distance."""
    ref_words = clean_words(reference)
    hyp_words = clean_words(hypothesis)

    if not ref_words:
        return 0.0 if not hyp_words else 1.0

    r_len = len(ref_words)
    h_len = len(hyp_words)

    # Dynamic programming table
    d = [[0] * (h_len + 1) for _ in range(r_len + 1)]
    for i in range(r_len + 1):
        d[i][0] = i
    for j in range(h_len + 1):
        d[0][j] = j

    for i in range(1, r_len + 1):
        for j in range(1, h_len + 1):
            if ref_words[i - 1] == hyp_words[j - 1]:
                d[i][j] = d[i - 1][j - 1]
            else:
                substitution = d[i - 1][j - 1] + 1
                insertion = d[i][j - 1] + 1
                deletion = d[i - 1][j] + 1
                d[i][j] = min(substitution, insertion, deletion)

    return d[r_len][h_len] / float(r_len)


def run_full_sentence_evaluation(custom_fixtures: dict[str, Path] | None = None):
    print("=" * 96)
    print("MAYA PHASE 6L — FULL-SENTENCE MULTILINGUAL STT EVALUATION")
    print(f"Configured Default Prompt: \"{DEFAULT_INITIAL_PROMPT}\"")
    print("=" * 96)

    # Resolve fixture paths
    active_cases = []
    missing_cases = []

    for lang_code, spec in PROPOSED_SENTENCE_SPECS.items():
        custom_path = (custom_fixtures or {}).get(lang_code)
        target_path = custom_path if custom_path else spec["default_fixture"]

        if target_path.exists():
            active_cases.append({
                "lang_code": lang_code,
                "lang_name": spec["lang_name"],
                "file_path": target_path,
                "ground_truth": spec["actual_transcript"],
                "expected_lang": spec["expected_lang"],
                "source": spec["source"],
            })
        else:
            missing_cases.append({
                "lang_code": lang_code,
                "lang_name": spec["lang_name"],
                "expected_path": target_path,
                "proposed_script": spec["proposed_script"],
            })

    # Report available and missing fixtures
    print("\n[Step 1] Fixture Availability Audit:")
    for ac in active_cases:
        size_kb = ac["file_path"].stat().st_size / 1024.0
        print(f"  [AVAILABLE] {ac['lang_name']}: {ac['file_path'].name} ({size_kb:.1f} KB)")
        print(f"              Ground Truth: \"{ac['ground_truth']}\"")
        print(f"              Source:       {ac['source']}")

    for mc in missing_cases:
        print(f"  [MISSING]   {mc['lang_name']} Full-Sentence Recording:")
        print(f"              Target file:     {mc['expected_path']}")
        print(f"              Proposed script: \"{mc['proposed_script']}\"")

    if not active_cases:
        print("\nERROR: No full-sentence audio fixtures available. Halting without running evaluation.")
        return

    # Initialize Engine with strict local-only loading
    print("\n[Step 2] Initializing WhisperEngine (CPU int8, local_files_only=True)...")
    engine = WhisperEngine(local_files_only=True)
    storage_info = engine.get_model_storage_info()
    print(f"Cache location: {storage_info['download_root']}")
    print(f"Cache status:   {storage_info['total_size_mb']} MB across {storage_info['file_count']} files")

    if storage_info["file_count"] == 0:
        print("ERROR: Cached model files not found on Drive D:! Halting execution to prevent download.")
        sys.exit(1)

    print("\n[Step 3] Loading cached model into memory...")
    load_start = time.perf_counter()
    engine.load_model(local_files_only=True)
    load_time = time.perf_counter() - load_start
    print(f"Model loaded successfully in {load_time:.2f}s from local disk.")

    # Run evaluations on active fixtures
    print("\n[Step 4] Running Full-Sentence Comparative Evaluations (Conditions A, B, C)...")
    results = []

    for case in active_cases:
        file_path = case["file_path"]
        expected_lang = case["expected_lang"]
        ground_truth = case["ground_truth"]

        print("\n" + "-" * 96)
        print(f"Evaluating: {case['lang_name']} | File: {file_path.name}")
        print(f"Reference:  \"{ground_truth}\"")

        # Condition A: Baseline (Auto-detect, No Prompt)
        res_a = engine.transcribe(
            audio=file_path,
            language=None,
            beam_size=5,
            initial_prompt=None,
        )
        wer_a = compute_wer(ground_truth, res_a.text)
        exact_a = clean_words(ground_truth) == clean_words(res_a.text)

        # Condition B: Prompted (Auto-detect, Multilingual Prompt)
        res_b = engine.transcribe(
            audio=file_path,
            language=None,
            beam_size=5,
            initial_prompt=DEFAULT_INITIAL_PROMPT,
        )
        wer_b = compute_wer(ground_truth, res_b.text)
        exact_b = clean_words(ground_truth) == clean_words(res_b.text)

        # Condition C: Explicit Language Hint (Forced language, No Prompt)
        res_c = engine.transcribe(
            audio=file_path,
            language=expected_lang,
            beam_size=5,
            initial_prompt=None,
        )
        wer_c = compute_wer(ground_truth, res_c.text)
        exact_c = clean_words(ground_truth) == clean_words(res_c.text)

        print(f"  [Condition A - Baseline] Lang: {res_a.language:<2} ({res_a.language_probability:5.1%}) | "
              f"Time: {res_a.inference_time_seconds:.2f}s (RTF: {res_a.real_time_factor:.2f}x) | "
              f"WER: {wer_a:5.1%} | Exact: {exact_a} | Text: \"{res_a.text}\"")

        print(f"  [Condition B - Prompted] Lang: {res_b.language:<2} ({res_b.language_probability:5.1%}) | "
              f"Time: {res_b.inference_time_seconds:.2f}s (RTF: {res_b.real_time_factor:.2f}x) | "
              f"WER: {wer_b:5.1%} | Exact: {exact_b} | Text: \"{res_b.text}\"")

        print(f"  [Condition C - Explicit] Lang: {res_c.language:<2} ({res_c.language_probability:5.1%}) | "
              f"Time: {res_c.inference_time_seconds:.2f}s (RTF: {res_c.real_time_factor:.2f}x) | "
              f"WER: {wer_c:5.1%} | Exact: {exact_c} | Text: \"{res_c.text}\"")

        results.append({
            "case": case,
            "res_a": res_a, "wer_a": wer_a, "exact_a": exact_a,
            "res_b": res_b, "wer_b": wer_b, "exact_b": exact_b,
            "res_c": res_c, "wer_c": wer_c, "exact_c": exact_c,
        })

    # Summary table
    print("\n" + "=" * 96)
    print("FULL-SENTENCE EVALUATION COMPARISON TABLE")
    print("=" * 96)
    for r in results:
        case = r["case"]
        print(f"\n>> {case['lang_name']} ({case['file_path'].name})")
        print(f"   Reference Ground Truth: \"{case['ground_truth']}\"")
        print(f"   - Condition A (Baseline):  [{r['res_a'].language}] ({r['res_a'].language_probability:.1%}) | "
              f"WER: {r['wer_a']:5.1%} | Exact: {r['exact_a']} | Time: {r['res_a'].inference_time_seconds:.2f}s | \"{r['res_a'].text}\"")
        print(f"   - Condition B (Prompted):  [{r['res_b'].language}] ({r['res_b'].language_probability:.1%}) | "
              f"WER: {r['wer_b']:5.1%} | Exact: {r['exact_b']} | Time: {r['res_b'].inference_time_seconds:.2f}s | \"{r['res_b'].text}\"")
        print(f"   - Condition C (Explicit):  [{r['res_c'].language}] ({r['res_c'].language_probability:.1%}) | "
              f"WER: {r['wer_c']:5.1%} | Exact: {r['exact_c']} | Time: {r['res_c'].inference_time_seconds:.2f}s | \"{r['res_c'].text}\"")

    if missing_cases:
        print("\n" + "-" * 96)
        print("PENDING RECORDINGS FOR FUTURE MULTILINGUAL EVALUATION:")
        for mc in missing_cases:
            print(f"  * {mc['lang_name']}: Place audio at '{mc['expected_path']}' with sentence:")
            print(f"    \"{mc['proposed_script']}\"")
            print(f"    Then re-run: .\\venv\\Scripts\\python.exe tests/eval_full_sentence_stt.py")
    print("=" * 96)


def main():
    parser = argparse.ArgumentParser(description="MAYA Full-Sentence STT Evaluation Harness")
    parser.add_argument("--en", type=Path, default=None, help="Path to English full-sentence WAV fixture")
    parser.add_argument("--hi", type=Path, default=None, help="Path to Hindi full-sentence WAV fixture")
    parser.add_argument("--mr", type=Path, default=None, help="Path to Marathi full-sentence WAV fixture")
    args = parser.parse_args()

    custom_fixtures = {}
    if args.en:
        custom_fixtures["en"] = args.en
    if args.hi:
        custom_fixtures["hi"] = args.hi
    if args.mr:
        custom_fixtures["mr"] = args.mr

    run_full_sentence_evaluation(custom_fixtures)


if __name__ == "__main__":
    main()
