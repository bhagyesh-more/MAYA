"""MAYA Phase 6M — STT Language Mode Evaluation Harness.

Objective:
Compare Whisper transcription behavior, accuracy, latency, and Real-Time Factor (RTF)
between the new English-first default mode ('en') and Automatic detection mode ('auto')
on the existing local English audio fixture (tests/samples/en_sample_sapi.wav).

Evaluated Conditions:
  Condition 1: English Mode (en)    — stt_language_mode="en"   -> transcribe(language="en")
  Condition 2: Automatic Mode (auto) — stt_language_mode="auto" -> transcribe(language=None)

Safety:
  - Uses strictly cached weights at D:\\Projects\\MAYA\\.cache\\ctranslate2 with local_files_only=True.
  - Zero model downloads, zero API/network calls, zero mic/speaker access.
"""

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

from src.core.assistant import MayaAssistant
from src.language.router import LanguageRouter
from src.stt.whisper_engine import DEFAULT_INITIAL_PROMPT, WhisperEngine

FIXTURE_PATH = Path(__file__).resolve().parent / "samples" / "en_sample_sapi.wav"
GROUND_TRUTH = "Hello Maya, can you help me plan my day today?"


def clean_words(text: str) -> list[str]:
    """Tokenizes text into normalized words for WER calculation."""
    cleaned = re.sub(r"[,\.!\?।\:\;\"\'\(\)\-—_]", " ", text)
    return [w.strip().lower() for w in cleaned.split() if w.strip()]


def compute_wer(reference: str, hypothesis: str) -> float:
    """Computes Word Error Rate using Levenshtein distance."""
    ref_words = clean_words(reference)
    hyp_words = clean_words(hypothesis)

    if not ref_words:
        return 0.0 if not hyp_words else 1.0

    r_len, h_len = len(ref_words), len(hyp_words)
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
                d[i][j] = min(d[i - 1][j - 1] + 1, d[i][j - 1] + 1, d[i - 1][j] + 1)

    return d[r_len][h_len] / float(r_len)


def run_evaluation():
    print("=" * 96)
    print("MAYA PHASE 6M — STT LANGUAGE MODE EVALUATION: ENGLISH (en) vs AUTO (auto)")
    print("=" * 96)

    if not FIXTURE_PATH.exists():
        print(f"ERROR: Audio fixture not found at {FIXTURE_PATH}")
        sys.exit(1)

    file_size_kb = FIXTURE_PATH.stat().st_size / 1024.0
    print(f"\n[Fixture]: {FIXTURE_PATH.name} ({file_size_kb:.1f} KB)")
    print(f"Reference Ground Truth: \"{GROUND_TRUTH}\"")

    # 1. Initialize WhisperEngine strictly offline
    print("\n[Step 1] Initializing WhisperEngine (CPU int8, local_files_only=True)...")
    engine = WhisperEngine(local_files_only=True)
    storage = engine.get_model_storage_info()
    print(f"Model cache:  {storage['download_root']}")
    print(f"Cache status: {storage['total_size_mb']} MB across {storage['file_count']} files")

    if storage["file_count"] == 0:
        print("ERROR: Cached model files not found on Drive D:! Halting.")
        sys.exit(1)

    # 2. Load model into memory
    print("\n[Step 2] Preloading model from local disk...")
    t0 = time.perf_counter()
    engine.load_model(local_files_only=True)
    load_time = time.perf_counter() - t0
    print(f"Model loaded in {load_time:.2f}s.")

    # 3. Create assistants in both modes
    router = LanguageRouter(default_language="en")

    assistant_en = MayaAssistant(
        stt_engine=engine,
        language_router=router,
        stt_language_mode="en",
    )

    assistant_auto = MayaAssistant(
        stt_engine=engine,
        language_router=router,
        stt_language_mode="auto",
    )

    print(f"\nAssistant 'en' mode:   stt_language_mode='{assistant_en.stt_language_mode}', effective_lang='{assistant_en.get_effective_stt_language()}'")
    print(f"Assistant 'auto' mode: stt_language_mode='{assistant_auto.stt_language_mode}', effective_lang='{assistant_auto.get_effective_stt_language()}'")

    # 4. Run Evaluation on English Mode (en)
    print("\n[Step 3] Running Condition 1: English Mode ('en')...")
    res_en = assistant_en.process_audio(FIXTURE_PATH, play_audio=False)
    wer_en = compute_wer(GROUND_TRUTH, res_en.transcribed_text)
    exact_en = clean_words(GROUND_TRUTH) == clean_words(res_en.transcribed_text)

    # 5. Run Evaluation on Automatic Detection Mode ('auto')
    print("\n[Step 4] Running Condition 2: Automatic Detection Mode ('auto')...")
    res_auto = assistant_auto.process_audio(FIXTURE_PATH, play_audio=False)
    wer_auto = compute_wer(GROUND_TRUTH, res_auto.transcribed_text)
    exact_auto = clean_words(GROUND_TRUTH) == clean_words(res_auto.transcribed_text)

    # 6. Report comparative results
    print("\n" + "=" * 96)
    print("EVALUATION RESULTS COMPARISON TABLE")
    print("=" * 96)
    print(f"{'Metric':<28} | {'English Mode (en)':<30} | {'Automatic Mode (auto)':<30}")
    print("-" * 96)
    print(f"{'Configured Mode':<28} | {res_en.metrics['stt_language_mode']:<30} | {res_auto.metrics['stt_language_mode']:<30}")
    print(f"{'Effective Whisper Language':<28} | {str(res_en.metrics['stt_effective_language']):<30} | {str(res_auto.metrics['stt_effective_language']):<30}")
    print(f"{'Detected Language':<28} | {res_en.detected_language:<30} | {res_auto.detected_language:<30}")
    print(f"{'Language Confidence':<28} | {res_en.language_probability:5.1%}                          | {res_auto.language_probability:5.1%}                         ")
    print(f"{'Inference Time (seconds)':<28} | {res_en.metrics['stt_infer_time']:6.2f}s                        | {res_auto.metrics['stt_infer_time']:6.2f}s                       ")
    print(f"{'Audio Duration (seconds)':<28} | {res_en.metrics['stt_duration']:6.2f}s                        | {res_auto.metrics['stt_duration']:6.2f}s                       ")
    print(f"{'Real-Time Factor (RTF)':<28} | {res_en.metrics['stt_rtf']:6.2f}x                        | {res_auto.metrics['stt_rtf']:6.2f}x                       ")
    print(f"{'Word Error Rate (WER)':<28} | {wer_en:5.1%}                          | {wer_auto:5.1%}                         ")
    print(f"{'Exact Match':<28} | {str(exact_en):<30} | {str(exact_auto):<30}")
    print(f"{'Transcript':<28} | \"{res_en.transcribed_text}\"")
    print(f"{'':<28} | vs auto: \"{res_auto.transcribed_text}\"")
    print("=" * 96)

    # Compute latency delta
    time_diff = res_auto.metrics["stt_infer_time"] - res_en.metrics["stt_infer_time"]
    speedup_pct = (time_diff / res_auto.metrics["stt_infer_time"]) * 100 if res_auto.metrics["stt_infer_time"] > 0 else 0
    print(f"\nLatency Improvement in English Mode:")
    print(f"  * Time saved: {time_diff:.2f}s")
    print(f"  * Speedup:    {speedup_pct:.1f}% faster than automatic detection")
    print(f"  * Real-Time:  RTF reduced from {res_auto.metrics['stt_rtf']:.2f}x to {res_en.metrics['stt_rtf']:.2f}x (< 1.0x indicates faster-than-real-time)")
    print("=" * 96)


if __name__ == "__main__":
    run_evaluation()
