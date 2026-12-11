"""Comprehensive Test Suite for MAYA Hybrid TTS.

Tests:
1. Provider enumeration & voice catalog inspection.
2. Piper English synthesis & audio playback.
3. Piper Hindi synthesis & audio playback.
4. Marathi voice handling & graceful degradation.
5. Azure graceful offline fallback simulation.
6. Barge-in / interruption test.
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

from src.audio.player import AudioPlayer
from src.tts.azure_engine import AzureTTSEngine
from src.tts.dispatcher import HybridTTSDispatcher
from src.tts.offline_engine import PiperTTSEngine, WindowsTTSEngine


def run_all_tests():
    print("=" * 80)
    print("MAYA HYBRID TTS TEST SUITE")
    print("=" * 80)

    dispatcher = HybridTTSDispatcher()
    player = AudioPlayer()

    # -------------------------------------------------------------------------
    # TEST 1: Voice Catalog & System Enumeration
    # -------------------------------------------------------------------------
    print("\n[TEST 1] Querying Voice Catalog & Windows SAPI Enumeration...")
    catalog = dispatcher.get_voice_catalog()
    print(f"  * Online Azure:    Available={catalog['online_azure']['available']} | Configured Voice={catalog['online_azure']['voice']}")
    print(f"  * Offline Piper:    Available Languages={catalog['offline_piper']['available_languages']}")
    print(f"  * Windows SAPI:     Installed Voices per Language={catalog['offline_windows']['installed_voices']}")

    marathi_available = "mr" in catalog["offline_windows"]["available_languages"]
    print(f"  * Marathi Status:   {'INSTALLED' if marathi_available else 'NOT INSTALLED in Windows SAPI'}")

    # -------------------------------------------------------------------------
    # TEST 2: Piper English Synthesis & Playback
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("[TEST 2] Offline English Synthesis via Piper (en_US-lessac-medium)...")
    en_text = "Hello, I am Maya. Your local offline voice engine is working smoothly."
    res_en = dispatcher.piper.synthesize(en_text, language="en")
    assert res_en.success, f"Piper English synthesis failed: {res_en.error_message}"
    print(f"  * Synthesized Text: \"{en_text}\"")
    print(f"  * Duration:         {res_en.duration_seconds:.2f}s")
    print(f"  * Inference Time:   {res_en.inference_time_seconds:.3f}s")
    print(f"  * Real-Time Factor: {res_en.real_time_factor:.3f}x ({1.0 / res_en.real_time_factor:.1f}x faster than real-time)")
    print(f"  * Sample Rate:      {res_en.sample_rate} Hz | Provider: {res_en.provider}")

    # Test playback of first 1.5 seconds
    print("  * Playing 1.5s audio sample through system output...")
    samples_to_play = res_en.audio_data[: int(1.5 * res_en.sample_rate)]
    played = player.play(samples_to_play, sample_rate=res_en.sample_rate, block=True)
    assert played, "Playback failed or was interrupted unexpectedly."
    print("  * Playback verified successfully.")

    # -------------------------------------------------------------------------
    # TEST 3: Piper Hindi Synthesis & Playback
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("[TEST 3] Offline Hindi Synthesis via Piper (hi_IN-priyamvada-medium)...")
    hi_text = "नमस्ते, मैं माया हूँ। आपकी स्थानीय आवाज़ प्रणाली बिल्कुल तैयार है।"
    res_hi = dispatcher.piper.synthesize(hi_text, language="hi")
    assert res_hi.success, f"Piper Hindi synthesis failed: {res_hi.error_message}"
    print(f"  * Synthesized Text: \"{hi_text}\"")
    print(f"  * Duration:         {res_hi.duration_seconds:.2f}s")
    print(f"  * Inference Time:   {res_hi.inference_time_seconds:.3f}s")
    print(f"  * Real-Time Factor: {res_hi.real_time_factor:.3f}x ({1.0 / res_hi.real_time_factor:.1f}x faster than real-time)")
    print(f"  * Sample Rate:      {res_hi.sample_rate} Hz | Provider: {res_hi.provider}")

    # Test playback of first 1.5 seconds
    print("  * Playing 1.5s audio sample through system output...")
    samples_to_play_hi = res_hi.audio_data[: int(1.5 * res_hi.sample_rate)]
    played_hi = player.play(samples_to_play_hi, sample_rate=res_hi.sample_rate, block=True)
    assert played_hi, "Hindi playback failed."
    print("  * Playback verified successfully.")

    # -------------------------------------------------------------------------
    # TEST 4: Marathi Voice Handling & Graceful Degradation
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("[TEST 4] Testing Marathi Synthesis Request Handling...")
    mr_text = "नमस्कार, मी माया आहे."
    res_mr = dispatcher.synthesize(mr_text, language="mr")
    if marathi_available:
        print(f"  * Marathi voice is installed: synthesized={res_mr.success}")
    else:
        assert not res_mr.success, "Dispatcher should report failure when no Marathi voice is installed."
        print(f"  * Correctly handled missing Marathi voice without crash.")
        print(f"  * Clean Error Message: \"{res_mr.error_message}\"")

    # -------------------------------------------------------------------------
    # TEST 5: Automatic Online-to-Offline Fallback Verification
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("[TEST 5] Testing Automatic Online-to-Offline Fallback...")
    # Initialize a dummy azure engine with invalid/placeholder credentials
    dummy_azure = AzureTTSEngine(subscription_key="dummy_unregistered_key", region="centralindia")
    test_dispatcher = HybridTTSDispatcher(azure_engine=dummy_azure, piper_engine=dispatcher.piper)

    print("  * Simulating synthesis request with Azure preferred but dummy credentials...")
    fallback_res = test_dispatcher.synthesize("Fallback test phrase", language="en")
    assert fallback_res.success, "Fallback failed to produce audio!"
    assert fallback_res.provider == "piper", f"Expected provider 'piper', got '{fallback_res.provider}'"
    print(f"  * Transparent Fallback Succeeded!")
    print(f"  * Selected Fallback Provider: {fallback_res.provider}")
    print(f"  * Fallback Voice ID:         {fallback_res.voice_id}")
    print(f"  * Audio Duration:             {fallback_res.duration_seconds:.2f}s")

    # -------------------------------------------------------------------------
    # TEST 6: Barge-In / Interruption Cancellation Test
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("[TEST 6] Testing Barge-In Playback Interruption...")
    # Generate 4 seconds of audio
    long_res = dispatcher.piper.synthesize("This is a long sentence generated to test barge-in interruption capability.", language="en")
    print(f"  * Total audio duration to play: {long_res.duration_seconds:.2f}s")

    # Start non-blocking playback
    player.play(long_res.audio_data, sample_rate=long_res.sample_rate, block=False)
    time.sleep(0.3)  # Let it play for 300ms
    assert player.is_playing, "Player should be actively playing."
    print("  * Audio is playing in background. Triggering barge-in stop signal now...")

    t_stop_start = time.perf_counter()
    player.stop()
    t_stop_end = time.perf_counter()

    assert not player.is_playing, "Player should immediately be stopped."
    print(f"  * Interruption executed cleanly in {(t_stop_end - t_stop_start)*1000:.2f} ms!")

    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("ALL TTS TESTS COMPLETED: PASS (100% SUCCESS)")
    print("=" * 80)


if __name__ == "__main__":
    run_all_tests()
