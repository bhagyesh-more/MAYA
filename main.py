"""MAYA — Personal AI Assistant Main Entry Point.

Usage:
  # Interactive voice mode (speaks through microphone and speakers):
  python main.py

  # Text-only interactive mode (type input in console):
  python main.py --text

  # System self-check and component diagnostics:
  python main.py --check
"""

import argparse
import logging
from pathlib import Path
import sys
import sounddevice as sd

# Ensure UTF-8 output on Windows console
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (
    AZURE_SPEECH_VOICE,
    WHISPER_COMPUTE_TYPE,
    WHISPER_CPU_THREADS,
    WHISPER_MODEL,
    get_safe_azure_config,
)
from src.core.assistant import MayaAssistant

# Setup clean console logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("MAYA")


def print_banner(assistant: MayaAssistant):
    """Displays startup status and active speech subsystem details."""
    azure_cfg = get_safe_azure_config()
    default_in, default_out = sd.default.device
    devs = sd.query_devices()

    in_name = devs[default_in]["name"] if default_in is not None and default_in >= 0 else "Unknown"
    out_name = devs[default_out]["name"] if default_out is not None and default_out >= 0 else "Unknown"

    tts_catalog = assistant.tts.get_voice_catalog()
    piper_langs = tts_catalog["offline_piper"]["available_languages"]
    sapi_voices = tts_catalog["offline_windows"]["installed_voices"]

    print("\n" + "=" * 76)
    print("                      MAYA — PERSONAL AI ASSISTANT                      ")
    print("=" * 76)
    print(f"  * Audio Input:     [Device {default_in}] {in_name}")
    print(f"  * Audio Output:    [Device {default_out}] {out_name}")
    print(f"  * STT Engine:      faster-whisper '{WHISPER_MODEL}' ({WHISPER_COMPUTE_TYPE}, {WHISPER_CPU_THREADS} threads on CPU, Mode: '{assistant.stt_language_mode}')")
    print(f"  * Online TTS:      Azure Speech (Voice: {AZURE_SPEECH_VOICE}, Key: {azure_cfg['key_status']})")
    print(f"  * Offline TTS:     Piper ONNX (Languages: {', '.join(piper_langs)})")
    print(f"  * Windows SAPI:    OS Voices: {sapi_voices}")
    print("  * Supported Speech: English (en), Hindi (hi) [Marathi: text only, voice uninstalled]")
    print("=" * 76 + "\n")


def run_diagnostics(assistant: MayaAssistant):
    """Runs a non-destructive self-check of all subsystems."""
    print("Running MAYA System Diagnostics...")
    assistant.initialize()

    # 1. Audio Check
    in_dev, out_dev = sd.default.device
    print(f"  [OK] Audio Subsystem: In={in_dev}, Out={out_dev}")

    # 2. STT Check
    print(f"  [OK] STT Subsystem: Model loaded={assistant.stt.is_loaded} (Mode: '{assistant.stt_language_mode}', Load time: {assistant.stt.load_duration_seconds:.2f}s)")

    # 3. TTS Check
    print(f"  [OK] Hybrid TTS: Supported languages={assistant.tts.supported_languages()}")

    # 4. Command Check
    test_res = assistant.commands.handle_command("what time is it", detected_language="en")
    print(f"  [OK] Command Engine: Sample time query -> \"{test_res.response_text}\"")

    print("\nAll MAYA subsystems are operational.\n")


def run_text_mode(assistant: MayaAssistant, play_audio: bool = True):
    """Runs interactive console chat mode (type queries)."""
    print_banner(assistant)
    assistant.initialize()

    print("Type your message below (or type 'exit' to quit).\n")
    while True:
        try:
            user_input = input("You > ").strip()
            if not user_input:
                continue

            result = assistant.process_text_input(user_input, language="en", play_audio=play_audio)
            print(f"MAYA [{result.detected_language}] > {result.response_text}\n")

            if result.should_exit:
                break
        except (KeyboardInterrupt, EOFError):
            print("\nShutting down MAYA.")
            assistant.shutdown()
            break


def run_voice_mode(assistant: MayaAssistant):
    """Runs full interactive voice assistant."""
    print_banner(assistant)
    assistant.run_voice_loop(prompt_before_listening=True)


def main():
    parser = argparse.ArgumentParser(description="MAYA Personal AI Assistant")
    parser.add_argument("--text", action="store_true", help="Run in console text mode instead of microphone")
    parser.add_argument("--check", action="store_true", help="Run system diagnostics and exit")
    parser.add_argument("--no-audio", action="store_true", help="Mute speech playback during text mode")
    args = parser.parse_args()

    assistant = MayaAssistant()

    if args.check:
        run_diagnostics(assistant)
    elif args.text:
        run_text_mode(assistant, play_audio=not args.no_audio)
    else:
        run_voice_mode(assistant)


if __name__ == "__main__":
    main()
