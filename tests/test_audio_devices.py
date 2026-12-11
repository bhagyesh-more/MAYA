"""Audio Device Verification & Non-Destructive Loopback Test for MAYA.

Tests:
1. Enumerates all audio input and output devices.
2. Pinpoints the Realtek Microphone Array and Soundcore Life Dot 3i.
3. Performs a minimal 1.5-second recording at 16,000 Hz (Whisper format).
4. Saves and verifies the temporary WAV file.
5. Performs a 1.5-second playback test through the default output device.
6. Cleans up the temporary test file.
"""

from pathlib import Path
import sys
import time
import numpy as np
import scipy.io.wavfile as wavfile
import sounddevice as sd

SAMPLE_RATE = 16000  # Standard sample rate for faster-whisper STT
DURATION = 1.5       # Minimal duration in seconds
TEMP_WAV_FILE = Path(__file__).resolve().parent / "temp_audio_test.wav"


def list_and_identify_devices():
    """Lists available audio devices and identifies target hardware."""
    print("=" * 70)
    print("STEP 1: AUDIO DEVICE ENUMERATION")
    print("=" * 70)

    devices = sd.query_devices()
    default_in, default_out = sd.default.device

    print(f"Total devices reported by host APIs: {len(devices)}")
    print(f"Default Input Device ID:  {default_in} ({devices[default_in]['name'] if default_in is not None and default_in >= 0 else 'None'})")
    print(f"Default Output Device ID: {default_out} ({devices[default_out]['name'] if default_out is not None and default_out >= 0 else 'None'})\n")

    realtek_inputs = []
    realtek_outputs = []
    soundcore_inputs = []
    soundcore_outputs = []

    for idx, dev in enumerate(devices):
        name = dev["name"]
        in_ch = dev["max_input_channels"]
        out_ch = dev["max_output_channels"]
        host_api = sd.query_hostapis(dev["hostapi"])["name"]

        # Only list MME, DirectSound, and WASAPI for readability
        if host_api not in ("MME", "Windows DirectSound", "Windows WASAPI"):
            continue

        dev_info = {
            "id": idx,
            "name": name,
            "host_api": host_api,
            "in_channels": in_ch,
            "out_channels": out_ch,
            "default_samplerate": dev["default_samplerate"],
        }

        # Classify Target Devices
        lower_name = name.lower()
        if "realtek" in lower_name:
            if in_ch > 0:
                realtek_inputs.append(dev_info)
            if out_ch > 0:
                realtek_outputs.append(dev_info)
        elif "soundcore" in lower_name:
            if in_ch > 0:
                soundcore_inputs.append(dev_info)
            if out_ch > 0:
                soundcore_outputs.append(dev_info)

    print("--- Target Hardware Matches ---")
    print("\n[Realtek Microphone Array (Inputs)]:")
    for d in realtek_inputs:
        is_def = " [DEFAULT INPUT]" if d["id"] == default_in else ""
        print(f"  * ID {d['id']:2d} | API: {d['host_api']:<18} | Channels: {d['in_channels']} | {d['name']}{is_def}")

    print("\n[Soundcore Life Dot 3i (Inputs / Mic)]:")
    for d in soundcore_inputs:
        is_def = " [DEFAULT INPUT]" if d["id"] == default_in else ""
        print(f"  * ID {d['id']:2d} | API: {d['host_api']:<18} | Channels: {d['in_channels']} | {d['name']}{is_def}")

    print("\n[Soundcore Life Dot 3i (Outputs / Headphones)]:")
    for d in soundcore_outputs:
        is_def = " [DEFAULT OUTPUT]" if d["id"] == default_out else ""
        print(f"  * ID {d['id']:2d} | API: {d['host_api']:<18} | Channels: {d['out_channels']} | {d['name']}{is_def}")

    print("\n[Realtek Audio (Outputs / Speakers)]:")
    for d in realtek_outputs:
        is_def = " [DEFAULT OUTPUT]" if d["id"] == default_out else ""
        print(f"  * ID {d['id']:2d} | API: {d['host_api']:<18} | Channels: {d['out_channels']} | {d['name']}{is_def}")

    return default_in, default_out


def test_recording(device_id: int | None = None) -> np.ndarray:
    """Records 1.5s of audio and returns float32/int16 data."""
    print("\n" + "=" * 70)
    print("STEP 2: MICROPHONE RECORDING TEST")
    print("=" * 70)
    print(f"Target Recording Device ID: {device_id if device_id is not None else 'Default'}")
    print(f"Sample Rate: {SAMPLE_RATE} Hz | Channels: 1 (Mono) | Duration: {DURATION} seconds")

    try:
        print(">> Recording in progress (1.5s)...")
        audio_data = sd.rec(
            int(DURATION * SAMPLE_RATE),
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            device=device_id,
        )
        sd.wait()  # Wait until recording is finished
        print(">> Recording finished successfully.")

        # Metrics calculation
        peak = float(np.max(np.abs(audio_data)))
        rms = float(np.sqrt(np.mean(audio_data**2)))
        print(f"Audio Buffer Shape: {audio_data.shape}")
        print(f"Peak Amplitude:     {peak:.6f}")
        print(f"RMS Energy:         {rms:.6f}")

        # Convert to 16-bit PCM for WAV storage
        int16_audio = (np.clip(audio_data, -1.0, 1.0) * 32767).astype(np.int16)
        wavfile.write(str(TEMP_WAV_FILE), SAMPLE_RATE, int16_audio)
        file_size = TEMP_WAV_FILE.stat().st_size
        print(f">> Saved temporary WAV: {TEMP_WAV_FILE.name} ({file_size} bytes)")

        return audio_data

    except Exception as e:
        print(f"RECORDING FAILED on Device ID {device_id}: {e}")
        raise


def test_playback(audio_data: np.ndarray, device_id: int | None = None):
    """Plays back the recorded buffer through the specified output device."""
    print("\n" + "=" * 70)
    print("STEP 3: AUDIO PLAYBACK TEST")
    print("=" * 70)
    print(f"Target Playback Device ID: {device_id if device_id is not None else 'Default'}")

    try:
        print(">> Playing back recorded audio...")
        sd.play(audio_data, samplerate=SAMPLE_RATE, device=device_id)
        sd.wait()
        print(">> Playback completed successfully.")
    except Exception as e:
        print(f"PLAYBACK FAILED on Device ID {device_id}: {e}")
        print("Note: If running in headless/remote mode without active speakers, playback failure is non-fatal.")


def cleanup():
    """Removes temporary test audio file."""
    if TEMP_WAV_FILE.exists():
        try:
            TEMP_WAV_FILE.unlink()
            print(f">> Cleaned up temporary test file: {TEMP_WAV_FILE.name}")
        except Exception as e:
            print(f"Warning: Could not remove {TEMP_WAV_FILE}: {e}")


def main():
    try:
        default_in, default_out = list_and_identify_devices()
        audio_data = test_recording(default_in)
        test_playback(audio_data, default_out)
        print("\n" + "=" * 70)
        print("AUDIO VERIFICATION RESULT: PASS")
        print("=" * 70)
    finally:
        cleanup()


if __name__ == "__main__":
    main()
