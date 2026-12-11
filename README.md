# MAYA — Personal AI Assistant

MAYA is a high-performance, modular personal AI assistant designed for Windows desktop environments. It features a hybrid speech architecture supporting **English**, **Hindi**, and **Marathi** with real-time speech recognition, natural voice synthesis, and local offline fallbacks.

---

## Key Architectural Features

* **Speech-to-Text (STT):** Local `faster-whisper` (`small` model) using CTranslate2 with `int8` quantization, optimized for Intel AVX2 CPU execution. Configured with English-first recognition by default (`MAYA_STT_LANGUAGE_MODE=en`) for ~50% lower latency and zero cross-lingual false detections, with optional automatic multilingual detection (`auto`) or explicit Hindi/Marathi (`hi`, `mr`).
* **Hybrid Voice Synthesis (TTS):**
  * **Online (English):** Microsoft Azure Speech using the high-definition `en-US-Ava:DragonHDLatestNeural` voice.
  * **Offline Fallback (English):** Piper TTS (`en_US-lessac-medium`).
  * **Offline (Hindi):** Piper TTS (`hi_IN-priyamvada-medium`).
  * **Offline (Marathi):** Meta MMS-TTS (`facebook/mms-tts-mar`) / Windows SAPI5 (`Microsoft Aarohi`).
* **Audio Capture & VAD:** Streaming microphone capture with Silero Voice Activity Detection (VAD) to segment speech and ignore dead silence.
* **Barge-In Playback:** Audio player queue that immediately cuts off MAYA's speech output whenever the user starts speaking.
* **Storage Preservation:** All AI models, Torch caches, and Hugging Face weights are pinned to **Drive D:** (`D:\Projects\MAYA\.cache`) to protect Drive C:.

---

## Hardware Target

* **OS:** Windows 10/11 (64-bit)
* **Processor:** Intel Core i5 (12th Gen i5-12450H or similar)
* **Memory:** 16 GB RAM
* **Graphics:** CPU-only (No dedicated GPU required)
* **Storage:** Drive D: (~3 GB for virtualenv and quantized models)

---

## Directory Structure

```
MAYA/
├── .gitignore
├── .env.example
├── README.md
├── requirements.txt
├── venv/                         # Python 3.11 virtual environment
├── .cache/                       # Model caches (pinned to Drive D:)
│   ├── huggingface/
│   ├── torch/
│   ├── ctranslate2/
│   └── piper/
├── config/
│   ├── __init__.py
│   └── settings.py               # Env parsing & cache path configuration
├── src/
│   ├── audio/                    # Audio capture, VAD, and playback worker
│   ├── stt/                      # faster-whisper speech recognition
│   ├── tts/                      # Azure online + Piper/MMS offline hybrid
│   ├── language/                 # Multilingual routing (en/hi/mr)
│   └── core/                     # Assistant loop and barge-in coordination
├── tests/                        # Audio device, STT, and TTS test suites
└── scripts/                      # Model download and benchmark utilities
```

---

## Getting Started

### 1. Virtual Environment Activation
Activate the pre-created virtual environment in PowerShell:
```powershell
Set-Location D:\Projects\MAYA
.\venv\Scripts\Activate.ps1
```

### 2. Configuration Setup
Copy the template configuration file:
```powershell
Copy-Item .env.example .env
```
Open `.env` and set your Azure Speech credentials when you are ready to enable online synthesis:
```env
AZURE_SPEECH_KEY=your_key_here
AZURE_SPEECH_REGION=centralindia
```

### 3. Speech Recognition Language Mode
MAYA defaults to **English-first** speech recognition (`MAYA_STT_LANGUAGE_MODE=en`) which halves CPU inference time and eliminates false cross-lingual detections.

To switch recognition modes, set `MAYA_STT_LANGUAGE_MODE` in `.env`:
* `MAYA_STT_LANGUAGE_MODE=en`: Explicit English recognition (Default).
* `MAYA_STT_LANGUAGE_MODE=auto`: Automatic multilingual detection across Whisper's 99 languages.
* `MAYA_STT_LANGUAGE_MODE=hi`: Explicit Hindi recognition.
* `MAYA_STT_LANGUAGE_MODE=mr`: Explicit Marathi recognition.

---

## Security & Secrets
* Never commit `.env` or credentials to Git.
* `.gitignore` is pre-configured to strictly ignore secret files, virtual environments, and model weights.
* Azure Speech keys are accessible only on the local backend and are masked in all logs.
