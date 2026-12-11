"""Edge Audio Pipeline Bridge preserving legacy MAYA audio engineering.

Lazily imports src.audio.* modules (PersistentAudioStream, AudioRingBuffer,
WakeDetector, AudioWakeWorker, CommandCaptureAccumulator, BarrierManager,
OrchestratorStateMachine) so headless cloud environments never import PortAudio/sounddevice.
"""

from __future__ import annotations

from typing import Any, Dict


def get_edge_audio_components() -> Dict[str, Any]:
    """Returns references to the preserved edge-only audio orchestration classes."""
    from src.audio.barrier_manager import BarrierManager
    from src.audio.command_capture import CommandCaptureAccumulator
    from src.audio.orchestrator import OrchestratorStateMachine
    from src.audio.persistent_stream import PersistentAudioStream
    from src.audio.ring_buffer import AudioRingBuffer
    from src.audio.wake_detector import WakeDetector
    from src.audio.wake_worker import AudioWakeWorker

    return {
        "PersistentAudioStream": PersistentAudioStream,
        "AudioRingBuffer": AudioRingBuffer,
        "WakeDetector": WakeDetector,
        "AudioWakeWorker": AudioWakeWorker,
        "CommandCaptureAccumulator": CommandCaptureAccumulator,
        "BarrierManager": BarrierManager,
        "OrchestratorStateMachine": OrchestratorStateMachine,
    }
