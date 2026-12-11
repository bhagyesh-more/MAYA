"""Pre-roll Circular Audio Ring Buffer for MAYA.

Provides a thread-safe, CPU-efficient, pre-allocated circular ring buffer
optimized for continuous audio buffering and pre-roll snapshot extraction.

Key Architectural Invariants:
1. Zero Reallocations: Fixed-capacity NumPy buffer allocated at initialization;
   ordinary writes use direct slice assignments without full-buffer reallocation.
2. Modulo Slicing: Wraparound writes and snapshot extractions handle boundary
   wrapping explicitly without expensive `np.roll` operations.
3. Chronological Snapshots: Extractions always return samples ordered chronologically
   from oldest to newest.
4. Discontinuity & Generation Tracking: Tracks stream generations and sequence gaps
   to prevent silent concatenation across dropped frames or driver errors.
5. Observability: Exposes accurate sample counters (total written, overwritten, available).
6. Epistemic Limitation: Stored samples represent software-ingested audio; snapshots
   do NOT prove physical microphone freshness or absence of hardware latency.

Author: Senior Python Audio-Systems Engineer
Milestone: Milestone 2
"""

from dataclasses import dataclass
import logging
import threading
from typing import Optional, Union
import numpy as np

logger = logging.getLogger("MAYA.AudioRingBuffer")

# Default: 40,000 samples @ 16 kHz = 2.50 seconds
DEFAULT_RING_BUFFER_CAPACITY = 40000


@dataclass(frozen=True)
class RingBufferMetrics:
    """Diagnostic counters for ring buffer operations."""
    capacity: int
    available_samples: int
    total_written: int
    total_overwritten: int
    write_count: int
    snapshot_count: int
    discontinuity_count: int
    active_generation: Optional[int]


class AudioRingBuffer:
    """Thread-safe, fixed-capacity circular audio buffer for pre-roll preservation."""

    def __init__(self, capacity: int = DEFAULT_RING_BUFFER_CAPACITY):
        """Initializes the circular audio buffer.

        IMPORTANT: Construction allocates a single fixed-size NumPy array in volatile RAM.
        Does NOT access audio hardware, devices, or streams.

        Args:
            capacity: Total sample capacity (positive integer). Default is 40,000 samples (2.5s @ 16kHz).
        """
        if not isinstance(capacity, int) or capacity <= 0:
            raise ValueError(f"Ring buffer capacity must be a positive integer, got: {capacity}")

        self.capacity = capacity
        self._lock = threading.RLock()

        # Pre-allocated circular array (1D float32)
        self._buffer = np.zeros(self.capacity, dtype=np.float32)

        # Internal pointer & state
        self._write_pos: int = 0
        self._total_written: int = 0
        self._total_overwritten: int = 0
        self._write_count: int = 0
        self._snapshot_count: int = 0
        self._discontinuity_count: int = 0

        # Discontinuity and Generation Tracking
        self._active_generation: Optional[int] = None
        self._last_sequence: Optional[int] = None
        self._has_discontinuity: bool = False

    @property
    def available_samples(self) -> int:
        """Returns the number of valid samples currently stored (capped at capacity)."""
        with self._lock:
            return min(self._total_written, self.capacity)

    @property
    def total_written(self) -> int:
        """Returns the cumulative count of all samples written since initialization or reset."""
        with self._lock:
            return self._total_written

    @property
    def total_overwritten(self) -> int:
        """Returns the cumulative count of samples overwritten due to circular wrapping."""
        with self._lock:
            return self._total_overwritten

    @property
    def is_full(self) -> bool:
        """Returns True if the buffer has been filled to its maximum capacity."""
        with self._lock:
            return self._total_written >= self.capacity

    @property
    def has_discontinuity(self) -> bool:
        """Returns True if a generation change, sequence gap, or driver error was detected."""
        with self._lock:
            return self._has_discontinuity

    def get_metrics(self) -> RingBufferMetrics:
        """Returns an immutable diagnostic snapshot of buffer state."""
        with self._lock:
            return RingBufferMetrics(
                capacity=self.capacity,
                available_samples=self.available_samples,
                total_written=self._total_written,
                total_overwritten=self._total_overwritten,
                write_count=self._write_count,
                snapshot_count=self._snapshot_count,
                discontinuity_count=self._discontinuity_count,
                active_generation=self._active_generation,
            )

    # -------------------------------------------------------------------------
    # Ingestion / Write Operations
    # -------------------------------------------------------------------------

    def write(
        self,
        samples: Union[np.ndarray, list, tuple],
        generation: Optional[int] = None,
        is_discontinuous: bool = False,
    ) -> int:
        """Writes audio samples into the circular buffer with modulo slicing.

        Args:
            samples: 1D array of float32 samples (or 2D (N, 1) single-channel).
            generation: Optional stream epoch generation number. If provided and differs
                        from active_generation, marks a discontinuity.
            is_discontinuous: Explicit flag indicating external driver gap or dropped frames.

        Returns:
            The number of samples accepted and written into the buffer.

        Raises:
            ValueError: If input samples are empty, invalid shape, or unsupported dtype.
        """
        # 1. Validation & Normalization
        if not isinstance(samples, np.ndarray):
            try:
                samples = np.asarray(samples, dtype=np.float32)
            except Exception as e:
                raise ValueError(f"Cannot convert input samples to NumPy array: {e}") from e

        if samples.size == 0:
            raise ValueError("Cannot write empty sample array to ring buffer.")

        # Handle 1D vs 2D arrays
        if samples.ndim == 1:
            data = samples
        elif samples.ndim == 2:
            if samples.shape[1] == 1:
                data = samples[:, 0]
            else:
                raise ValueError(
                    f"Multichannel audio with {samples.shape[1]} channels must be downmixed "
                    f"before writing to mono ring buffer."
                )
        else:
            raise ValueError(f"Unsupported array dimension: ndim={samples.ndim}; expected 1D or 2D (N, 1).")

        # Ensure float32 dtype
        if data.dtype != np.float32:
            data = data.astype(np.float32)

        num_samples = len(data)

        with self._lock:
            self._write_count += 1

            # 2. Generation & Discontinuity Accounting
            if is_discontinuous:
                self._has_discontinuity = True
                self._discontinuity_count += 1
                logger.debug("Discontinuity flagged on ring buffer write.")

            if generation is not None:
                if self._active_generation is not None and generation != self._active_generation:
                    self._has_discontinuity = True
                    self._discontinuity_count += 1
                    logger.info(
                        f"Stream generation changed from {self._active_generation} to {generation}; "
                        f"discontinuity flagged."
                    )
                self._active_generation = generation

            # 3. Handle writes larger than total capacity
            # If input exceeds capacity, only the trailing `capacity` samples survive.
            if num_samples >= self.capacity:
                effective_data = data[-self.capacity:]
                # Overwrite entire buffer
                self._buffer[:] = effective_data
                self._write_pos = 0
                self._total_overwritten += (self._total_written + num_samples - self.capacity) if self._total_written < self.capacity else num_samples
                self._total_written += num_samples
                return num_samples

            # 4. Modulo Slicing Write (No np.roll)
            first_chunk_len = min(num_samples, self.capacity - self._write_pos)
            second_chunk_len = num_samples - first_chunk_len

            # First slice: from _write_pos to end of physical array
            self._buffer[self._write_pos : self._write_pos + first_chunk_len] = data[:first_chunk_len]

            # Second slice: wrapped around to beginning of array
            if second_chunk_len > 0:
                self._buffer[0 : second_chunk_len] = data[first_chunk_len:]
                self._write_pos = second_chunk_len
            else:
                self._write_pos = (self._write_pos + first_chunk_len) % self.capacity

            # 5. Counter Updates
            prior_written = self._total_written
            self._total_written += num_samples
            if self._total_written > self.capacity:
                new_overwritten = max(0, self._total_written - max(prior_written, self.capacity))
                self._total_overwritten += new_overwritten

            return num_samples

    def write_chunk(self, chunk: object) -> int:
        """Convenience method to ingest a `StreamChunk` from `PersistentAudioStream`.

        Inspects chunk sequence, generation, and driver discontinuity flags.
        """
        data = getattr(chunk, "data", None)
        if data is None:
            raise ValueError("Object passed to write_chunk must have a 'data' attribute.")

        gen = getattr(chunk, "generation", None)
        seq = getattr(chunk, "sequence", None)
        driver_disc = getattr(chunk, "driver_discontinuity", False)

        with self._lock:
            # Check for sequence gap within the same generation
            is_discontinuous = driver_disc
            if (
                seq is not None
                and self._last_sequence is not None
                and gen == self._active_generation
                and seq != self._last_sequence + 1
            ):
                is_discontinuous = True
                logger.warning(
                    f"Sequence gap detected: expected seq {self._last_sequence + 1}, got {seq}."
                )

            written = self.write(data, generation=gen, is_discontinuous=is_discontinuous)
            self._last_sequence = seq
            return written

    # -------------------------------------------------------------------------
    # Snapshot / Extraction Operations
    # -------------------------------------------------------------------------

    def get_snapshot(self, num_samples: Optional[int] = None) -> np.ndarray:
        """Extracts an immutable, chronologically ordered audio snapshot (oldest to newest).

        Args:
            num_samples: Exact number of recent samples to extract.
                         If None, extracts all available samples up to capacity.
                         Must be in range [1, capacity] if specified.

        Returns:
            1D float32 NumPy array containing requested samples ordered chronologically.
            If buffer is empty, returns an empty array `np.array([], dtype=np.float32)`.

        Raises:
            ValueError: If num_samples is <= 0 or exceeds buffer capacity.
        """
        with self._lock:
            self._snapshot_count += 1

            # 1. Parameter Validation
            if num_samples is not None:
                if not isinstance(num_samples, int) or num_samples <= 0:
                    raise ValueError(f"Requested sample count must be a positive integer, got: {num_samples}")
                if num_samples > self.capacity:
                    raise ValueError(
                        f"Requested sample count ({num_samples}) exceeds buffer capacity ({self.capacity})."
                    )

            available = self.available_samples
            if available == 0:
                return np.array([], dtype=np.float32)

            if num_samples is None:
                requested = available
            else:
                # Clamp to available samples if fewer written than requested
                requested = min(num_samples, available)

            if requested == 0:
                return np.array([], dtype=np.float32)

            # The most recent sample written is at (self._write_pos - 1) % self.capacity.
            # The oldest sample in this requested window begins at:
            start_pos = (self._write_pos - requested) % self.capacity

            # Extract samples chronologically:
            if start_pos + requested <= self.capacity:
                # Contiguous slice without wrapping
                snapshot = self._buffer[start_pos : start_pos + requested].copy()
            else:
                # Wraps around physical array boundary
                first_part_len = self.capacity - start_pos
                second_part_len = requested - first_part_len

                snapshot = np.empty(requested, dtype=np.float32)
                snapshot[:first_part_len] = self._buffer[start_pos:]
                snapshot[first_part_len:] = self._buffer[:second_part_len]

            # Mark snapshot read-only for thread safety
            snapshot.flags.writeable = False
            return snapshot

    def get_recent_samples(self, num_samples: int) -> np.ndarray:
        """Alias for `get_snapshot(num_samples)`."""
        return self.get_snapshot(num_samples=num_samples)

    # -------------------------------------------------------------------------
    # Maintenance & Reset
    # -------------------------------------------------------------------------

    def clear_discontinuity(self):
        """Clears the discontinuity flag (e.g. after deliberate rearm or epoch sync)."""
        with self._lock:
            self._has_discontinuity = False

    def reset(self, clear_data: bool = True):
        """Resets buffer pointers, counters, and discontinuity flags.

        Args:
            clear_data: If True, zeroes out the pre-allocated memory array.
        """
        with self._lock:
            self._write_pos = 0
            self._total_written = 0
            self._total_overwritten = 0
            self._has_discontinuity = False
            self._active_generation = None
            self._last_sequence = None

            if clear_data:
                self._buffer.fill(0.0)

            logger.debug("AudioRingBuffer reset.")
