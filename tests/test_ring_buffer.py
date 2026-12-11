"""Automated Synthetic Unit Tests for AudioRingBuffer.

Tests cover:
1. Construction defaults, capacity validation, and zero hardware side effects.
2. Empty buffer snapshot behavior.
3. Writes smaller than capacity.
4. Writes exactly equal to capacity.
5. Single wraparound with strict chronological ordering.
6. Multiple wraparounds over full capacity.
7. Writes larger than capacity in a single call.
8. Recent-N-sample extraction.
9. Recent-N-sample extraction crossing wrap boundaries.
10. Requests when fewer samples exist than requested (clamping).
11. Invalid input rejection (empty array, multichannel, 3D, invalid bounds).
12. 2D single-column normalization and dtype conversions.
13. Reset behavior and counter clearing.
14. Discontinuity and generation change detection.
15. write_chunk sequence gap and driver discontinuity tracking.
16. Multi-threaded concurrent write and snapshot safety.
17. Snapshot array immutability.

Author: Senior Python Audio-Systems Engineer
Milestone: Milestone 2
"""

from pathlib import Path
import sys
import threading
import time
import unittest
import numpy as np

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audio.persistent_stream import StreamChunk
from src.audio.ring_buffer import AudioRingBuffer, DEFAULT_RING_BUFFER_CAPACITY


class TestAudioRingBuffer(unittest.TestCase):
    """Test suite for AudioRingBuffer circular buffering and snapshot extractions."""

    def test_01_construction_defaults_and_no_hardware(self):
        """Verify initialization allocates memory without audio hardware dependencies."""
        buf = AudioRingBuffer()
        self.assertEqual(buf.capacity, DEFAULT_RING_BUFFER_CAPACITY)
        self.assertEqual(buf.capacity, 40000)
        self.assertEqual(buf.available_samples, 0)
        self.assertEqual(buf.total_written, 0)
        self.assertEqual(buf.total_overwritten, 0)
        self.assertFalse(buf.is_full)
        self.assertFalse(buf.has_discontinuity)

        # Invalid capacity
        with self.assertRaises(ValueError):
            AudioRingBuffer(capacity=0)
        with self.assertRaises(ValueError):
            AudioRingBuffer(capacity=-100)
        with self.assertRaises(ValueError):
            AudioRingBuffer(capacity="invalid")  # type: ignore

    def test_02_empty_buffer_snapshot(self):
        """Verify get_snapshot on empty buffer returns an empty 1D float32 array."""
        buf = AudioRingBuffer(capacity=100)
        snap = buf.get_snapshot()
        self.assertEqual(len(snap), 0)
        self.assertEqual(snap.dtype, np.float32)
        self.assertEqual(snap.shape, (0,))

    def test_03_write_smaller_than_capacity(self):
        """Verify writing fewer samples than capacity stores all samples in order."""
        buf = AudioRingBuffer(capacity=100)
        data = np.arange(40, dtype=np.float32)
        written = buf.write(data)
        self.assertEqual(written, 40)
        self.assertEqual(buf.available_samples, 40)
        self.assertEqual(buf.total_written, 40)
        self.assertEqual(buf.total_overwritten, 0)
        self.assertFalse(buf.is_full)

        snap = buf.get_snapshot()
        self.assertEqual(len(snap), 40)
        np.testing.assert_array_equal(snap, data)

    def test_04_write_exactly_equal_to_capacity(self):
        """Verify writing exactly capacity fills buffer without overwriting."""
        buf = AudioRingBuffer(capacity=10)
        data = np.arange(10, dtype=np.float32)
        written = buf.write(data)
        self.assertEqual(written, 10)
        self.assertEqual(buf.available_samples, 10)
        self.assertEqual(buf.total_written, 10)
        self.assertEqual(buf.total_overwritten, 0)
        self.assertTrue(buf.is_full)

        snap = buf.get_snapshot()
        np.testing.assert_array_equal(snap, data)

    def test_05_single_wraparound_chronological_order(self):
        """Verify single wrap-around drops oldest samples and maintains chronological order."""
        buf = AudioRingBuffer(capacity=10)
        # Write 7 samples: [0, 1, 2, 3, 4, 5, 6]
        buf.write(np.arange(7, dtype=np.float32))
        self.assertEqual(buf.available_samples, 7)

        # Write 5 more samples: [7, 8, 9, 10, 11]
        # Total written = 12. Overwritten = 2.
        # Overwritten: 0, 1. Surviving: [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
        buf.write(np.arange(7, 12, dtype=np.float32))
        self.assertEqual(buf.available_samples, 10)
        self.assertEqual(buf.total_written, 12)
        self.assertEqual(buf.total_overwritten, 2)
        self.assertTrue(buf.is_full)

        snap = buf.get_snapshot()
        self.assertEqual(len(snap), 10)
        expected = np.arange(2, 12, dtype=np.float32)
        np.testing.assert_array_equal(snap, expected)

    def test_06_multiple_wraparounds(self):
        """Verify multiple full wrap-arounds retain only the most recent capacity samples."""
        buf = AudioRingBuffer(capacity=5)
        # Write 23 samples: 0 through 22
        for i in range(23):
            buf.write(np.array([float(i)], dtype=np.float32))

        self.assertEqual(buf.available_samples, 5)
        self.assertEqual(buf.total_written, 23)
        self.assertEqual(buf.total_overwritten, 18)

        snap = buf.get_snapshot()
        expected = np.array([18.0, 19.0, 20.0, 21.0, 22.0], dtype=np.float32)
        np.testing.assert_array_equal(snap, expected)

    def test_07_write_larger_than_capacity_in_single_call(self):
        """Verify single write larger than capacity keeps the trailing capacity samples."""
        buf = AudioRingBuffer(capacity=10)
        data = np.arange(25, dtype=np.float32)
        written = buf.write(data)
        self.assertEqual(written, 25)
        self.assertEqual(buf.available_samples, 10)
        self.assertEqual(buf.total_written, 25)
        self.assertEqual(buf.total_overwritten, 15)

        snap = buf.get_snapshot()
        expected = np.arange(15, 25, dtype=np.float32)
        np.testing.assert_array_equal(snap, expected)

    def test_08_recent_n_samples_snapshot(self):
        """Verify requesting recent N samples returns exactly the latest N samples."""
        buf = AudioRingBuffer(capacity=20)
        buf.write(np.arange(10, dtype=np.float32))  # [0..9]

        recent_4 = buf.get_snapshot(num_samples=4)
        self.assertEqual(len(recent_4), 4)
        np.testing.assert_array_equal(recent_4, np.array([6.0, 7.0, 8.0, 9.0], dtype=np.float32))

    def test_09_recent_n_samples_crossing_wrap_boundary(self):
        """Verify recent N samples extraction correctly splices across circular wrap boundary."""
        buf = AudioRingBuffer(capacity=10)
        buf.write(np.arange(8, dtype=np.float32))       # [0..7], write_pos = 8
        buf.write(np.arange(8, 12, dtype=np.float32))   # [8..11], wraps: overwrites 0, 1. write_pos = 2

        # Surviving in buffer: [2..11]. Most recent 5 are [7, 8, 9, 10, 11]
        recent_5 = buf.get_snapshot(num_samples=5)
        self.assertEqual(len(recent_5), 5)
        expected = np.array([7.0, 8.0, 9.0, 10.0, 11.0], dtype=np.float32)
        np.testing.assert_array_equal(recent_5, expected)

    def test_10_requests_when_fewer_samples_than_requested(self):
        """Verify requesting more samples than available clamps cleanly to available count."""
        buf = AudioRingBuffer(capacity=20)
        buf.write(np.arange(5, dtype=np.float32))  # Only 5 samples available

        snap = buf.get_snapshot(num_samples=15)
        self.assertEqual(len(snap), 5)
        np.testing.assert_array_equal(snap, np.arange(5, dtype=np.float32))

    def test_11_invalid_inputs_rejected(self):
        """Verify invalid shapes, dtypes, and out-of-range sample requests raise ValueError."""
        buf = AudioRingBuffer(capacity=100)

        # Empty array
        with self.assertRaises(ValueError):
            buf.write(np.array([], dtype=np.float32))

        # Multichannel array
        with self.assertRaises(ValueError):
            buf.write(np.zeros((10, 2), dtype=np.float32))

        # 3D array
        with self.assertRaises(ValueError):
            buf.write(np.zeros((1, 10, 1), dtype=np.float32))

        # Snapshot requests
        with self.assertRaises(ValueError):
            buf.get_snapshot(num_samples=0)
        with self.assertRaises(ValueError):
            buf.get_snapshot(num_samples=-5)
        with self.assertRaises(ValueError):
            buf.get_snapshot(num_samples=101)  # Exceeds capacity

    def test_12_2d_single_column_and_dtype_conversion(self):
        """Verify 2D (N, 1) single-channel is squeezed and int16 is converted to float32."""
        buf = AudioRingBuffer(capacity=50)
        data_2d = np.array([[1], [2], [3]], dtype=np.int16)
        written = buf.write(data_2d)
        self.assertEqual(written, 3)

        snap = buf.get_snapshot()
        self.assertEqual(snap.ndim, 1)
        self.assertEqual(snap.dtype, np.float32)
        np.testing.assert_array_equal(snap, np.array([1.0, 2.0, 3.0], dtype=np.float32))

    def test_13_reset_behavior_and_counter_clearing(self):
        """Verify reset() zeroes out pointers, counters, and stored memory."""
        buf = AudioRingBuffer(capacity=20)
        buf.write(np.arange(25, dtype=np.float32), generation=1, is_discontinuous=True)
        self.assertTrue(buf.has_discontinuity)
        self.assertEqual(buf.available_samples, 20)

        buf.reset(clear_data=True)
        self.assertEqual(buf.available_samples, 0)
        self.assertEqual(buf.total_written, 0)
        self.assertEqual(buf.total_overwritten, 0)
        self.assertFalse(buf.has_discontinuity)
        self.assertIsNone(buf.get_metrics().active_generation)
        self.assertEqual(len(buf.get_snapshot()), 0)

    def test_14_discontinuity_and_generation_tracking(self):
        """Verify generation changes and discontinuity flags are tracked correctly."""
        buf = AudioRingBuffer(capacity=100)

        # Write in generation 1
        buf.write(np.ones(10, dtype=np.float32), generation=1)
        self.assertFalse(buf.has_discontinuity)
        self.assertEqual(buf.get_metrics().active_generation, 1)

        # Write in same generation
        buf.write(np.ones(10, dtype=np.float32), generation=1)
        self.assertFalse(buf.has_discontinuity)

        # Write in generation 2 -> flags discontinuity
        buf.write(np.ones(10, dtype=np.float32), generation=2)
        self.assertTrue(buf.has_discontinuity)
        self.assertEqual(buf.get_metrics().discontinuity_count, 1)
        self.assertEqual(buf.get_metrics().active_generation, 2)

        # Clear discontinuity
        buf.clear_discontinuity()
        self.assertFalse(buf.has_discontinuity)

        # Explicit discontinuity flag
        buf.write(np.ones(10, dtype=np.float32), is_discontinuous=True)
        self.assertTrue(buf.has_discontinuity)

    def test_15_write_chunk_sequence_gap_detection(self):
        """Verify write_chunk detects sequence gaps and driver flags on StreamChunk."""
        buf = AudioRingBuffer(capacity=2000)

        # Sequential chunks
        chunk0 = StreamChunk(
            data=np.ones(512, dtype=np.float32),
            generation=0,
            sequence=0,
            delivered_frame_start=0,
            delivered_frame_end=512,
        )
        chunk1 = StreamChunk(
            data=np.ones(512, dtype=np.float32),
            generation=0,
            sequence=1,
            delivered_frame_start=512,
            delivered_frame_end=1024,
        )
        buf.write_chunk(chunk0)
        self.assertFalse(buf.has_discontinuity)
        buf.write_chunk(chunk1)
        self.assertFalse(buf.has_discontinuity)

        # Sequence gap: seq 4 instead of seq 2
        chunk_gap = StreamChunk(
            data=np.ones(512, dtype=np.float32),
            generation=0,
            sequence=4,
            delivered_frame_start=2048,
            delivered_frame_end=2560,
        )
        buf.write_chunk(chunk_gap)
        self.assertTrue(buf.has_discontinuity)

    def test_16_snapshot_immutability(self):
        """Verify snapshot arrays are marked read-only to prevent caller memory corruption."""
        buf = AudioRingBuffer(capacity=10)
        buf.write(np.ones(10, dtype=np.float32))
        snap = buf.get_snapshot()
        self.assertFalse(snap.flags.writeable)
        with self.assertRaises(ValueError):
            snap[0] = 999.0

    def test_17_concurrent_write_and_snapshot_safety(self):
        """Verify multi-threaded producer writes and consumer snapshots do not deadlock or crash."""
        buf = AudioRingBuffer(capacity=1000)
        stop_event = threading.Event()
        errors: list[Exception] = []

        def producer():
            counter = 0
            while not stop_event.is_set():
                try:
                    data = np.ones(128, dtype=np.float32) * (counter % 100)
                    buf.write(data)
                    counter += 1
                except Exception as e:
                    errors.append(e)
                    break

        def consumer():
            while not stop_event.is_set():
                try:
                    snap = buf.get_snapshot(num_samples=256)
                    # Verify shape and non-empty when written
                    if buf.available_samples >= 256:
                        self.assertEqual(len(snap), 256)
                except Exception as e:
                    errors.append(e)
                    break

        prod_thread = threading.Thread(target=producer, daemon=True)
        cons_thread = threading.Thread(target=consumer, daemon=True)

        prod_thread.start()
        cons_thread.start()

        # Run concurrent stress for 100 ms
        time.sleep(0.1)
        stop_event.set()

        prod_thread.join(timeout=1.0)
        cons_thread.join(timeout=1.0)

        self.assertEqual(len(errors), 0, f"Concurrent execution produced errors: {errors}")
        self.assertGreater(buf.total_written, 0)


if __name__ == "__main__":
    unittest.main()
