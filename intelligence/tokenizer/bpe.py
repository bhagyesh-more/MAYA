"""MAYA Native Byte-Level BPE Tokenizer.

Pure Python implementation with:
- Lossless UTF-8 byte-level fallback (handles English, Hindi, Marathi, and symbols with zero <unk> loss)
- Dedicated MAYA special control tokens for chat roles, tool calls, and memory context
- Deterministic training, encoding, decoding, token counting, and JSON serialization
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


SPECIAL_TOKENS: Tuple[str, ...] = (
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|unk|>",
    "<|sys|>",
    "<|usr|>",
    "<|ast|>",
    "<|tool|>",
    "<|/tool|>",
    "<|obs|>",
    "<|mem|>",
)


@dataclass
class MayaBPETokenizer:
    """Self-contained byte-level BPE tokenizer owned by MAYA."""

    vocab: Dict[str, int] = field(default_factory=dict)
    merges: List[Tuple[int, int]] = field(default_factory=list)
    _id_to_bytes: Dict[int, bytes] = field(default_factory=dict, repr=False)
    _special_ids: Dict[str, int] = field(default_factory=dict, repr=False)
    _id_to_special: Dict[int, str] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if not self.vocab:
            self._init_base_vocab()
        else:
            self._rebuild_caches()

    def _init_base_vocab(self) -> None:
        self.vocab = {}
        self.merges = []
        # 1. Special tokens at IDs 0..N-1
        for idx, tok in enumerate(SPECIAL_TOKENS):
            self.vocab[tok] = idx
        # 2. All 256 raw UTF-8 byte tokens
        offset = len(SPECIAL_TOKENS)
        for b in range(256):
            self.vocab[f"<byte:{b:02x}>"] = offset + b
        self._rebuild_caches()

    def _rebuild_caches(self) -> None:
        self._special_ids = {}
        self._id_to_special = {}
        self._id_to_bytes = {}

        for tok, idx in self.vocab.items():
            if tok in SPECIAL_TOKENS:
                self._special_ids[tok] = idx
                self._id_to_special[idx] = tok
            elif tok.startswith("<byte:") and tok.endswith(">"):
                b_val = int(tok[6:-1], 16)
                self._id_to_bytes[idx] = bytes([b_val])

        # Reconstruct merged token byte sequences in merge order
        next_id = len(SPECIAL_TOKENS) + 256
        for left, right in self.merges:
            if left in self._id_to_bytes and right in self._id_to_bytes:
                self._id_to_bytes[next_id] = self._id_to_bytes[left] + self._id_to_bytes[right]
            next_id += 1

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @property
    def pad_id(self) -> int:
        return self._special_ids["<|pad|>"]

    @property
    def bos_id(self) -> int:
        return self._special_ids["<|bos|>"]

    @property
    def eos_id(self) -> int:
        return self._special_ids["<|eos|>"]

    def token_id(self, special_token: str) -> int:
        return self._special_ids[special_token]

    def train(self, texts: Sequence[str], target_vocab_size: int = 512, min_frequency: int = 2) -> None:
        """Trains BPE merge rules from raw Unicode texts on top of the 256 byte base."""
        self._init_base_vocab()
        base_size = len(self.vocab)
        if target_vocab_size <= base_size:
            return

        # Convert each text into initial byte-token ID sequences
        corpus_seqs: List[List[int]] = []
        byte_offset = len(SPECIAL_TOKENS)
        for t in texts:
            if not t:
                continue
            raw = t.encode("utf-8")
            corpus_seqs.append([byte_offset + b for b in raw])

        num_merges = target_vocab_size - base_size
        for _ in range(num_merges):
            pair_counts: Counter[Tuple[int, int]] = Counter()
            for seq in corpus_seqs:
                for i in range(len(seq) - 1):
                    pair_counts[(seq[i], seq[i + 1])] += 1

            if not pair_counts:
                break
            best_pair, best_freq = pair_counts.most_common(1)[0]
            if best_freq < min_frequency:
                break

            new_id = len(self.vocab)
            merged_bytes = self._id_to_bytes[best_pair[0]] + self._id_to_bytes[best_pair[1]]
            tok_key = f"<bpe:{new_id}:{merged_bytes.hex()}>"
            self.vocab[tok_key] = new_id
            self.merges.append(best_pair)
            self._id_to_bytes[new_id] = merged_bytes

            # Apply merge across corpus sequences
            updated: List[List[int]] = []
            a, b = best_pair
            for seq in corpus_seqs:
                new_seq: List[int] = []
                i = 0
                n = len(seq)
                while i < n:
                    if i < n - 1 and seq[i] == a and seq[i + 1] == b:
                        new_seq.append(new_id)
                        i += 2
                    else:
                        new_seq.append(seq[i])
                        i += 1
                updated.append(new_seq)
            corpus_seqs = updated

    def _encode_plain_segment(self, text: str) -> List[int]:
        if not text:
            return []
        byte_offset = len(SPECIAL_TOKENS)
        ids = [byte_offset + b for b in text.encode("utf-8")]
        if not self.merges:
            return ids

        merge_rank = {pair: len(SPECIAL_TOKENS) + 256 + idx for idx, pair in enumerate(self.merges)}
        while len(ids) >= 2:
            best_idx = -1
            best_rank = None
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                rank = merge_rank.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_idx = i
            if best_idx < 0 or best_rank is None:
                break
            ids = ids[:best_idx] + [best_rank] + ids[best_idx + 2 :]
        return ids

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        """Encodes text (preserving special control tokens) into integer token IDs."""
        out: List[int] = [self.bos_id] if add_bos else []
        remaining = text or ""
        while remaining:
            earliest_pos = -1
            earliest_tok = ""
            for sp in SPECIAL_TOKENS:
                pos = remaining.find(sp)
                if pos != -1 and (earliest_pos == -1 or pos < earliest_pos):
                    earliest_pos = pos
                    earliest_tok = sp
            if earliest_pos == -1:
                out.extend(self._encode_plain_segment(remaining))
                break
            if earliest_pos > 0:
                out.extend(self._encode_plain_segment(remaining[:earliest_pos]))
            out.append(self._special_ids[earliest_tok])
            remaining = remaining[earliest_pos + len(earliest_tok) :]
        if add_eos:
            out.append(self.eos_id)
        return out

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        """Decodes token IDs back into lossless UTF-8 Unicode text."""
        parts: List[str] = []
        byte_buf = bytearray()

        def _flush_bytes() -> None:
            if byte_buf:
                parts.append(bytes(byte_buf).decode("utf-8", errors="replace"))
                byte_buf.clear()

        for tid in token_ids:
            if tid in self._id_to_special:
                _flush_bytes()
                if not skip_special_tokens:
                    parts.append(self._id_to_special[tid])
            elif tid in self._id_to_bytes:
                byte_buf.extend(self._id_to_bytes[tid])
        _flush_bytes()
        return "".join(parts)

    def count_tokens(self, text: str) -> int:
        return len(self.encode(text))

    def save(self, path: Path) -> str:
        """Saves tokenizer vocab and merges to JSON and returns its SHA-256 hex digest."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "maya-bpe-v1",
            "special_tokens": list(SPECIAL_TOKENS),
            "vocab": self.vocab,
            "merges": [[a, b] for a, b in self.merges],
        }
        raw_bytes = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        path.write_bytes(raw_bytes)
        return hashlib.sha256(raw_bytes).hexdigest()

    @classmethod
    def load(cls, path: Path) -> "MayaBPETokenizer":
        data = json.loads(path.read_text(encoding="utf-8"))
        merges = [(int(a), int(b)) for a, b in data.get("merges", [])]
        return cls(vocab=data["vocab"], merges=merges)
