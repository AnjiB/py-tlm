"""BPE (byte-pair encoding) on characters: learn common pieces of words, and turn text into piece IDs and back.

How it learns, in plain words:
  1. Cut the text into chunks: a word with the space in front of it (" Alice"), a run of
     punctuation (", "), or a run of spaces / new lines. Pieces never cross a chunk.
  2. Start with every chunk as single characters: " Alice" → " " "A" "l" "i" "c" "e".
  3. Count every pair of neighbours in all chunks (weighted by how often the chunk appears).
  4. Glue the most common pair into one new piece, everywhere. That is one "merge".
  5. Repeat steps 3–4 as many times as you like (the number of merges).

The vocabulary is the starting characters (IDs 0, 1, …, sorted, as in the character model)
followed by one new piece per merge, in the order they were learned.

Nothing is lost: joining the pieces back gives exactly the original text, spaces and new lines included.
"""

import json
import re
from collections import Counter
from itertools import pairwise
from pathlib import Path

# A chunk: " word", " punctuation", or a run of spaces / new lines. Together they cover every
# character, so "".join(chunks) == text.
CHUNK_RE = re.compile(r" ?\w+| ?[^\w\s]+|\s+")


def chunks(text: str) -> list[str]:
    return CHUNK_RE.findall(text)


def merge_pair(pieces: list[str], pair: tuple[str, str]) -> list[str]:
    """Glue every neighbouring (a, b) in pieces into ab, left to right."""
    out, i = [], 0
    while i < len(pieces):
        if i + 1 < len(pieces) and (pieces[i], pieces[i + 1]) == pair:
            out.append(pieces[i] + pieces[i + 1])
            i += 2
        else:
            out.append(pieces[i])
            i += 1
    return out


def count_pairs(split: dict[str, list[str]], chunk_counts: Counter[str]) -> Counter[tuple[str, str]]:
    """How often each pair of neighbours appears, over the whole text."""
    pair_counts: Counter[tuple[str, str]] = Counter()
    for chunk, pieces in split.items():
        for a, b in pairwise(pieces):
            pair_counts[(a, b)] += chunk_counts[chunk]
    return pair_counts


def train(text: str, num_merges: int) -> tuple[list[tuple[str, str]], list[int]]:
    """Learn num_merges merges from text. → (merges in learned order, how often each pair was seen)."""
    chunk_counts = Counter(chunks(text))
    split = {c: list(c) for c in chunk_counts}
    merges, seen = [], []
    for _ in range(num_merges):
        pair_counts = count_pairs(split, chunk_counts)
        if not pair_counts:
            break  # every chunk is already one piece
        # most common pair; ties broken by the pair itself, so the result never depends on dict order
        best, n = max(pair_counts.items(), key=lambda kv: (kv[1], kv[0]))
        merges.append(best)
        seen.append(n)
        split = {c: merge_pair(p, best) for c, p in split.items()}
    return merges, seen


class BPE:
    """A trained tokenizer: the starting characters + the merges."""

    def __init__(self, chars: list[str], merges: list[tuple[str, str]]):
        self.chars = sorted(chars)
        self.merges = [tuple(m) for m in merges]
        self.pieces = self.chars + [a + b for a, b in self.merges]  # ID → piece
        if len(set(self.pieces)) != len(self.pieces):
            raise ValueError("a merge made a piece that already exists")
        self.piece_to_id = {p: i for i, p in enumerate(self.pieces)}
        self.rank = {m: i for i, m in enumerate(self.merges)}  # earlier merge = applied first
        self.cache: dict[str, list[int]] = {}

    def __len__(self) -> int:
        return len(self.pieces)

    def split_chunk(self, chunk: str) -> list[str]:
        """One chunk → pieces, applying the merges in the order they were learned."""
        pieces = list(chunk)
        while len(pieces) > 1:
            ranked = [(self.rank[p], p) for p in pairwise(pieces) if p in self.rank]
            if not ranked:
                break
            pieces = merge_pair(pieces, min(ranked)[1])
        return pieces

    def encode(self, text: str) -> list[int]:
        unknown = set(text) - set(self.chars)
        if unknown:
            raise KeyError(f"not in the vocabulary: {''.join(sorted(unknown))!r}")
        ids: list[int] = []
        for chunk in chunks(text):
            if chunk not in self.cache:
                self.cache[chunk] = [self.piece_to_id[p] for p in self.split_chunk(chunk)]
            ids += self.cache[chunk]
        return ids

    def decode(self, ids: list[int]) -> str:
        return "".join(self.pieces[i] for i in ids)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"chars": self.chars, "merges": self.merges}, ensure_ascii=False, indent=1),
                        encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "BPE":
        if not path.exists():
            raise SystemExit(f"{path} not found: run bpe/step1_bpe_tokenizer.py first")
        saved = json.loads(path.read_text(encoding="utf-8"))
        return cls(saved["chars"], [tuple(m) for m in saved["merges"]])
