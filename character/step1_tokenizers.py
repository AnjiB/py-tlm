"""Step 1: split Alice in Wonderland into tokens four different ways.

For each tokenizer we print:
  - the vocabulary (unique tokens, each with an ID = order it was first seen)
  - the book rewritten as IDs (with repeats)
  - one sample sentence, as tokens and as IDs
"""

import itertools
import re
import sys
from collections import Counter
from pathlib import Path

import tiktoken

from common.config import DATA
from common.data import load_book

DEFAULT_BOOK = DATA / "alice.txt"
SAMPLE = "Alice was beginning to get very tired of sitting by her sister on the bank."


def build_vocab(tokens: list[str]) -> dict[str, int]:
    """Each unique token gets the next free ID, in the order it is first seen."""
    vocab: dict[str, int] = {}
    for tok in tokens:
        if tok not in vocab:
            vocab[tok] = len(vocab)
    return vocab


def show(name: str, vocab: dict[str, int], book_tokens: list[str], sample_tokens: list[str]) -> None:
    book_ids = [vocab[t] for t in book_tokens]
    sample_ids = [vocab[t] for t in sample_tokens]
    first = list(vocab.items())[:12]
    common = Counter(book_tokens).most_common(8)

    print("=" * 70)
    print(name)
    print("=" * 70)
    print(f"Vocabulary size (unique tokens) : {len(vocab):,}")
    print(f"Book length (tokens, repeats)   : {len(book_ids):,}")
    print(f"First vocabulary entries (ID→token): {', '.join(f'{i}→{t!r}' for t, i in first)}")
    print(f"Most common tokens              : {', '.join(f'{t!r}×{n}' for t, n in common)}")
    print(f"Book as IDs (first 20)          : {book_ids[:20]}")
    print(f"Sample tokens : {sample_tokens}")
    print(f"Sample IDs    : {sample_ids}")
    print()


# ---------- 1. Character tokenizer: every character is a token ----------
def char_tokenize(text: str) -> list[str]:
    return list(text)


def char_tokens_and_vocab(book: str) -> tuple[list[str], dict[str, int]]:
    """Split the whole book into single characters and build its vocabulary.

    Returns two things:
      - book_tokens: every character of the book, in order, with repeats
        ("the" -> ["t", "h", "e"]).
      - vocab: each unique character mapped to an ID. The ID is the order in
        which the character first appears in the book (the first character
        gets 0, the next new one 1, ...). It is not how often it appears.
    """
    book_tokens = char_tokenize(book)
    return book_tokens, build_vocab(book_tokens)


# ---------- 2. Word tokenizer: words and punctuation marks ----------
WORD_RE = re.compile(r"\w+|[^\w\s]")


def word_tokenize(text: str) -> list[str]:
    return WORD_RE.findall(text)


def word_tokens_and_vocab(book: str) -> tuple[list[str], dict[str, int]]:
    """Split the whole book into words and punctuation marks and build its vocabulary.

    Returns two things:
      - book_tokens: every word and punctuation mark of the book, in order, with
        repeats ("Hello, Alice!" -> ["Hello", ",", "Alice", "!"]). Spaces are dropped.
      - vocab: each unique word or mark mapped to an ID. The ID is the order in
        which it first appears in the book, not how often it appears.
    """
    book_tokens = word_tokenize(book)
    return book_tokens, build_vocab(book_tokens)


# ---------- 3. Our own BPE, trained on Alice ----------
def train_bpe(text: str, num_merges: int) -> list[tuple[str, str]]:
    """Start from characters, then repeatedly glue together the most common neighbouring pair."""
    word_counts = Counter(word_tokenize(text))
    words = {w: list(w) for w in word_counts}  # "cat" -> ["c", "a", "t"]
    merges: list[tuple[str, str]] = []

    for _ in range(num_merges):
        pair_counts: Counter[tuple[str, str]] = Counter()
        for w, pieces in words.items():
            for a, b in itertools.pairwise(pieces):
                pair_counts[(a, b)] += word_counts[w]
        if not pair_counts:
            break
        best = pair_counts.most_common(1)[0][0]
        merges.append(best)
        for w, pieces in words.items():
            words[w] = merge_pair(pieces, best)
    return merges


def merge_pair(pieces: list[str], pair: tuple[str, str]) -> list[str]:
    out, i = [], 0
    while i < len(pieces):
        if i + 1 < len(pieces) and (pieces[i], pieces[i + 1]) == pair:
            out.append(pieces[i] + pieces[i + 1])
            i += 2
        else:
            out.append(pieces[i])
            i += 1
    return out


def bpe_tokenize(text: str, merges: list[tuple[str, str]]) -> list[str]:
    cache: dict[str, list[str]] = {}
    tokens: list[str] = []
    for word in word_tokenize(text):
        if word not in cache:
            pieces = list(word)
            for pair in merges:
                pieces = merge_pair(pieces, pair)
            cache[word] = pieces
        tokens.extend(cache[word])
    return tokens


def bpe_tokens_and_vocab(book: str, merges: list[tuple[str, str]]) -> tuple[list[str], dict[str, int]]:
    """Split the whole book into BPE pieces and build its vocabulary.

    Each word starts as single characters, then the learned merges glue
    common pairs back together ("beginning" -> ["begin", "ning"]).

    Returns two things:
      - book_tokens: every BPE piece of the book, in order, with repeats.
      - vocab: each unique piece mapped to an ID. The ID is the order in which
        the piece first appears in the book, not how often it appears.
    """
    book_tokens = bpe_tokenize(book, merges)
    return book_tokens, build_vocab(book_tokens)


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_BOOK
    book = load_book(path)
    print(f"Book: {path.name}, {len(book):,} characters, {len(book.split()):,} words\n")

    # 1. Characters
    book_tokens, char_vocab = char_tokens_and_vocab(book)
    show("1. CHARACTER tokenizer", char_vocab, book_tokens, char_tokenize(SAMPLE))

    # 2. Words
    book_tokens, word_vocab = word_tokens_and_vocab(book)
    show("2. WORD tokenizer", word_vocab, book_tokens, word_tokenize(SAMPLE))

    # 3. BPE trained on this book
    merges = train_bpe(book, num_merges=500)
    print("BPE: first 15 merges it learned (most common pairs first):")
    for n, (a, b) in enumerate(merges[:15], 1):
        print(f"  {n:2}. {a!r} + {b!r} → {a + b!r}")
    print()
    book_tokens, bpe_vocab = bpe_tokens_and_vocab(book, merges)
    show("3. BPE tokenizer (500 merges, trained on Alice)", bpe_vocab, book_tokens,
         bpe_tokenize(SAMPLE, merges))

    # 4. GPT-2's real tokenizer (its own fixed vocabulary of 50,257 tokens)
    enc = tiktoken.get_encoding("gpt2")
    book_ids = enc.encode(book)
    sample_ids = enc.encode(SAMPLE)
    print("=" * 70)
    print("4. GPT-2 tokenizer (BPE trained by OpenAI on web text)")
    print("=" * 70)
    print(f"Vocabulary size (fixed)         : {enc.n_vocab:,}")
    print(f"Unique tokens used by Alice     : {len(set(book_ids)):,}")
    print(f"Book length (tokens, repeats)   : {len(book_ids):,}")
    print(f"Book as IDs (first 20)          : {book_ids[:20]}")
    print(f"Sample tokens : {[enc.decode([i]) for i in sample_ids]}")
    print(f"Sample IDs    : {sample_ids}")
    print()

    # The full vocabulary (token → ID) of every tokenizer
    print_vocab("1. CHARACTER vocabulary", char_vocab)
    print_vocab("2. WORD vocabulary", word_vocab)
    print_vocab("3. BPE vocabulary", bpe_vocab)
    print_vocab("4. GPT-2 vocabulary", gpt2_vocab(enc))


def print_vocab(name: str, vocab: dict[str, int]) -> None:
    """Print the vocabulary size, then every token with its ID, one per line."""
    print("=" * 70)
    print(f"{name}: {len(vocab):,} tokens")
    print("=" * 70)
    for token, token_id in vocab.items():
        print(f"{token_id:>6}  {token!r}")
    print()


def gpt2_vocab(enc: tiktoken.Encoding) -> dict[str, int]:
    """Turn GPT-2's fixed vocabulary into the same token → ID dictionary as ours."""
    vocab: dict[str, int] = {}
    for token_id in range(enc.n_vocab):
        raw = enc.decode_single_token_bytes(token_id)
        try:
            token = raw.decode("utf-8")
        except UnicodeDecodeError:
            token = str(raw)  # a piece of a multi-byte character, e.g. b'\xe2'
        vocab[token] = token_id
    return vocab


if __name__ == "__main__":
    main()
