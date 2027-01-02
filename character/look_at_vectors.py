"""Which characters got similar token embeddings? (character/README.md, "What the vectors learned")

    uv run character/look_at_vectors.py                                  # configs/luna.toml
    uv run character/look_at_vectors.py --config configs/luna-ctx128.toml

Loads the pretrained model and compares the 32-number token embeddings of the characters
with cosine similarity: 1 = pointing the same way, 0 = unrelated, −1 = opposite.

1. Average similarity inside groups: vowels, consonants, vowels vs consonants, digits.
2. Capital vs small letter: A–a, T–t, O–o, Q–q.
3. The 5 nearest characters of a few characters.
"""

import itertools
import statistics

import torch.nn.functional as F

from common.config import ROOT, load_run, parser
from common.model import load_checkpoint

VOWELS = "aeiou"
CONSONANTS = "bcdfghklmnprst"
DIGITS = "0123456789"
PAIRS = ["Aa", "Tt", "Oo", "Qq"]
LOOK_AT = ["a", "o", "1", ".", "q", " "]


def main() -> None:
    args = parser(__doc__).parse_args()
    run = load_run(args.config)
    model, saved = load_checkpoint(run.pretrained)
    char_to_id = saved["char_to_id"]
    id_to_char = {i: c for c, i in char_to_id.items()}

    vectors = F.normalize(model.token_table.weight.detach(), dim=1)   # each vector → length 1
    similarity = vectors @ vectors.T                                  # cosine of every pair

    def sim(a: str, b: str) -> float:
        return similarity[char_to_id[a], char_to_id[b]].item()

    def average(pairs) -> float:
        return statistics.mean(sim(a, b) for a, b in pairs)

    print(f"{len(char_to_id)} characters, {vectors.shape[1]} numbers each, from {run.pretrained.relative_to(ROOT)}\n")
    print("1. Average similarity inside groups")
    print(f"  vowel – vowel          {average(itertools.combinations(VOWELS, 2)):6.3f}")
    print(f"  consonant – consonant  {average(itertools.combinations(CONSONANTS, 2)):6.3f}")
    print(f"  vowel – consonant      {average((v, c) for v in VOWELS for c in CONSONANTS):6.3f}")
    digits = [d for d in DIGITS if d in char_to_id]
    print(f"  digit – digit          {average(itertools.combinations(digits, 2)):6.3f}")

    print("\n2. Capital vs small letter")
    for big, small in PAIRS:
        print(f"  {big} – {small}  {sim(big, small):6.3f}")

    print("\n3. The 5 nearest characters")
    for ch in LOOK_AT:
        row = similarity[char_to_id[ch]].clone()
        row[char_to_id[ch]] = -9                                      # not itself
        top = row.topk(5)
        near = ", ".join(f"{id_to_char[i.item()]!r} {v.item():.3f}" for v, i in zip(top.values, top.indices))
        print(f"  {ch!r:5} {near}")


if __name__ == "__main__":
    main()
