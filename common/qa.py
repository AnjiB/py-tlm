"""The question/answer format, and tidying a typed question to look like a training one.

Every Q&A file looks like this, one example after another:

    Question: Who is Luna?
    Answer: A little white rabbit.
    <blank line>
"""

import re
from pathlib import Path

START = "Answer: "      # what comes right before every answer
END = "\n\n"            # the blank line that ends every answer
TITLES = ("Mr.", "Mrs.")


def prompt(question: str) -> str:
    """What the model sees before it writes: the training format, up to 'Answer: '."""
    return f"Question: {question}\n{START}"


def read_pairs(text: str) -> list[tuple[str, str]]:
    """'Question: Q\\nAnswer: A\\n\\n…' → [(Q, A), …]"""
    pairs = []
    for example in text.split(END):
        if example.strip():
            parts = example.strip("\n").split("\n" + START)
            if len(parts) != 2 or not parts[0].startswith("Question: ") or "\n" in parts[1]:
                raise ValueError(
                    "every example must be 3 lines: 'Question: …', 'Answer: …' (one line), then a blank line. "
                    f"This one isn't:\n{example.strip()[:200]}"
                )
            question, answer = parts
            pairs.append((question.removeprefix("Question: "), answer))
    return pairs


def read_pairs_file(path: Path) -> list[tuple[str, str]]:
    return read_pairs(path.read_text(encoding="utf-8"))


def find_names(paths: list[Path]) -> list[str]:
    """Every name the Q&A files write with capitals, longest first: 'Nana Bunny', 'Luna', 'Pip'…

    A capitalised run of words in the middle of a sentence is a name ('Magic Garden',
    'Fountain of Kindness'). A single word only counts if it is NEVER written in lowercase:
    'Luna' does, 'Magic' doesn't ('kindness is magic').
    """
    lines = []
    for path in paths:
        lines += [line.split(": ", 1)[1] for line in path.read_text(encoding="utf-8").splitlines()
                  if line.startswith(("Question: ", "Answer: "))]
    run = re.compile(r"(?:(?:Mrs?\.|[A-Z][a-z]*)(?: of)? )*(?:Mrs?\.|[A-Z][a-z]*)")
    phrases, lowercase = set(), set()
    for line in lines:
        lowercase |= {w for w in re.findall(r"[A-Za-z]+", line) if w[0].islower()}
        for m in run.finditer(line):
            words = m.group().split()
            sentence_start = m.start() == 0 or re.search(r"[.?!] $", line[: m.start()])
            if sentence_start and words[0] not in TITLES:    # its first word is a capital anyway
                words = words[1:]
                if words[:1] == ["of"]:
                    words = words[1:]
            if words:
                phrases.add(" ".join(words))
    names = {p for p in phrases if " " in p or p.lower() not in lowercase}
    return sorted(names, key=lambda p: (-len(p), p))


def fix_names(question: str, names: list[str]) -> str:
    """'who is luna' → 'who is Luna'. Only whole words: 'pipe' stays 'pipe'.
    (The chat template in vllm/export_hf.py does exactly the same steps.)"""
    for name in names:
        start = 0
        for _ in range(3):                       # up to 3 times per name
            i = question.lower().find(name.lower(), start)
            if i < 0:
                break
            before = question[i - 1 : i] if i > 0 else " "
            after = question[i + len(name) : i + len(name) + 1] or " "
            if not before.isalpha() and not after.isalpha():
                question = question[:i] + name + question[i + len(name) :]
            start = i + len(name)
    return question


def tidy(question: str, names: list[str]) -> str:
    """Make a question look like the training questions: 'who is luna' → 'Who is Luna?'

    Every training question starts with a capital and ends with '?', and writes names
    with capitals. A character model sees 'luna' and 'Luna' as different words.
    """
    question = question.strip().replace("’", "'")    # the Q&A files use a straight '
    if not question:
        return question
    question = fix_names(question, names)
    question = question[0].upper() + question[1:]
    if question[-1] in ".!":                          # one '.' or '!' becomes '?'
        question = question[:-1]
    if not question.endswith("?"):
        question += "?"
    return question
