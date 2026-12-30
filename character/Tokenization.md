# Step 1: Tokenization

A language model can't read text. It only works with numbers. **Tokenization** is the first step: it
splits text into pieces (**tokens**) and gives each piece a number (an **ID**).

```
"the cat sat"  →  ["the", " cat", " sat"]  →  [0, 1, 2]
     text              tokens                    IDs
```

Script: [`step1_tokenizers.py`](step1_tokenizers.py)

---

## The tokenizer gives you two things

Take a tiny "book": `the cat sat on the mat . the dog sat .`

### 1. The vocabulary: every token once, no duplicates

```
0 → "the"
1 → "cat"
2 → "sat"
3 → "on"
4 → "mat"
5 → "."
6 → "dog"
```

- Each **unique** token gets an ID. That's 7 here: the **vocabulary size**.
- The ID is just the order the token was added (here: the order it first appears in the book).
- The vocabulary is a translation table: text ↔ IDs.

### 2. The book written as IDs (with repeats)

```
the  cat  sat  on  the  mat  .   the  dog  sat  .
 0    1    2    3   0    4    5   0    6    2    5
```

- That's 11 IDs. "the" (ID 0) appears 3 times because it's in the text 3 times.
- This long list is the **training material**. The model learns from it.

| | Vocabulary | Book as IDs |
|---|---|---|
| What it is | The dictionary | The story, written in dictionary numbers |
| Duplicates? | No | Yes, as often as the token appears |
| Tiny example | 7 | 11 |
| Used for | Size of the embedding table (one row per token) | Training examples |

The text → IDs conversion happens **once**, before training. During training the model only reads IDs from
the list. The vocabulary is used again only at the edges: to turn your typed text into IDs, and the model's
answer IDs back into text.

---

## Four ways to split text

The script runs four tokenizers on the same book (`data/alice.txt`, *Alice's Adventures in Wonderland*,
from Project Gutenberg).

### 1. Character tokenizer
Every character is a token: letters, digits, spaces, punctuation.
```
"beginning" → b, e, g, i, n, n, i, n, g
```
- Tiny vocabulary, but the book becomes very long.
- Never meets an unknown word: any text is made of known characters.

### 2. Word tokenizer
Splits on spaces and punctuation (`\w+|[^\w\s]`: runs of letters/digits, or one punctuation mark).
```
"beginning" → beginning
```
- Short book, but a big vocabulary.
- A word that isn't in the vocabulary (a typo, a new name) **can't be encoded at all**.

### 3. BPE (Byte Pair Encoding), trained on Alice
The middle ground, and what GPT-style models use. Training BPE:

1. Start with every word split into characters: `t h e`, `c a t`, ...
2. Count every **neighbouring pair** across the whole book.
3. **Glue the most common pair** into a new token, e.g. `h + e → he`.
4. Repeat for a chosen number of merges (500 in the script).

The first merges it learned from Alice:
```
 1. 'h'  + 'e'  → 'he'
 2. 't'  + 'he' → 'the'
 3. 'i'  + 'n'  → 'in'
 4. 'o'  + 'u'  → 'ou'
 5. 'a'  + 'n'  → 'an'
 ...
11. 'in' + 'g'  → 'ing'
15. 'an' + 'd'  → 'and'
```
Common words become one token; rare words are built from pieces:
```
"beginning" → begin + ning
"sister"    → s + is + ter
```
- You choose the vocabulary size (number of merges plus the starting characters).
- Never stuck on an unknown word: it falls back to smaller pieces, down to single characters.

### 4. GPT-2's tokenizer (via `tiktoken`)
Also BPE, but trained by OpenAI on a large amount of web text, with a fixed vocabulary of 50,257 tokens.
```
"Alice was beginning" → 'Alice', ' was', ' beginning'
```
- The **space is kept inside the token** (`' was'`), so the text can be put back together exactly.
- Its IDs are different from ours: "Alice" is ID 44484 in GPT-2 and ID 5 in our word vocabulary.
  **An ID only means something within its own vocabulary.**

---

## Results on Alice

Book: 163,947 characters, 29,569 words (including Project Gutenberg's licence text).

| Tokenizer | Vocabulary (unique tokens) | Book length (tokens) | "beginning" becomes |
|---|---:|---:|---|
| Character | 91 | 163,947 | b e g i n n i n g |
| Word | 3,550 | 39,191 | beginning |
| BPE (500 merges, ours) | 578 | 58,220 | begin + ning |
| GPT-2 | 50,257 (Alice uses 4,510) | 49,113 | ' beginning' |

### The trade-off

```
small vocabulary  ←──────────────────────────→  big vocabulary
long book (more steps)                           short book (fewer steps)
never stuck on new words                         stuck on unknown words
     character          BPE                 word
```

BPE sits in between, which is why most modern language models use it.

---

## What the vocabulary size means later

Each token in the vocabulary gets one **row** of numbers in the model's **embedding table**. The number of
numbers per row is the **embedding dimension**, which you choose (e.g. 64).

```
table size = vocabulary size × dimension
           = 578 × 64 = 36,992 numbers   (for our BPE)
```

These numbers are **parameters**: what the model learns during training. They start random and get nudged
until tokens used in similar places (" river", " stream") end up with similar numbers.

| Word | Meaning |
|---|---|
| **Token** | A piece of text (`"the"`, `" cat"`) |
| **ID** | The token's number: its position in the vocabulary |
| **Vocabulary size** | How many unique tokens |
| **Embedding dimension** | How many numbers describe each token |
| **Parameter** | One learned number in the model |

---

## Run it

```bash
uv run character/step1_tokenizers.py                  # uses data/alice.txt
uv run character/step1_tokenizers.py data/other.txt   # any other .txt file
```

Only `.txt` files are accepted; anything else raises a `ValueError`. The whole file is used as it is. To
train on the story only, delete Project Gutenberg's header and licence text from the file by hand.

For each tokenizer the script prints:
- the vocabulary size and the book length in tokens;
- the first vocabulary entries (ID → token);
- the most common tokens;
- the first 20 IDs of the book;
- one sample sentence as tokens and as IDs.

### Things to try
- Change `num_merges=500` to `50` or `2000` and watch the vocabulary size and book length move.
- Run it on your own `.txt` file and compare its first BPE merges with Alice's.
