# The character-level model, step by step

> Every term used here is explained in plain words in the [Glossary](../GLOSSARY.md).

This is the main path of the project: a tiny language model that reads and writes **one character at a time**, trained on *Alice in Wonderland*. Each step has the same three parts:

- **Algorithm**: what the step does, in plain words.
- **Output**: what the script really prints (copied from a real run).
- **Why**: what the step is for, and what the next step gets from it.

| Step | What it does | Script | Gives the next step |
|---|---|---|---|
| 1. Tokenization | characters → IDs | [`step2_dataset.py`](step2_dataset.py) (part 1–2) | the vocabulary and `encode` / `decode` |
| 2. Dataset | the book → training quiz questions | [`step2_dataset.py`](step2_dataset.py) (part 3–6) | batches `x`, `y` |
| 3. Bigram model | learn "which character follows which" | [`step3_bigram.py`](step3_bigram.py) | a trained model, a loss to beat (2.41), generated text |
| 4. Attention | look back at the whole chunk before guessing | [`step4_attention.py`](step4_attention.py) | loss 2.41 → 2.18, the first real words |
| 4.7 Upgrades | heads, thinking layer, blocks, longer context, layer norm, dropout, one at a time | experiments (results in the doc) | loss 2.18 → 1.546 |
| 5. Tiny GPT | every upgrade in one model, saved to disk | [`step5_tiny_gpt.py`](step5_tiny_gpt.py) | loss 1.546, a trained model in `checkpoints/` |
| **Post-training** | | | |
| 6. Fine-tuning | teach the trained model the question → answer format (on *Luna*), then `chat()` | [`step6_finetune.py`](step6_finetune.py), [`step6_chat.py`](step6_chat.py) | 175/196 trained questions right, 24/49 new phrasings |
| 7. RL | the model writes answers, gets 1 point if right, and is nudged toward what scored | [`step7_rl.py`](step7_rl.py), [`step7_compare.py`](step7_compare.py) | 52/98 → 72/98 RL questions, held-back unchanged (24 → 23) |
| 8. Serving | the same model rewritten as GPT-2, served by vLLM behind the OpenAI chat API: [vllm/README.md](../vllm/README.md) | [`vllm/export_hf.py`](../vllm/export_hf.py), [`vllm/client.py`](../vllm/client.py) | vLLM = our own answers on 343/343 questions (128-character model) |

**New here? Start with [the bigram at 10 × 10](Bigram-10x10.md).** It is Step 3's model shrunk to 10 letters (`a` to `j`) and a 31-letter text, so every table and every calculation fits on screen: the random grid, the quiz questions, softmax, the loss, one nudge worked out by hand (gradients and AdamW), and then 5,000 nudges. Everything after it is the same idea, made bigger. Then **[two tables at 10 × 10](Embedding-10x10.md)**: the same example with a vector (embedding) table and an output layer instead of one grid, the bridge to Step 4.

**Where it ends up** ([7.4](#74-results-pretraining-vs-fine-tuning-vs-rl-side-by-side)): the same 58,134-number model after each stage, on the same Luna questions:

![Right answers after pretraining, fine-tuning and RL](../assets/stages.png)

Why characters? See the comparison in [Tokenization](Tokenization.md): with only 75 different characters in the story, the model sees each one about 1,900 times on average, and no text is ever "unknown".

---

## Step 1: Character tokenization

### Algorithm

1. **Find every different character** in the book: `set(book)`. A set keeps each value once.
2. **Sort them**: `sorted(...)`. Sorting by the computer's character code puts the new line and space first, then punctuation and digits, then `A`–`Z`, then `a`–`z`, then special characters like `“` and `—`.
3. **Number them** in that order, starting from 0. That number is the character's **ID**.
4. Keep **two dictionaries**, one for each direction:
   - `char_to_id`: character → ID, for **encoding**
   - `id_to_char`: ID → character, for **decoding**

```python
chars = sorted(set(text))
char_to_id = {ch: i for i, ch in enumerate(chars)}   # 'A' → 14
id_to_char = {i: ch for ch, i in char_to_id.items()}       # 14 → 'A'
```

5. **encode**: replace each character with its ID. **decode**: replace each ID with its character, and glue them together.

```python
def encode(text, char_to_id):
    return [char_to_id[ch] for ch in text]

def decode(ids, id_to_char):
    return "".join(id_to_char[i] for i in ids)
```

**Why sorted, and not "first seen" like step 1 of [Tokenization](Tokenization.md)?** With first-seen order, the IDs depend on how the book starts: add one line at the top and every ID can change. With sorted order, the IDs depend only on *which* characters exist. That matters because a trained model only works with **exactly** the IDs it was trained with.

### Output: the vocabulary

```
Unique characters: 75
All of them, in ID order: '\n !()*,-.03:;?ABCDEFGHIJKLMNOPQRSTUVWXYZ[]_abcdefghijklmnopqrstuvwxyzù—‘’“”'
First 10 (character→ID): '\n'→0, ' '→1, '!'→2, '('→3, ')'→4, '*'→5, ','→6, '-'→7, '.'→8, '0'→9
```

All 75 characters with their IDs, and how often each one appears in the book:

| ID | Character | Count | ID | Character | Count | ID | Character | Count |
|---|---|---|---|---|---|---|---|---|
| 0 | new line `\n` | 3,379 | 25 | `L` | 54 | 50 | `h` | 7,176 |
| 1 | space | 24,617 | 26 | `M` | 176 | 51 | `i` | 6,856 |
| 2 | `!` | 451 | 27 | `N` | 74 | 52 | `j` | 138 |
| 3 | `(` | 56 | 28 | `O` | 88 | 53 | `k` | 1,083 |
| 4 | `)` | 56 | 29 | `P` | 74 | 54 | `l` | 4,681 |
| 5 | \* | 60 | 30 | `Q` | 83 | 55 | `m` | 1,934 |
| 6 | `,` | 2,427 | 31 | `R` | 93 | 56 | `n` | 6,955 |
| 7 | `-` | 146 | 32 | `S` | 153 | 57 | `o` | 8,073 |
| 8 | `.` | 999 | 33 | `T` | 385 | 58 | `p` | 1,469 |
| 9 | `0` | 1 | 34 | `U` | 16 | 59 | `q` | 129 |
| 10 | `3` | 1 | 35 | `V` | 16 | 60 | `r` | 5,376 |
| 11 | `:` | 233 | 36 | `W` | 210 | 61 | `s` | 6,361 |
| 12 | `;` | 193 | 37 | `X` | 8 | 62 | `t` | 10,345 |
| 13 | `?` | 204 | 38 | `Y` | 72 | 63 | `u` | 3,461 |
| 14 | `A` | 588 | 39 | `Z` | 1 | 64 | `v` | 837 |
| 15 | `B` | 82 | 40 | `[` | 3 | 65 | `w` | 2,468 |
| 16 | `C` | 143 | 41 | `]` | 3 | 66 | `x` | 144 |
| 17 | `D` | 161 | 42 | \_ | 440 | 67 | `y` | 2,193 |
| 18 | `E` | 69 | 43 | `a` | 8,239 | 68 | `z` | 77 |
| 19 | `F` | 65 | 44 | `b` | 1,401 | 69 | `ù` | 1 |
| 20 | `G` | 72 | 45 | `c` | 2,278 | 70 | `—` | 263 |
| 21 | `H` | 221 | 46 | `d` | 4,779 | 71 | `‘` | 47 |
| 22 | `I` | 689 | 47 | `e` | 13,552 | 72 | `’` | 706 |
| 23 | `J` | 8 | 48 | `f` | 1,938 | 73 | `“` | 1,117 |
| 24 | `K` | 76 | 49 | `g` | 2,462 | 74 | `”` | 1,114 |

Things to notice:

- **Space (24,617) and `e` (13,552) are the most common.** The model will see these thousands of times.
- **Some characters are very rare**: `0`, `3`, `Z` and `ù` appear only once each, `[` and `]` three times. The model will barely learn them. `*` (60) comes from the rows of stars between parts of the story, and `_` (440) marks words the book prints in *italics*, like `_very_`.
- **Upper and lower case are different characters**: `A` (14) and `a` (43) have nothing in common for the model. It has to learn that they are related.
- **Curly quotes** `“ ” ‘ ’` are used for speech. The story has no straight `'` at all: even `Alice’s` uses the curly `’`.

### Output: encode and decode

```
Text    : 'Alice was beginning'
Encoded : [14, 54, 51, 45, 47, 1, 65, 43, 61, 1, 44, 47, 49, 51, 56, 56, 51, 56, 49]
Decoded : 'Alice was beginning'
Round trip OK: True
```

- One character → one ID, so 19 characters give 19 IDs.
- `1` appears twice: that's the two spaces.
- `n` is 56: `beginning` has four `n`s, so 56 appears four times.
- **Round trip OK: True** means: encoding the *whole* book and decoding it again gives back exactly the same text. No character is lost.

### Why

The model only understands numbers. After this step, any text made of these 75 characters can be turned into IDs, and anything the model produces (IDs) can be turned back into text.

---

## Step 2: Dataset

### Algorithm

**1. The whole book as one tensor of IDs.** Encode all 144,599 characters into one long PyTorch tensor. `dtype=torch.long` means whole numbers, which is what `nn.Embedding` needs for IDs.

```python
data = torch.tensor(encode(book, char_to_id), dtype=torch.long)
```

**2. Split it: 90% train, 10% validation.** The model learns only from the **train** part. The **validation** part is kept hidden and used to check: does the model do well on text it has never seen? If the loss is low on train text but high on validation text, the model is memorising, not learning (**overfitting**).

```python
n = int(len(data) * 0.9)
train_data, val_data = data[:n], data[n:]
```

**3. Context windows.** The model doesn't read the whole book at once. It reads a short **chunk** of `CONTEXT_LENGTH` characters (8 here). (This was called `BLOCK_SIZE` in early versions of the code: same thing, renamed because "block" also means something else in 4.7c.) From one chunk, we get the inputs `x` and the answers `y`: **`y` is `x` moved one character to the right**, so each answer is "the character that comes next".

This is the same as the well-known snippet from Andrej Karpathy's "Let's build GPT" video, which uses the name `block_size`:

```python
x = train_data[:block_size]          # ours: train_data[:CONTEXT_LENGTH]
y = train_data[1:block_size+1]       # ours: train_data[1 : CONTEXT_LENGTH + 1]
for t in range(block_size):
    context = x[:t+1]                # the question: the first t+1 characters
    target = y[t]                    # the answer: the character after them
```

`step2_dataset.py`, part 5, does exactly this, with `CONTEXT_LENGTH = 8`. The loop is only there to *print* the questions. In training, the model answers all of them at once, in one pass: the mask (Step 4) makes sure each question only sees its own characters.

```python
x = data[i : i + 8]          # 8 characters
y = data[i + 1 : i + 9]      # the same 8, one step later
```

One chunk of 8 characters is **8 quiz questions**, not 1: "after `[`, what comes next?", "after `[I`, what comes next?", ... up to "after `[Illustr`?". So the model learns to guess from 1 character of context, from 2, and so on up to 8.

**4. Batches.** Training on one chunk at a time is slow. Instead we pick `BATCH_SIZE` (4 here) **random** starting points and stack the chunks into a table: shape `(4, 8)`. A fixed seed makes the "random" choice the same on every run.

```python
starts = torch.randint(len(data) - 8, (4,), generator=gen)
x = torch.stack([data[s : s + 8] for s in starts])
y = torch.stack([data[s + 1 : s + 9] for s in starts])
```

`len(data) - 8` keeps every start far enough from the end that a full chunk, plus its one extra answer, still fits.

### Output: the book as a tensor

```
Shape: (144599,)   dtype: torch.int64
First 20 IDs: [40, 22, 54, 54, 63, 61, 62, 60, 43, 62, 51, 57, 56, 41, 0, 0, 0, 0, 0, 14]
As text     : '[Illustration]\n\n\n\n\nA'
```

`torch.int64` is the same as `torch.long`. The shape `(144599,)` means one row of 144,599 numbers. The book starts with `[Illustration]` (a picture in the printed book), then five new lines (ID 0), then `A` of "Alice's Adventures".

### Output: the split

```
Train     : 130,139 characters (90%)
Validation: 14,460 characters (10%)
Validation starts with: 'uppressed by\nthe officers of the court. '
```

The validation part is the end of the story (the trial in chapter 11 and chapter 12), so the model will be tested on real Alice text it has never studied.

### Output: one chunk = 8 quiz questions

```
x (input) : '[Illustr'  [40, 22, 54, 54, 63, 61, 62, 60]
y (answer): 'Illustra'  [22, 54, 54, 63, 61, 62, 60, 43]
  after '['          the next character is 'I'
  after '[I'         the next character is 'l'
  after '[Il'        the next character is 'l'
  after '[Ill'       the next character is 'u'
  after '[Illu'      the next character is 's'
  after '[Illus'     the next character is 't'
  after '[Illust'    the next character is 'r'
  after '[Illustr'   the next character is 'a'
```

Read the two rows in columns: under `[` in `x` is `I` in `y`, under `I` is `l`, and so on. The very last answer, `a`, is the 9th character of the book: that's why `y` needs one more character than `x`.

### Output: a batch

```
x shape: (4, 8)   y shape: (4, 8)
  x[0] 'Why, the'   → y[0] 'hy, they'
  x[1] 'ce—”\n\n“E' → y[1] 'e—”\n\n“Ea'
  x[2] ' and\nrab'  → y[2] 'and\nrabb'
  x[3] 'ran off\n'  → y[3] 'an off\na'
One batch = 4 × 8 = 32 quiz questions
```

Four random places in the book, each 8 characters long. `”\n\n“` in row 1 is the end of one person speaking, an empty line, then the start of someone else speaking.

### Why

This is exactly the input the model in step 3 needs: `x` goes into the model, the model guesses the next character at every position, and `y` holds the right answers to compare with (the **loss**).

| Setting | Value now | What it controls | Later |
|---|---|---|---|
| `CONTEXT_LENGTH` | 8 | characters per chunk = questions per chunk = how far back the model can look | bigger (e.g. 64–256) once we have attention |
| `BATCH_SIZE` | 4 | how many chunks per training step | bigger (e.g. 32–64) for real training |
| `TRAIN_SHARE` | 0.9 | how much of the book to learn from | keep |
| `SEED` | 42 | makes the random batches repeatable | keep |

The small values are only to make the printout readable.

---

## Step 3: The bigram model (the ideas, before the code)

### What we're building

A **next-character guesser with a memory of one character**. Show it `q` and it says "probably `u` next". It knows nothing about words or meaning, only **which character tends to follow which**. "Bi" means two: the model only ever thinks about pairs (current character → next character).

### Why something so simple

1. **It's the smallest thing that can learn**, so every part can be inspected.
2. **It teaches the training loop**: guess, check, correct, repeat. ChatGPT is trained with the same loop; only the model inside is bigger.
3. **It gives a score to beat.** Step 4's model is better only if its loss is lower than this one's.

### The table: what it is, and why 75 × 75

The model is one table:

- **rows** = the **current** character, one row per character in the vocabulary;
- **columns** = the **next** character, again one per character;
- each **cell** = how likely that pair is.

The size isn't chosen by us: it comes from the **vocabulary size** of step 1. Alice has 75 different characters, so the table is **75 × 75 = 5,625 cells**. A different book gives a different size, and the code reads it with `len(char_to_id)`.

**Vocabulary size, not token count.** The table size depends on how many **different** tokens exist (75), not on how many tokens the book has in total (144,599). The total decides how much **practice data** there is: 144,599 characters give 144,598 pairs to learn from.

| Text | Vocabulary | Bigram table |
|---|---|---|
| `the hen ate the egg` | 7 | 7 × 7 |
| Alice (trimmed), characters | 75 | 75 × 75 = 5,625 |
| Our BPE (step 1, untrimmed file) | 578 | 578 × 578 = 334,084 |
| GPT-2 tokens | 50,257 | 50,257 × 50,257 ≈ 2.5 billion |

**"Token" means two related things, and the grid cells are neither.** Tokenized by characters, the tiny book `the hen ate the egg` gives:

- the **token list**, every character in order: `t h e ␣ h e n ␣ a t e ␣ t h e ␣ e g g`, 19 items (**token count**);
- the **vocabulary**, each unique character once, with an ID: `␣ a e g h n t`, 7 entries (**vocabulary size**). These are "the tokens" of the tokenizer.

Like the alphabet and a book: `e` is **one** letter of the alphabet, but appears 13,552 times in Alice.

The grid's **row and column labels** are the vocabulary. Each **cell** is a **pair** (current token, next token) and holds a **number**, not a token:

| current ↓ / next → | ␣ | a | e | g | h | n | t |
|---|---|---|---|---|---|---|---|
| **␣** | 0 | 1 | 1 | 0 | 1 | 0 | 1 |
| **a** | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| **e** | 3 | 0 | 0 | 1 | 0 | 1 | 0 |
| **g** | 0 | 0 | 0 | 1 | 0 | 0 | 0 |
| **h** | 0 | 0 | 3 | 0 | 0 | 0 | 0 |
| **n** | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| **t** | 0 | 0 | 1 | 0 | 2 | 0 | 0 |

Row `h`, column `e` = 3: the pair "`h` then `e`" appears 3 times in the token list. 19 tokens give 18 neighbouring pairs, and the cells add up to 18.

| Thing | What it is | Tiny book | Alice |
|---|---|---|---|
| Token list | the book as tokens, in order | 19 items | 144,599 items |
| Vocabulary | each unique token once, with its ID | 7 | 75 |
| Bigram grid | one cell per (current, next) pair: a count or probability (chance) | 7 × 7 = 49 | 75 × 75 = 5,625 |

The **vocabulary** sets the grid's **size**; the **token list** fills in its **numbers**.

**Only in the bigram.** The vocab × vocab grid is special to the bigram model. In step 4 and in GPT, the vocabulary decides only the two **edges**: the embedding (vocab × d, one row of numbers per token) and the output (one probability per token in the vocabulary). The attention layers in the middle don't depend on it. One thing is true for every language model: the output is always one probability per vocabulary token. (A counted trigram, 2 tokens back, would need 75 × 75 × 75 ≈ 422,000 cells: tables grow fast, which is one reason later models learn instead of count.)

A small piece of the real table, counted from Alice:

| Current ↓ / next → | `a` | `e` | `h` | `i` | `o` | `u` | space |
|---|---|---|---|---|---|---|---|
| **`t`** | 238 | 734 | **3,239** | 460 | 996 | 127 | 2,555 |
| **`h`** | 1,041 | **3,739** | 0 | 778 | 524 | 54 | 486 |
| **`q`** | 0 | 0 | 0 | 0 | 0 | **128** | 0 |
| **`.`** | 0 | 0 | 0 | 0 | 0 | 0 | 333 |

Row `t`, column `h` = 3,239: "`t` followed by `h`" (**th**e, wi**th**) appears 3,239 times. As probabilities (each cell ÷ its row's total):

| After | Top next characters |
|---|---|
| `t` | `h` 31%, space 25%, `o` 10%, `e` 7% |
| `h` | `e` 52%, `a` 15%, `i` 11%, `o` 7% |
| `q` | `u` 99% (one `q.` breaks the perfect record) |
| `.` | new line 45%, space 33%, `”` 19% |

#### How the percentages are worked out

**One row at a time.** A percentage answers: "of all the times this character was followed by *something*, how often was it *this* character?"

1. **Add up the whole row**: all 75 cells, not only the 7 shown above. Row `t` uses 30 different next characters:

   ```
   h 3,239 · space 2,555 · o 996 · e 734 · i 460 · t 336 · , 280 · l 279 · a 238 · s 159
   r 151 · \n 149 · u 127 · ’ 122 · . 90 · w 67 · ! 64 · y 56 · c 43 · ? 35
   _ 34 · ; 23 · : 23 · - 21 · m 18 · — 17 · n 12 · f 11 · ) 5 · ” 1
   ```

   Together that's **10,345**. That is also exactly how many times `t` appears in the book (every `t` is followed by something).

2. **Divide each cell by the row total**, then × 100:

   | After `t` | Count | ÷ row total | = probability |
   |---|---|---|---|
   | `h` | 3,239 | 3,239 ÷ 10,345 | 0.313 → **31%** |
   | space | 2,555 | 2,555 ÷ 10,345 | 0.247 → **25%** |
   | `o` | 996 | 996 ÷ 10,345 | 0.096 → **10%** |
   | `e` | 734 | 734 ÷ 10,345 | 0.071 → **7%** |

The same for the other rows:

| Row | Row total | Top cell | Probability |
|---|---|---|---|
| `h` | 7,176 | `e` 3,739 | 3,739 ÷ 7,176 = 0.521 → **52%** |
| `q` | 129 | `u` 128 | 128 ÷ 129 = 0.992 → **99%** (the other 1 is `q.`) |
| `.` | 999 | new line 445 | 445 ÷ 999 = 0.445 → **45%** |

A row's probabilities always add up to **100%**: something always comes next. That's what makes each row a "bag of marbles": row `t` is a bag of 10,345 marbles, 3,239 of them `h`.

Only **1,228** of the 5,625 cells are ever used in Alice. The rest are 0: pairs like `qz` or `hh` simply aren't English.

#### What is inside each cell?

| Version | Each cell holds |
|---|---|
| **Counted** (by hand, above) | a **count**: how often the pair appears |
| **Learned** (what `step3_bigram.py` trains) | a **logit (score)**: any number, positive or negative (e.g. 2.0, −1.3) |

In neither version is a cell a percentage. Percentages are worked out from a **whole row** when needed: counts are divided by the row total. Logits go through **softmax**, which is "make positive, then divide by the total":

| Next char | Logit in the cell | `e^logit` (`math.exp`) | ÷ row total 11.58 | Probability |
|---|---|---|---|---|
| `e` | 2.0 | 7.39 | 7.39 ÷ 11.58 | 63.8% |
| `a` | 1.0 | 2.72 | 2.72 ÷ 11.58 | 23.5% |
| `i` | 0.1 | 1.11 | 1.11 ÷ 11.58 | 9.5% |
| `o` | −1.0 | 0.37 | 0.37 ÷ 11.58 | 3.2% |

(An imaginary 4-column row; real rows have 75.) The logits are free numbers because training can nudge them up or down without having to keep each row at 100%. At the start the logits are random (see "Before training" below), so the guesses are random too: the starting loss is 4.656, a bit worse than fair guessing (4.32). Training pushes real pairs (`t→h`, `q→u`) up and impossible ones down.

```
cell  = a logit (any number)                    ← what the model stores
row   → softmax → 75 probabilities, adding to 100%    ← what it uses to guess
probability of the right answer → −log → loss        ← how we score the guess
```

In PyTorch the table is `nn.Embedding(vocab_size, vocab_size)`. The `long` IDs from step 2 are used as **row numbers** ("ID 62 = `t` → look at row 62"), which is why IDs must be whole numbers.

#### Before training: what's in the cells? Random numbers.

**Row = the character you just read. Column = a possible next character. Cell = the logit for "this column comes next after this row".** Row 62 is `t`, column 50 is `h`, so cell (62, 50) is the logit for "after `t` comes `h`".

**Before training, every one of the 75 × 75 = 5,625 cells is a random number.** `nn.Embedding(75, 75)` fills them with `torch.randn`: random numbers from a bell curve around 0 (most between −1 and 1, a few out to about ±3.8). They mean nothing yet. `torch.manual_seed(42)` makes it the *same* random numbers on every run, so results can be repeated.

Real starting numbers (seed 42):

```
row 0  (after ⏎), first 6 cells: [1.927, 1.487, 0.901, -2.106, 0.678, -1.235]
row 62 (after t), first 6 cells: [0.050, 0.438, 1.383, -1.389, 0.390, -1.538]
```

All 5,625 together: average 0.003, spread 1.007, smallest −3.833, largest 3.446. How they're spread out:

| Between | Cells | Share |
|---|---|---|
| below −2 | 135 | 135 ÷ 5,625 = 2.4% |
| −2 and −1 | 760 | 760 ÷ 5,625 = 13.5% |
| −1 and 0 | 1,889 | 1,889 ÷ 5,625 = 33.6% |
| 0 and 1 | 1,924 | 1,924 ÷ 5,625 = 34.2% |
| 1 and 2 | 788 | 788 ÷ 5,625 = 14.0% |
| above 2 | 129 | 129 ÷ 5,625 = 2.3% |

**Row `t` before and after training, and what plain counting says** (real numbers; the probability is e^logit ÷ the row's total of e^logit over all 75 columns):

| After `t` comes | Logit before | Probability before | Logit after 10,000 rounds | Probability after | Counted in the book |
|---|---|---|---|---|---|
| `h` | −1.382 | e^−1.382 ÷ 134.067 = 0.2512 ÷ 134.067 = 0.0019 | 2.561 | 12.9541 ÷ 44.344 = **0.2921** | 2,877 ÷ 9,284 = 0.3099 |
| `␣` | 0.438 | 1.5489 ÷ 134.067 = 0.0116 | 2.370 | 10.6999 ÷ 44.344 = **0.2413** | 2,331 ÷ 9,284 = 0.2511 |
| `o` | 0.425 | 1.5293 ÷ 134.067 = 0.0114 | 1.540 | 4.6657 ÷ 44.344 = 0.1052 | 911 ÷ 9,284 = 0.0981 |
| `e` | 1.432 | 4.1886 ÷ 134.067 = 0.0312 | 1.076 | 2.9323 ÷ 44.344 = 0.0661 | 639 ÷ 9,284 = 0.0688 |
| `Q` | 1.692 | 5.4285 ÷ 134.067 = **0.0405** | −7.321 | 0.0007 ÷ 44.344 = 0.0000 | 0 ÷ 9,284 = 0 |

Before training, the random table thinks `tQ` is the most likely of these (4%), and `th` almost impossible (0.2%). After training, `th` is 29% and `tQ` is 0%, close to what counting the book gives (31% and 0%). Nobody wrote those numbers in: the nudges moved them there.

#### A 10 × 10 example, step by step

The whole bigram model, shrunk to 10 letters (`a`–`j`) and a 31-letter text, with every table and every calculation: random grid → questions → softmax → loss → one nudge (including the complete AdamW step) → 5,000 nudges → the whole grid vs. plain counting. It's in its own document: **[Bigram-10x10.md](Bigram-10x10.md)**.

#### Karpathy's `BigramLanguageModel`, side by side with ours

In his "Let's build GPT" video, Andrej Karpathy writes the bigram model as a class. Ours (`step3_bigram.py`) is the same thing without the class: the model *is* the table.

| Karpathy | Ours | What it does |
|---|---|---|
| `self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)` | `table = nn.Embedding(vocab_size, vocab_size)` | the 75 × 75 table of random logits: one row per character |
| `logits = self.token_embedding_table(idx)` | `scores = table(x)` | look up one row (75 logits) for every input character |
| `logits = logits.view(B*T, C)` | `scores.view(-1, vocab_size)` | lay all questions out as one long list |
| `loss = F.cross_entropy(logits, targets)` | `F.cross_entropy(..., y.view(-1))` | softmax + −log(probability of the right answer), averaged |

`logits` is the usual ML word for these numbers (plain name: scores): the raw numbers before softmax.

**With his sizes: B = 4 chunks, T = 8 characters, C = 75 (our vocabulary).** Real numbers, Alice, random starting table:

**1. The batch `xb`, `yb`: 4 × 8 = 32 questions.** `y` is `x` moved one character to the right (Step 2):

```
row 0: x [36, 50, 67, 6, 1, 62, 50, 47]  Why,␣the     y [50, 67, 6, 1, 62, 50, 47, 67]  hy,␣they
row 1: x [45, 47, 70, 74, 0, 0, 73, 18]  ce—”⏎⏎“E     y [47, 70, 74, 0, 0, 73, 18, 43]  e—”⏎⏎“Ea
row 2: x [1, 43, 56, 46, 0, 60, 43, 44]  ␣and⏎rab     y [43, 56, 46, 0, 60, 43, 44, 44]  and⏎rabb
row 3: x [60, 43, 56, 1, 57, 48, 48, 0]  ran␣off⏎     y [43, 56, 1, 57, 48, 48, 0, 43]  an␣off⏎a
```

**2. The lookup: `logits = table(xb)` → shape (4, 8, 75).** Every one of the 32 IDs is replaced by its row of 75 logits. For example, `xb[0,0]` = 36 = `W`, so `logits[0,0]` is row 36 of the table:

```
row 36, first 5 of 75 logits:  [-0.318, -0.377, 2.26, -0.331, -0.719]   (= logits[0,0,:5])
```

So (B, T, C) = (4 chunks, 8 characters, 75 logits per character).

**3. Flatten: `view(B*T, C)` → (4 × 8, 75) = (32, 75).** Same numbers, just as 32 rows (one per question) instead of 4 × 8. `cross_entropy` wants it that way: one row of logits per question, and one right answer per question. So the answers must be flattened too: `targets.view(B*T)` → 32 answers.

(In the picture from the video, `targets` is not flattened yet. Running it gives a real error: `Expected input batch_size (32) to match target batch_size (4)`. Karpathy fixes it a moment later in the video with `targets = targets.view(B*T)`; ours has `y.view(-1)`.)

**4. The loss, question by question:** softmax on the row, take the probability of the right answer, −log:

| Question | After | Right answer | Its logit | Gap = logit − top logit | e^gap | Total of e^gap (75 columns) | Probability = e^gap ÷ total | −log(probability) |
|---|---|---|---|---|---|---|---|---|
| 1 | W | h (ID 50) | −0.470 | −0.470 − 2.297 = −2.767 | 0.0628 | 13.5134 | 0.0628 ÷ 13.5134 = 0.0047 | −log(0.0047) = **5.371** |
| 2 | h | y (ID 67) | −1.131 | −1.131 − 2.150 = −3.281 | 0.0376 | 14.9901 | 0.0376 ÷ 14.9901 = 0.0025 | −log(0.0025) = **5.988** |
| 3 | y | , (ID 6) | 0.078 | 0.078 − 3.069 = −2.991 | 0.0502 | 8.1480 | 0.0502 ÷ 8.1480 = 0.0062 | −log(0.0062) = **5.089** |
| … | | | | | | | | |

All 32: 5.371, 5.988, 5.089, 4.762, 4.763, 6.280, 4.493, 4.390, 5.632, 4.134, 4.134, 5.615, 3.017, 4.421, 3.188, 3.906, 5.171, 4.963, 7.150, 4.954, 5.042, 3.884, 5.134, 4.987, 3.884, 4.963, 5.921, 4.918, 3.070, 6.629, 6.725, 5.545

Sum = 158.123. Average = 158.123 ÷ 32 = **4.941**, exactly what `F.cross_entropy` returns.

For comparison: a model that gives every character the same probability (1/75) would have loss −log(1/75) = 4.317. The random table is a bit worse than that (4.941), because its random logits are confidently wrong. Training (Step 3, part 3) brings it down to 2.41.

### Writing text: pulling marbles from bags

Each row is a **bag of marbles**. In the tiny book `the hen ate the egg`, the bag for `t` holds `h h e` (after `t` came `h` twice, `e` once). To write:

1. start with a character, e.g. `t`;
2. pull a marble at random from its bag, e.g. `h`, and write it down;
3. go to **that** character's bag and pull again; repeat.

```
t → h → e → ␣ → a → t → ...   "the at..."
```

**Why at random, and not always the most common marble?** Always taking the most common one repeats forever: `the he he he he`. Randomness gives variety while still following the book's patterns.

### Why learn the table instead of counting it

For one character back, counting is easy. But better models look further back: 8 characters back means 75⁸ ≈ **a million billion** possible combinations, and most never appear in the book. Those models **can't be counted, only learned**. So in step 3 we deliberately **learn** the table, on the easy case where we can check the result against plain counting.

### How it learns: the training loop

1. **Start knowing nothing**: the table is random.
2. **Guess**: for each character in `x`, the model gives a probability for every possible next character ("60% `e`, 20% `a`, …").
3. **Check**: `y` holds the real next characters.
4. **Score it**: the **loss** (below).
5. **Nudge**: PyTorch works out, for every number in the table, which direction lowers the loss, and moves each one a small step that way. The right answer's probability goes up a little, the others go down.
6. **Repeat** thousands of times with random batches.

### The loss: how surprised the model was

The model's guess is a **forecast**, like a weather forecaster: "70% probability of rain". When the real answer arrives, the only question is: **how much probability did it give the right answer?**

- Said 90% rain, and it rained → small penalty.
- Said 1% rain, and it rained → huge penalty (it was very **surprised**).

The penalty for each question (PyTorch's `cross_entropy`, which is `−log(probability)`):

| Probability given to the right answer | Loss |
|---|---|
| 100% | 0.00 (perfect) |
| 90% | 0.11 |
| 50% | 0.69 |
| 30% | 1.20 |
| 10% | 2.30 |
| 1 in 75 (blind guessing) | **4.32** |
| 1% | 4.61 |

#### Where the loss numbers come from

Each number is **minus the natural logarithm** of the probability: `loss = −log(probability)`. You can check any of them yourself:

```python
import math
-math.log(0.5)      # 0.6931
-math.log(0.1)      # 2.3026
-math.log(1/75)     # 4.3175
```

What `log` does, in plain words: **it counts halvings.** Every time the probability is cut in half, the loss goes up by the same step, 0.69:

| Probability | How many halvings from 100% | Loss |
|---|---|---|
| 100% | 0 | 0.00 |
| 50% | 1 | 0.69 |
| 25% | 2 | 1.39 |
| 12.5% | 3 | 2.08 |

The minus sign is there because the log of a number below 1 is negative (`math.log(0.5)` is −0.69). Flipping the sign makes the penalty a positive number.

**Why this formula, and not something simpler like `1 − probability`?**

1. **It punishes confident mistakes hard.** With `1 − probability`, giving the right answer 1% or 0.01% would cost almost the same (0.99 vs 0.9999). With `−log`, it's 4.61 vs **9.21**: being sure of the wrong thing is much worse than being unsure.
2. **It never stops pushing.** As the probability gets close to 0, the loss grows without limit, so the model always has a reason to stop giving the right answer almost no probability.
3. **It turns many questions into an average.** The probability of getting *all* of a batch right is the probabilities multiplied together, and `log` turns multiplying into adding. So the total score is just the sum of each question's loss, and dividing by the count gives the average.

**A tiny batch of 3 questions:**

| Question | Probability given to the right answer | Loss |
|---|---|---|
| 1 | 50% | 0.69 |
| 2 | 10% | 2.30 |
| 3 | 90% | 0.11 |
| **Batch loss** | | (0.69 + 2.30 + 0.11) ÷ 3 = **1.03** |

The one bad guess (question 2) counts the most. To lower the batch loss, the model needs to improve where it's most wrong.

The **batch loss** is the average over all 32 questions in a batch. Lower is better. Fair guessing among 75 characters would be **4.32**. Training starts a bit above that (4.656, because the random table is lopsided) and goes down as the model learns. One character of context isn't much, so a bigram model stops well above 0; we'll see exactly where when we run it.

### Its big weakness: it only sees one character back

The bigram model decides the next character from **only the last one**. In `th[e]`, `sh[e]` and `tr[e]` it sees just `e`, the same row every time, and forgets everything before it.

What really comes next in Alice, after just one character vs. after more text:

| What the model looks at | Top next characters |
|---|---|
| just `e` (what the bigram sees) | space 33%, `r` 13%, `n` 7%, `d` 7% |
| ` the` | space **73%** |
| `she` | space **85%** |
| `tre` | `e` 37% (tr**ee**), `m` 28% (tr**em**bling), `a` 21% (tr**ea**cle) |
| `Quee` | `n` **100%** |
| just `c` | `e` 31%, `h` 19%, `o` 14% |
| `Alic` | `e` **100%** |
| just `i` | `n` 29%, `t` 18% |
| `Rabbi` | `t` **100%** |
| `Hatte` | `r` **100%** |

With more context the answer is often **certain**; with one character, the model can only use **averages over the whole book**. So its guesses are never sharp, and its loss can't go very low.

**It can't learn words.** Writing `Alice` means remembering `Alic` before choosing `e`. The bigram remembers only the last character, so its pairs are good (`th`, `he`, `an`) but they don't join up into real words.

**Is it because we use characters? No.** The weakness is "only one token back", whatever the tokens are. A **word** bigram guesses the next word from only the previous word, and has the same problem. In Alice:

| Previous word | Different words that follow it | Top next words |
|---|---|---|
| `the` | **443** | Queen 3.7%, King 3.6%, Gryphon 3.3%, Mock 3.2%, Hatter 3.0% |
| `she` | 123 | had 11%, was 10%, could 6%, said 6% |
| `said` | 58 | the 45%, Alice 25%, to 9% |

After `the`, the best guess is right only 3.7% of the time: knowing *which* word needs more context ("shouted the" → probably Queen).

Bigger tokens (BPE, words) make "one token back" cover more text, but cost a much bigger table (3,550 × 3,550 ≈ 12.6 million cells for words, almost all empty), too little practice per token, and unknown words. **The real fix is more context, not bigger tokens.** Real GPT models do both: BPE tokens *and* thousands of tokens of context.

**"Looking back" isn't guessing backwards.** Every model here only ever guesses **forward** (the next token). "Looking back" means how much of the **past** (the text already written) it reads before making that forward guess:

| | Bigram | Step 4 model |
|---|---|---|
| Guesses | the next token (forward) | the next token (forward), the same |
| Reads first | the last 1 token | the last 8 tokens (later more) |

While writing `Alice`, at `Alic` both models guess forward, but the bigram reads only `c` (→ `e` 31%, `h` 19%, `o` 14%: it might write `Alich`), while the step 4 model reads `Alic` (→ `e` 100%). In generation, the past is the text the model already wrote itself.

The one rule: the model may read the **past**, never the **future**. In training it must not peek at `y`, or it would copy the answer and learn nothing. Step 4 adds a **mask** so each position sees only the characters before it, the same as during generation.

**The fix (step 4):** attention lets the model look back at all 8 characters of the chunk and decide which ones matter for the next guess.

```
bigram:     . . . . . . . [e] → ?        sees 1 character
attention:  [ ][t][h][e][ ][Q][u][e] → ?   sees all 8
```

### Bigram vs. real GPT models

A real GPT model does **not** have a vocabulary × vocabulary table. It has three stages:

```
token ID → [embedding: vocab × d] → [transformer layers] → [output: d × vocab] → probabilities for every token
```

`d` is a small number (768 in GPT-2 small, 64 in our comparison in [Tokenization](Tokenization.md)). The vocabulary only sets the **edges** (tokens in, probabilities out); the transformer layers in the middle, where attention happens, are separate. **Model size** = the count of all learnable numbers (**parameters**):

| Model | Vocabulary | Parameters |
|---|---|---|
| Our bigram | 75 | 75 × 75 = 5,625 |
| GPT-2 small | 50,257 | about 124 million |

#### An imaginary example of the three stages

Made-up numbers, with **d = 4** instead of 64 so it fits on screen, for the input `Alic` (IDs `[14, 54, 51, 45]`).

**Stage 1: embedding table, vocab × d = 75 × 4.** One row per vocabulary token (random at first, adjusted by training). The vocabulary sets the number of **rows**.

| ID | Char | n1 | n2 | n3 | n4 |
|---|---|---|---|---|---|
| 0 | `\n` | 0.12 | −0.40 | 0.88 | 0.05 |
| 14 | `A` | 0.55 | 0.91 | −0.12 | 0.40 |
| 45 | `c` | −0.20 | 0.33 | 0.67 | −0.81 |
| 51 | `i` | 0.36 | 0.02 | −0.58 | 0.14 |
| 54 | `l` | −0.44 | 0.71 | 0.25 | 0.60 |
| … | (75 rows in total) | | | | |

Looking up `A`, `l`, `i`, `c` gives a 4 × 4 block: 4 positions × 4 numbers.

**Stage 2: the middle (attention), no vocabulary.** 4 numbers per position go in, 4 come out. Each position mixes in information from **earlier** positions: the row for `c` changes from "just a `c`" (−0.20, 0.33, 0.67, −0.81) to "a `c` after `A-l-i`" (0.62, −0.48, 0.15, 0.90). Its weights have shapes like 4 × 4: they depend on d, not on the vocabulary.

**Stage 3: output layer, d × vocab = 4 × 75.** One **column** per vocabulary token, so the vocabulary sets the number of columns. The last position's 4 numbers become 75 logits, then probabilities: `e` 96%, `h` 1%, `k` 1%, the other 72 together 2%. The model writes `e`.

| Part | Imaginary (d = 4) | Real step 4 (d = 64) | Depends on the vocabulary? |
|---|---|---|---|
| Embedding | 75 × 4 | 75 × 64 = 4,800 | Yes. One row per token. |
| Attention | 4 × 4 shapes | 64 × 64 shapes | No. Only on d. |
| Output | 4 × 75 | 64 × 75 = 4,800 | Yes. One column per token. |

The bigram model is the special case with **no middle**: each row's 75 numbers *are* the next-character probabilities. That's why it can only look one character back, and what step 4 fixes.

---

## Summary: one example from start to finish

All numbers below are real: both tiny models were trained on the 10-character text `the cat at` (script: plain PyTorch, 500 training rounds each).

### 0. The text, the vocabulary, the questions

```
text:   t  h  e  ␣  c  a  t  ␣  a  t        (10 characters)
```

Vocabulary (6 unique characters, sorted): `␣`→0, `a`→1, `c`→2, `e`→3, `h`→4, `t`→5. As IDs: `[5, 4, 3, 0, 2, 1, 5, 0, 1, 5]`.

`x` = the first 9, `y` = the last 9, so we get **9 questions**:

| # | Read so far | Right answer |
|---|---|---|
| 1 | `t` | `h` |
| 2 | `th` | `e` |
| 3 | `the` | `␣` |
| 4 | `the␣` | `c` |
| 5 | `the␣c` | `a` |
| 6 | `the␣ca` | `t` |
| 7 | `the␣cat` | `␣` |
| 8 | `the␣cat␣` | `a` |
| 9 | `the␣cat␣a` | `t` |

Two of them are **tricky**: `t` is followed by `h` (question 1) *and* by `␣` (question 7). `␣` is followed by `c` (question 4) *and* by `a` (question 8).

### 1. The bigram model

#### 1a. The table (6 × 6, because the vocabulary has 6 characters)

Counted by hand: row = current character, column = next character.

| current ↓ / next → | ␣ | a | c | e | h | t |
|---|---|---|---|---|---|---|
| **␣** | 0 | 1 | 1 | 0 | 0 | 0 |
| **a** | 0 | 0 | 0 | 0 | 0 | 2 |
| **c** | 0 | 1 | 0 | 0 | 0 | 0 |
| **e** | 1 | 0 | 0 | 0 | 0 | 0 |
| **h** | 0 | 0 | 0 | 1 | 0 | 0 |
| **t** | 1 | 0 | 0 | 0 | 1 | 0 |

The **learned** model has the same 6 × 6 shape (36 numbers), but its cells hold **logits** (any number), not counts. Before training, row `t` is random:

```
row t, before training:   ␣ −1.47   a −1.59   c 1.20   e 0.08   h −1.20   t −0.00
```

#### Where the logits come from: 500 small nudges

Nobody calculates the logits from the text: they are **where training ended up**. They start random. Row `t` before training gives the right answers (`h`, `␣`) only 4.9% and 3.7%, and `c` 54.2%.

Row `t` is used by question 1 (`t`→`h`) and question 7 (`t`→`␣`). Each round, every logit is nudged: **right answers up** (`␣`, `h`), **wrong ones down** (`a`, `c`, `e`, `t`), harder the more wrong the probability was. The training method (Adam) moves each logit about 0.1 per round at the start: after round 1, `␣` went −1.47 → −1.37 and `c` went 1.20 → 1.10.

| Round | Logit `␣` | Logit `h` | Logit `c` | Probability `␣` | Probability `h` | Loss |
|---|---|---|---|---|---|---|
| 0 | −1.47 | −1.20 | 1.20 | 3.7% | 4.9% | 2.149 |
| 1 | −1.37 | −1.10 | 1.10 | 4.5% | 5.9% | 1.989 |
| 10 | −0.48 | −0.21 | 0.22 | 17.6% | 22.9% | 0.912 |
| 25 | 0.76 | 0.89 | −0.96 | 40.9% | 46.7% | 0.400 |
| 50 | 1.61 | 1.59 | −1.74 | 49.0% | 48.1% | 0.331 |
| 100 | 1.99 | 2.00 | −2.14 | 49.2% | 49.5% | 0.319 |
| 200 | 2.40 | 2.40 | −2.55 | 49.7% | 49.7% | 0.313 |
| 500 | 3.04 | 3.04 | −3.19 | 49.9% | 49.9% | 0.309 |

`␣` and `h` end up equal because each followed `t` exactly once. The value 3.04 itself isn't special: with more rounds the right answers keep creeping up and the wrong ones down. Only the **gaps** between logits decide the probabilities.

**The "Loss" column is for all 9 questions**, not only row `t` (which answers just questions 1 and 7). Round 0: the 9 penalties (3.02, 2.51, 1.75, 2.11, 0.94, 1.36, 3.29, 3.01, 1.36) add up to 19.35, and 19.35 ÷ 9 ≈ **2.15** (2.149 before rounding the penalties).

**It's calculated every round**, and it drives the nudge:

```python
for step in range(500):
    scores = model(x)                      # 1. guess
    loss = F.cross_entropy(scores, y)      # 2. the loss: average −log(probability), every round
    optimizer.zero_grad()                  #    clear last round's nudge directions
    loss.backward()                        # 3a. which way should each logit move to lower the loss?
    optimizer.step()                       # 3b. move every logit a little that way
```

**When to stop? 500 was just a round number.** In practice, watch the loss:

| Rounds | Loss drop |
|---|---|
| 0 → 10 | 1.237 |
| 10 → 50 | 0.581 |
| 50 → 200 | 0.018 |
| 200 → 500 | 0.004 |

After about 50 rounds it's nearly flat (the floor here is 0.308, set by the 4 tricky questions). On real data we watch **two** losses: **training** (the text it studies) and **validation** (the exam text it never studies):

- both falling → keep going;
- both flat → stop, more rounds won't help;
- training falling but validation **rising** → stop: it's memorising (overfitting).

`the cat at` is too small to have an exam part. On Alice, `step3_bigram.py` prints both losses (see "Step 3 on Alice" below). Each round there uses a random batch, so the loss jumps a little; the printed numbers are averaged over 200 batches.

**`e^logit`:** `e` is a fixed number, 2.718. `e^3.04` = 2.718 to the power 3.04 = 20.91 (`math.exp(3.04)`). `e^0` = 1. `e^−5.98` = 1 ÷ 2.718^5.98 = 0.0025: tiny, but still positive. Big logits become much bigger, so the favourites stand out.

#### 1b. Logits → probabilities: "make positive", then divide (softmax)

After training, row `t` holds these logits. Turning them into probabilities takes two steps:

| Next | Logit | Step 1: make positive, `e^logit` | Step 2: ÷ total (41.90) | Probability |
|---|---|---|---|---|
| ␣ | 3.04 | 20.91 | 20.91 ÷ 41.90 | **49.9%** |
| a | −5.98 | 0.003 | | 0.0% |
| c | −3.19 | 0.041 | | 0.1% |
| e | −4.31 | 0.013 | | 0.0% |
| h | 3.04 | 20.92 | 20.92 ÷ 41.90 | **49.9%** |
| t | −4.40 | 0.012 | | 0.0% |

- **Make positive** (`e^logit`, `math.exp`): a logit can be negative, but a probability can't. `e^logit` turns any number into a positive one, and a big logit becomes a *much* bigger result, so the favourite stands out. A very negative logit becomes almost 0.
- **Divide by the total**: now the row adds up to 100%.
- Together these two steps are **softmax**.

The bigram learned exactly what the counts say: after `t`, `␣` and `h` are 50/50.

#### 1c. The loss: how surprised was it?

For each question: take the probability it gave the **right** answer, and the penalty is `−log(probability)`.

| # | Read | Answer | Before training: probability → loss | After training: probability → loss |
|---|---|---|---|---|
| 1 | `t` | `h` | 4.9% → 3.02 | 49.9% → **0.69** |
| 2 | `h` | `e` | 8.1% → 2.51 | 99.8% → 0.00 |
| 3 | `e` | `␣` | 17.5% → 1.75 | 99.9% → 0.00 |
| 4 | `␣` | `c` | 12.2% → 2.11 | 50.0% → **0.69** |
| 5 | `c` | `a` | 38.9% → 0.94 | 99.9% → 0.00 |
| 6 | `a` | `t` | 25.7% → 1.36 | 99.9% → 0.00 |
| 7 | `t` | `␣` | 3.7% → 3.29 | 49.9% → **0.69** |
| 8 | `␣` | `a` | 4.9% → 3.01 | 49.9% → **0.69** |
| 9 | `a` | `t` | 25.7% → 1.36 | 99.9% → 0.00 |
| | | **Average (the loss)** | **2.149** | **0.309** |

The bigram **can't go lower than 0.31**. On the 4 tricky questions it only sees `t` or `␣`, so the best it can do is 50/50: four penalties of 0.69, averaged over 9 questions = 0.31. Only more context can fix that.

### 2. The GPT-style model (d = 8)

Three stages instead of one table. **366** numbers in total, against the bigram's 36.

#### 2a. Embeddings: each character becomes 8 numbers

The **embedding table** has one row per vocabulary character (6 rows) and **d = 8** columns. Each row is the character's **token embedding**: a **vector**, which simply means a list of numbers, here 8 numbers that describe the character. They start random, and training adjusts them. After training:

| Char | n1 | n2 | n3 | n4 | n5 | n6 | n7 | n8 |
|---|---|---|---|---|---|---|---|---|
| ␣ | −1.94 | −1.14 | −0.43 | −2.00 | −0.65 | −1.20 | −1.48 | −1.21 |
| a | −0.26 | 0.92 | −1.28 | 0.42 | −0.68 | 2.34 | 0.83 | 1.01 |
| c | −1.28 | −1.87 | 1.25 | 0.15 | 0.76 | −0.41 | −1.30 | 1.25 |
| e | 1.18 | 0.19 | −2.19 | −1.77 | 0.60 | −1.17 | −0.42 | −0.24 |
| h | 2.60 | 0.56 | 0.62 | −0.78 | 0.64 | 0.47 | 0.45 | −1.07 |
| t | −0.75 | −0.22 | −0.20 | 0.26 | 3.03 | −0.65 | 1.45 | −0.78 |

The single numbers mean nothing on their own. What matters is that training put them where they help the guesses. A second, similar table adds a **position stamp** (9 rows × 8), so the model knows *where* each character is, not just *which* character it is.

#### 2b. Attention: each position looks back at earlier ones

At every position, attention decides **how much to look at each earlier character** (never later ones: that's the mask). Those "how much" numbers are percentages made with **softmax again**, so they add up to 100%. Then it mixes in information from the characters it looked at. The 8 numbers at that position change from "just this character" to "this character, plus what came before".

What it learned to look at for the two tricky `t`/`␣` cases, after training:

| # | Read so far | Needs to answer | Where attention looked | Result |
|---|---|---|---|---|
| 1 | `t` | `h` | itself 100% (it's the first character) | `h` **100%** |
| 7 | `the␣cat` | `␣` | the `e` (3rd character): **98%** | `␣` **100%** |
| 4 | `the␣` | `c` | itself 100% (its position stamp tells it this is the first space) | `c` **100%** |
| 8 | `the␣cat␣` | `a` | the `h` (2nd character): **71%**, the `t` (7th character): 29% | `a` **100%** |

For question 7, the bigram saw only `t`. The attention model also saw an `e` earlier in the text, which tells this `t` apart from the very first one. That's the whole point of attention: **use earlier characters to decide**.

#### 2c. Output layer: 8 numbers → 6 logits → probabilities

The output layer turns each position's 8 numbers into **one logit per vocabulary character** (6 logits), then softmax turns them into probabilities, exactly as in 1b. For question 7 (`the␣cat` → ?):

| Next | ␣ | a | c | e | h | t |
|---|---|---|---|---|---|---|
| Logit | **14.28** | −3.77 | −5.97 | −6.08 | −3.30 | 1.41 |
| Probability | **100%** | 0% | 0% | 0% | 0% | 0% |

#### 2d. Loss

| | Before training | After training |
|---|---|---|
| Bigram | 2.149 | **0.309** (stuck: can't fix the 4 tricky questions) |
| GPT-style, d = 8 | 2.095 | **0.000** (every question right) |

Blind guessing among 6 characters would be `−log(1/6)` = 1.79. Both models start near there, a bit worse because their random start isn't evenly spread.

**Honest note:** with only 10 characters, the GPT-style model can simply **memorise** them (the position stamp alone can tell question 4 from question 8). On Alice, with 144,599 characters, memorising every position is impossible, so attention to earlier characters is what does the work. And the exam (validation) text is how we check it learned rather than memorised.

### 3. The five ideas in one line each

| Idea | In plain words |
|---|---|
| **Embedding** | Look up each character's row of d numbers, its token embedding (6 × 8 here, 75 × 64 for Alice). |
| **Attention** | At each position, decide how much to look at each earlier character, then mix their information in. |
| **Make positive (`e^logit`)** | Turn any logit, even a negative one, into a positive number; big logits grow much bigger. |
| **Softmax** | Make positive, then divide by the total: logits become probabilities that add up to 100%. |
| **Loss** | `−log(probability given to the right answer)`, averaged over all questions: 0 = perfect, higher = more surprised. |

```
BIGRAM:  character → its row in the 6×6 table (logits) → softmax → probabilities → loss
GPT:     character → embedding (8 numbers) + position stamp
                   → attention (mix in earlier characters)
                   → output layer (6 logits) → softmax → probabilities → loss
```

---

## Step 3 on Alice: the real run

> Every number of this step, shrunk to a 10 × 10 table you can check by hand: [Bigram-10x10.md](Bigram-10x10.md).

Script: [`step3_bigram.py`](step3_bigram.py). All outputs below are from `uv run character/step3_bigram.py data/alice.txt` (about 10 seconds on a laptop CPU).

| Step | What happens | Result |
|---|---|---|
| 1. Create the table | 75 × 75 random logits | after `t`, `h` gets only 0.19% |
| 2. One round | guess → loss → nudge | `h`: 0.19% → 0.53%, loss 6.28 → 5.24 |
| 3. Training | 10,000 rounds × 256 questions | loss 4.66 → **2.41** |
| 4. Look inside | trained vs. counted | `t→h` 29% (counted 31%), `q→u` 99% |
| 5. Writing | pull a "marble" from each row's bag | `“Yo hou ag d tyak. we t hest, Quse stop…` |

### 1. Create the table

**What:** a 75 × 75 table, one row per current character, one column per next character, every cell a **random logit**. **Why random:** the model knows nothing yet. Training needs starting numbers to adjust, and random gives no character a head start. **How:** `nn.Embedding(75, 75)`.

```
Row 't' before training (4 of its columns):
  next w      logit  3.131   probability 17.08%
  next e      logit  1.432   probability  3.12%
  next space  logit  0.438   probability  1.16%
  next h      logit -1.382   probability  0.19%
  The random favourite after 't' is 'w' (17.1%).
Fair guessing would give every character 1/75 = 1.33%.
```

**How the probability is worked out** (softmax, for `e`): make all 75 logits positive with `e^logit` (`math.exp`): `e^1.432` = 4.19. Add up all 75 positive numbers: 134.07. Divide: 4.19 ÷ 134.07 = **3.12%**. All 75 probabilities add up to 100%.

**The table stores only logits.** The probabilities are worked out fresh, from the current logits, every time they're needed, and then thrown away.

### 2. One training round, shown slowly

One real question from Alice: **after `t` comes `h`** ("**th**e"). The question (from `x`) picks the **row**, the answer (from `y`) picks the **column** that counts as right.

- **A. Guess:** row `t` → softmax → probability of `h` = 0.19%.
- **B. Loss:** `−log(0.0019)` = **6.28** (very surprised).
- **C. Nudge**, using the probabilities: the right answer goes **up by (1 − its probability)**, every other character goes **down by its own probability**.
- **D. Save:** the new logits replace the old ones in the table.

| Next char | Old logit | Old `e^logit` | Old probability (÷ 134.07) | Nudge | New logit | New `e^logit` | New probability (÷ 128.22) |
|---|---|---|---|---|---|---|---|
| `w` | 3.131 | 22.900 | 17.08% | − 0.171 | 2.960 | 19.305 | 15.06% |
| `e` | 1.432 | 4.189 | 3.12% | − 0.031 | 1.401 | 4.060 | 3.17% |
| space | 0.438 | 1.549 | 1.16% | − 0.012 | 0.426 | 1.531 | 1.19% |
| `h` ✓ | −1.382 | 0.251 | 0.19% | **+ 0.998** | −0.384 | 0.681 | **0.53%** |
| the other 71 | | 105.18 together | | | | 102.65 together | |
| **Total** | | **134.07** | 100% | | | **128.22** | 100% |

Loss: 6.28 → **5.24**. The script does this on a copy of the table, so it doesn't affect the real training.

**`e` was pushed down but its probability went up** (3.12% → 3.17%): its own number shrank a little (−3%), but the total shrank more (−4%, mostly because `w` fell hard). A probability is a **share of the total**, so all the probabilities affect each other.

**In a real batch** there are many questions at once. Chunk 0 of a batch, `x` = `'Why, the'`, `y` = `'hy, they'`, gives 8 questions (`W→h`, `h→y`, `y→,`, `,→␣`, `␣→t`, `t→h`, `h→e`, `e→y`). Each one nudges **its own row**. If two questions use the same row (here `h→y` and `h→e`), their nudges are added together. Rows no question uses aren't touched that round.

### 3. Training: repeat the round 10,000 times

```
1. get_batch  → 32 chunks × 8 characters = 256 new random questions + answers
2. guess      → each question looks up its row → softmax → probability of its answer
3. loss       → average of the 256 penalties
4. nudge      → loss.backward() works out the nudges, optimizer.step() applies them
```

| Setting | Value | Why |
|---|---|---|
| `BATCH_SIZE` | 32 chunks (= 256 questions) | a common default: small batches give jumpy nudges, huge ones are slow |
| `LEARNING_RATE` | 0.01 | each nudge is multiplied by this: small, gentle steps, so one unusual batch can't over-correct |
| `TRAIN_STEPS` | 10,000 | 2.56 million questions: each part of the book is seen about 20 times |
| optimizer | AdamW | a smarter nudger that adjusts its step sizes as it goes; same idea |

The batch size, learning rate and number of rounds are **settings we choose** (hyperparameters), not worked out from the data.

```
  round  train loss   val loss
      0       4.656      4.656
    100       3.656      3.653
    500       2.552      2.537
  1,000       2.454      2.441
  2,000       2.428      2.417
  3,000       2.422      2.415
  5,000       2.418      2.409
  7,500       2.416      2.410
 10,000       2.416      2.412
```

- One batch's loss jumps around (rounds 0, 1, 2: 4.677, 4.607, 4.698), so each printed number is the **average over 200 batches**.
- It **starts at 4.656**, worse than fair guessing (4.32), because the random table is lopsided.
- It **drops fast, then flattens**: after about 3,000 rounds, more rounds change almost nothing. That's the sign to stop.
- **Train and validation stay together**: it does as well on exam text it never studied, so it isn't memorising.
- **2.41 is the bigram's floor.** Plain counting on the training text gives 2.411: training rediscovered the counts by itself.
- In plain words: e^−2.41 ≈ 0.09, so it gives the right next character about **9%** on average (it started at about 1%).

### 4. Look inside: trained vs. counted

```
After 't':
  h      trained  29.2%   counted  31.0%
  space  trained  24.1%   counted  25.1%
  o      trained  10.5%   counted   9.8%
  e      trained   6.6%   counted   6.9%
  i      trained   4.9%   counted   4.6%
After 'h':
  e      trained  48.4%   counted  51.5%
  a      trained  14.2%   counted  14.5%
  i      trained  11.2%   counted  10.7%
  o      trained   8.9%   counted   7.6%
  space  trained   7.3%   counted   6.9%
After 'q':
  u      trained  98.8%   counted  99.2%
After '.':
  \n     trained  44.7%   counted  43.7%
  space  trained  31.2%   counted  34.5%
  ”      trained  20.1%   counted  18.8%
```

(Counted on the training text only, 90% of the book, so row `t` has 9,284 pairs instead of 10,345.)

- `t→h` went from 0.19% (random) to **29.2%**; the random favourite `w` dropped from 17.1% to 0.8%.
- Nobody told it "q is followed by u": it learned that from questions alone.
- The trained **logits** are now spread far apart: likely pairs are big positive (`q→u` 3.81, `h→e` 3.09), impossible ones far negative (`t→M` −11.36; e^−11 ≈ 0.00002, practically 0%).

### 5. Writing: pull a marble from each row's bag

**Training vs. writing.** In training, the model never picks anything: we know the right answer from `y` and only check its probability. In writing there is no right answer, so the model **chooses**, by drawing.

**The bag of marbles.** Each row is a bag. After `\n`, the bag of 100 marbles holds 25 `\n`, 17 `“`, 7 `t`, 2 `h`, and 49 of other characters. Pull one marble, write it down, and go to **that** character's bag. `\n` is the single most likely, but 75 of the 100 marbles say something else, so most of the time you won't get it, like holding 25 of 100 raffle tickets. Checked: 1,000 picks after `\n` gave `\n` 256 times, `“` 181, `t` 79, `h` 23. In PyTorch: `torch.multinomial(chances, 1)`.

**Why not always take the top choice?** After `\n`, the top choice is `\n`, so it would write new lines forever. The bag gives variety while following the book.

The first 8 picks of the real run:

| Step | Current | Its top 3 probabilities | Picked (its probability) |
|---|---|---|---|
| 1 | `\n` | `\n` 25.1%, `“` 17.4%, `t` 6.7% | `h` (2.4%) |
| 2 | `h` | `e` 48.5%, `a` 14.2%, `i` 11.2% | `o` (8.9%) |
| 3 | `o` | `u` 19.7%, space 13.2%, `n` 13.0% | `n` (13.0%) |
| 4 | `n` | space 20.8%, `d` 18.0%, `g` 14.6% | `y` (1.5%) |
| 5 | `y` | space 44.7%, `o` 18.9%, `,` 8.0% | `o` (18.9%) |
| 6 | `o` | `u` 19.7%, space 13.2%, `n` 13.0% | `\n` (1.1%) |
| 7 | `\n` | `\n` 25.1%, `“` 17.4%, `t` 6.7% | `“` (17.4%) |
| 8 | `“` | `I` 19.7%, `W` 11.3%, `T` 9.2% | `Y` (4.8%) |

**The random table writes:**

```
CfhKvx”roCEQIvaDE0;_ykk]BZRyQjJMIR,qQ xZoKE0jKrfM0lf30’)WfUBR.A;T[D-CuWZn_-*sn*30;wDcSDkk”FTy‘,QKWF*
```

**The trained table writes:**

```
honyo
“Yo hou ag d tyak. we t hest, Quse stop s Mon plaim, as.” tasame Al y she lld. waknt the, witry int g ake toumuthithikny, d
I’t thelf wiroud s t_ciches mimo
cth apof-rtooubethanshilonen wh s se o merr t’t.
“Itheld p


Thioul b, at band comeesan tangay

Qusisqutoueis, ofelitutand o ou sa smands
```

**Learned:** spaces between word-sized chunks; real short words (`the`, `she`, `as`, `stop`, `we`, `at`, `band`); Alice-like pieces (`Quse`, `Al`); speech marks that open with `“` and close with `.”`; capitals after a new line or quote; paragraphs.

**Not learned:** real longer words (`tyak`, `wiroud`, `toumuthithikny`) and meaning. Every **pair** is fine, but the pairs don't add up to words, because it remembers only one character back. That is the limit step 4 (attention) fixes.

### Overfitting, for real: the same script on a short story

On a 2,914-character story (46 unique characters), the same script shows what memorising looks like:

```
  round  train loss   val loss
      0       4.304      4.208
    500       2.282      2.442
  1,000       2.210      2.429
  2,000       2.189      2.427
  5,000       2.180      2.466
 10,000       2.178      2.520
```

After about 2,000 rounds, the training loss keeps falling but the validation loss **rises**: the table is fitting the quirks of the 2,622 training characters, which don't hold in the 292 exam characters. On a text that short, it should stop at about 2,000 rounds. Alice is 50 times longer, so it never gets there.

### Why the loss stops at 2.41: the bigram sees only one character

Training is finished: the logits are as good as they can get (they match plain counting, above). Yet the loss stays at **2.41**, because the bigram's guess depends **only on the last character**. Real counts from the whole book (144,604 characters):

| What you have read | Times in Alice | What comes next |
|---|---:|---|
| `n` | 6,955 | space 18.5%, `d` 18.3%, `g` 16.4%, `e` 7.9% … |
| `nin` | 86 | `g` 94.2%, `e` 5.8% |
| `beginnin` | 14 | `g` **100%** |

Reading `beginnin`, the next letter is obviously `g`. The bigram sees only the last `n`, so it gives the same probabilities as after *every* `n` (in *and*, *in*, *an* …): its top choice is a **space** (18.5%), and `g` gets only 16.4%. The clue can also be in an earlier word: after `the Mock T` the next letter is `u` (*Turtle*) every time, but the bigram only sees the `T`.

So more training can't lower the loss: the information simply isn't in its one row. To guess better, the model must use **everything it has read**, not just the last character.

**Why not a bigger table?** One row for every combination of the last few characters:

| Looks back | Rows | Logits (rows × 75) |
|---|---:|---:|
| 1 character (the bigram) | 75 | 5,625 |
| 2 characters | 75 × 75 = 5,625 | 421,875 |
| 3 characters | 75³ = 421,875 | 31,640,625 |
| 8 characters (`beginnin`) | 75⁸ ≈ 1.0 × 10¹⁵ | ≈ 7.5 × 10¹⁶ |

Far too big, and almost all empty: the book has only 92,750 different 8-character pieces out of about 10¹⁵ possible ones, so nearly every row would never get a single question and would stay random. And each row learns alone: what `beginnin` learns doesn't help `Beginnin`.

**The solution: embedding vectors, with two tables.**

1. **Table 1, the token embedding (75 × 32):** each character gets one **vector**, a list of 32 numbers that describes it.
2. **The middle (attention, Step 4):** to use several characters, **mix their vectors**. The result is still 32 numbers, however many characters went in.
3. **Table 2, the output layer (32 × 75, + 75 bonuses):** turn those 32 numbers into 75 logits, then softmax as before.

```
bigram:       last character → its row → 75 logits                          (sees 1 character)
from step 4:  each character → a vector of 32 numbers
              → mix in the vectors of the characters before it (attention)
              → still 32 numbers → 75 logits                                 (sees the whole chunk)
```

The two tables **on their own** are just a squeezed bigram (75 × 32 + 32 × 75 + 75 = 4,875 numbers instead of 5,625, still one character back). The gain comes from the mixing in the middle, which vectors make possible: a row of 75 *logits* is an answer, while a vector is a *description* that can be combined with others. The result, in Step 5: validation loss **1.546** instead of 2.41.

> Every number of this, shrunk to 10 letters and vectors of 3: **[two tables at 10 × 10](Embedding-10x10.md)**. Table 1 and the output layer worked out by hand, one nudge through both tables, 5,000 nudges, and what the vectors learn.

---

## Step 4: Attention (the ideas, one small step at a time)

> **New to attention?** Start with [attention in words](Attention-in-words.md): the cat and "it", with easy made-up numbers, then come back here for the real ones.

### 4.1 The plan: what changes, what stays the same

The bigram reads only **one** character before guessing (see [why the loss stops at 2.41](#why-the-loss-stops-at-241-the-bigram-sees-only-one-character)). But the clue is often a few characters back: after just `c`, the next character is `e` only 31% of the time; after `Alic`, it's 100%. **Goal:** let the model read all 8 characters of the chunk and learn which ones matter.

**Stays the same:** questions and answers (`x`, `y`), softmax, loss, nudging, the training loop, train/validation loss, writing with marbles.

**Changes: only the middle.**

```
BIGRAM:     character → its row in the 75 × 75 table → 75 logits

ATTENTION:  character → A. embedding (its token embedding: a vector of numbers)
                      → B. + position stamp (which seat it sits in)
                      → C. attention (look back, borrow from helpful characters)
                      → D. output layer → 75 logits
```

**Why characters first, not words?** On the trimmed Alice, words give a vocabulary of 2,984 with only 35,519 tokens: about 12 examples per word, 1,331 words (45%) seen only once, and 209 exam words (6%) never seen in training. Characters give about 1,900 examples each and no unknown tokens. The attention code doesn't depend on the tokenizer, so words and BPE get the same model afterwards, compared side by side.

### 4.2 Embedding: each character gets a token embedding

A table of **75 rows × 32 numbers** (`nn.Embedding(75, 32)`; 32 is a setting we choose, called **d**). Each row describes one character. Random at first, adjusted by training.

| Char | ID | first 6 of its 32 numbers (random, before training) |
|---|---|---|
| `A` | 14 | −1.38, 0.49, −1.00, 0.03, −0.43, −0.98 |
| `c` | 45 | 0.64, −0.44, −1.00, 0.38, 0.04, 0.59 |

**Difference from the bigram:** a bigram row *is* the answer (75 logits for the next character). An embedding row is a **description** of the character itself, which can be **mixed** with the descriptions of earlier characters before guessing. Nobody decides what each number means; training finds useful ones.

For a chunk like `'Alice wa'`, the lookup gives one vector per character: shape `(8, 32)`.

#### What the vectors learned: which characters ended up close?

The column names in the made-up examples ([attention in words](Attention-in-words.md): animal, thing, past, now) are invented. In the real model nobody gives a column a meaning: the 32 numbers start random and training nudges them. So what did they become? Compare whole vectors with **cosine similarity**: 1 = pointing the same way, 0 = unrelated, −1 = opposite. Real numbers from the pretrained two-book model (86 characters):

```
uv run character/look_at_vectors.py
```

| Pairs | Average similarity |
|---|---:|
| vowel – vowel (a e i o u) | 0.168 |
| consonant – consonant (b c d f g h k l m n p r s t) | 0.076 |
| vowel – consonant | −0.126 |
| **digit – digit** (0–9) | **0.847** |

| Capital vs small | Similarity |
|---|---:|
| `Q` – `q` | 0.781 |
| `T` – `t` | 0.690 |
| `O` – `o` | 0.663 |
| `A` – `a` | 0.521 |

| Character | Its 5 nearest |
|---|---|
| `1` | `6` 0.845, `8` 0.844, `2` 0.840, `3` 0.789, `5` 0.789 |
| `.` | `?` 0.676, `!` 0.662, `:` 0.525, `]` 0.492, `)` 0.479 |
| space | `-` 0.809, `(` 0.756, new line 0.690, `“` 0.521, `‘` 0.506 |
| `o` | `O` 0.663, `a` 0.301, `0` 0.249, `y` 0.200, `]` 0.190 |
| `q` | `Q` 0.781, `j` 0.564, `J` 0.528, `c` 0.476, `C` 0.450 |
| `a` | `’` 0.536, `A` 0.521, `'` 0.467, `–` 0.339, `o` 0.301 |

- **Nobody told it** what a digit, a vowel or a capital is; it only learned to guess the next character. Characters **followed by similar things** got similar vectors: after any digit comes another digit or a space; after `.`, `?` or `!` a space or a new line. The same effect as `f` and `j` in [two tables at 10 × 10, Step 8](Embedding-10x10.md#step-8-what-the-vectors-learned).
- The groups show up only when whole vectors are compared: there is no "digit column" or "vowel column".
- Vowels vs consonants is a **small** effect; digits, sentence endings and capital/small pairs are strong.
- One oddity: `a` is closest to the apostrophe `’`. Why is a guess (perhaps both come before `t`, `s`, `l`, as in *can't*, *that's*, *all*); not checked.
- Limits: one measure, one model, 32 numbers. Similar vectors are a hint, not proof of what the model "knows".

### 4.3 Position stamp: which seat each character sits in

The same character always gets the same vector, wherever it is. In `Hatter`, both `t`s look identical, and `tea` would look like `eat`.

**Picture:** 8 kids in a row, each with a **name tag** (the token embedding). Two are called `t`. Add a **seat number** and they're different, and you know the order.

A second table, **8 rows × 32 numbers** (`nn.Embedding(8, 32)`), one row per seat, also learned. Each vector gets its seat's stamp **added**, number by number:

| Seat | Char | Name tag (made up, 3 numbers) | + Position embedding | = Final vector |
|---|---|---|---|---|
| 3 | `t` | 1, 0, 2 | 0, 5, 0 | **1, 5, 2** |
| 4 | `t` | 1, 0, 2 | 3, 0, 1 | **4, 0, 3** |

```python
x = token_table(ids) + position_table(torch.arange(8))   # shape (8, 32)
```

### 4.4 Attention: look back, pick the helpful characters, borrow what they know

The model has read `Alice wa` and must guess what comes next. The bigram saw only `a` (`s` 13%). With attention:

1. **Look back** at the characters before it (never ahead: the future isn't written yet).
2. **Decide who's useful**, splitting 100 points: `A l i c e ␣` get 0, `w` gets **95**, `a` itself 5. ("`wa`" usually starts "**was**".)
3. **Borrow information:** mix in 95% of what `w` knows. The vector now means "an `a` right after a `w`".
4. **Guess:** `s` **67%**.

**Where the points come from:** they start random and are nudged by training, like the bigram's table. What a trained model learned to look at (real run):

| Read so far | Where it looks most | Its guess | Bigram's guess |
|---|---|---|---|
| `Alice wa` | `w` 95% | `s` 67% ("was") | `s` 13% |
| ` said th` | `t` 88% | `e` 75% ("the") | `e` 48% |
| `the Quee` | `Q` 37%, four places back | `n` 29% ("Queen") | `n` 7% |

#### Question, label, message (query, key, value) in plain words

**A library picture.** You're looking for "a book about cooking pasta":

| | In the library | Name |
|---|---|---|
| What you're looking for | "a book about cooking pasta" | **query** (question) |
| What's on each book's spine | "Italian Cooking", "World History", "Pasta at Home" | **key** (label) |
| What's inside each book | the actual contents | **value** (message) |

Compare your question with every spine; the better the match, the more attention that book gets; then read mostly the insides of the best matches. The **spine isn't the content**: it only helps you find the book. That's why keys and values are separate.

**In our model, `Alice wa` → ?** Every character is a book on the shelf.

- The last `a` makes a **query**: "I'm looking for the letter right before me, one that tells me how this word goes on."
- Every earlier character shows a **key**: `A` "a capital, far back, starting a name"; `e` "a vowel ending a word"; space "a gap between words"; `w` "a `w`, right before you, starting a word".
- Question vs. labels → points: `w` 95, `a` 5, the rest 0.
- The `a` takes 95% of `w`'s **value** ("a `w`-word just began"), adds it to its vector, and guesses `s` ("was").

**Each character plays two roles:** asking for help (its query), and being found and giving help (its key and value). What makes you easy to **find** isn't what's useful to **hand over**, so the model learns them separately: three learned tables turn each vector into its query, key and value, all starting random and nudged by training.

**In one line:** query = what I'm looking for; key = what I am, so others can find me; value = what I give to whoever picks me.

**Inside, for the curious:** each character makes a **question** (query) ("what am I looking for?"), a **label** (key) ("what am I?") and a **message** (value) ("what I share"), each by multiplying its vector by a learned 32 × 32 table. Points = how well my question matches each earlier label (multiply number by number, add up), with future seats set to 0% (the **mask**), then softmax so the points add up to 100%. The borrowed information is the messages mixed by those percentages, added to my own vector.

In a quick run, even this single, simple attention lowered the exam loss from the bigram's **2.41 to 2.18**.

### 4.5 Output layer: turning the vector back into a guess

After attention, the last character's vector is **32 numbers** ("an `a`, in seat 8, right after a `w`"). To guess, the model needs **one logit for each of the 75 characters**. 32 numbers in, 75 logits out: that's the output layer's only job.

**The picture: an output layer of 75 rows**, one per character. Each row reads the same vector and gives one logit: "how much does this vector make me think *my* character comes next?"

- Row `s` reads "an `a` right after a `w`": "that's *was*, I'm next!" → high logit.
- Row `Q` reads the same vector: "*waQ*? Never." → very low logit.

**How an output row makes its logit: its own weights**, 32 numbers. Logit = vector × weights, number by number, added up (the same "multiply and add" as in attention). Made-up example with 3 numbers:

```
vector:            2,  1,  0
row s weights:    2,  1,  0   →  2×2 + 1×1 + 0×0       =  5   ← s is likely
row Q weights:   −1,  0,  3   →  2×(−1) + 1×0 + 0×3    = −2   ← Q is unlikely
```

The weights start random and are nudged by training. All 75 output rows' weights form a **75 × 32** table, plus one small bonus number per row (also learned).

**Then it's the bigram again:** 75 logits → softmax → probabilities → loss and nudge (training), or pull a marble (writing).

Real numbers, the vector for `Alice wa`:

| Output row | Logit | Probability |
|---|---|---|
| `s` | 5.96 | **67.3%** ("was") |
| `y` | 3.82 | 8.0% ("way") |
| `t` | 3.42 | 5.3% |
| `n` | 3.05 | 3.7% |
| space | 1.00 | 0.5% |
| `Q` | −9.64 | 0.0% |

| | What the output layer reads | Guess after `…wa` |
|---|---|---|
| Bigram | just "I'm an `a`" | `s` 13% |
| Attention | "an `a`, in seat 8, right after a `w`" | `s` **67%** |

The output layer and the softmax are the same; the attention model's output layer just reads a **richer vector**.

#### The weights, in plain words

**An output row's weights are its list of 32 "how much I care" numbers, one for each of the 32 numbers on the vector.**

- A **big positive** weight: "when this part of the vector is high, that's good news for me".
- A **negative** one: "when this part is high, that's bad news for me".
- **Near zero**: "I don't care about this part".

Think of a hiring panel reading the same CV (the vector). The CV has 32 lines. Each output row is like a panel member with their own scoring sheet (weights): one weighs "Python" heavily, another doesn't care about it at all. Same CV, different sheets → different logits.

To make its logit, an output row multiplies each vector number by its own weight and adds all 32 results up.

**Real numbers** (the trained model with 4 heads + thinking layer; vector for `Alice wa`; rounded to 2 decimals, so a product can look a little off):

| Vector position | Vector number | Row `s` weight | Vector × weight |
|---|---|---|---|
| 1 | 4.00 | 0.20 | 0.78 |
| 2 | 0.88 | 0.07 | 0.06 |
| 3 | 2.51 | 0.06 | 0.15 |
| 4 | −0.57 | 0.09 | −0.05 |
| 5 | 0.74 | 0.19 | 0.14 |
| 6 | 3.31 | −0.08 | −0.27 |
| … 26 more … | | | |
| **Sum of all 32** | | | **8.09** |

Where row `s`'s logit mostly comes from (biggest products):

| Vector position | Vector number | Row `s` weight | Vector × weight |
|---|---|---|---|
| 27 | 3.13 | 0.47 | **+1.46** |
| 30 | 4.27 | 0.34 | **+1.44** |
| 29 | 2.67 | 0.52 | **+1.40** |

Now look at **the same vector positions** for the space row:

| Vector position | Vector number | Space row weight | Vector × weight |
|---|---|---|---|
| 27 | 3.13 | −0.52 | **−1.62** |
| 30 | 4.27 | −0.90 | **−3.84** |

Same vector numbers, opposite weights. Vector positions 27 and 30 are high when the text is "in the middle of a word like *wa…*". Row `s` has learned "that's good for me", and the space row has learned "that's bad for me: a word isn't over after *wa*".

All four output rows side by side (same vector):

| Output row | Weights part (sum of 32) | Bonus | Logit | Probability |
|---|---|---|---|---|
| `s` | 8.09 | 0.93 | 9.02 | **89.6%** |
| `y` | 6.99 | −0.36 | 6.63 | 8.2% |
| `e` | 1.82 | 0.68 | 2.50 | 0.1% |
| space | −2.34 | 1.52 | −0.82 | 0.0% |

(These are from the bigger model, so `s` is 89.6% here vs. 67.3% in the single-attention table above.)

**Nobody writes the weights.** They start as random numbers. In every training round, the nudge pushes each weight a little:

- When `s` was the right answer, output row `s`'s weights move toward this vector, so the same kind of vector gets a higher logit next time.
- The output rows that wrongly gave a high logit move away from it.

After 10,000 rounds, the weights are what you see above. All 75 rows' weights stacked together are the output layer's **75 × 32 table** (2,400 numbers). In PyTorch it's `output_layer.weight`, and each row is one character's weights.

**Why "weights".** It's the general ML word for any learned "how much I care" numbers. The question (query), label (key) and message (value) tables, the thinking-layer tables and the projection are all weights too, in other parts of the model.

#### The bonus number (bias)

One extra learned number added **at the end** of a multiply-and-add:

```
logit = (vector × weights, number by number, added up)  +  bonus
```

The weights part depends on the vector ("what does this vector tell me?"). The bonus **doesn't**: it's the output row's **head start**, the same every time, i.e. "how common am I, in general?". Real bonuses from the trained model (4 heads + thinking layer):

| Output row | Bonus | Appears in Alice |
|---|---|---|
| space | +1.52 (highest) | 24,617 times |
| `t` | +0.93 | 10,345 |
| `e` | +0.68 | 13,552 |
| `Z` | −2.30 | once |
| `ù` | −2.59 | once |
| `0` | −2.84 (lowest) | once |

Nobody set these: training nudged common characters to a positive head start and rare ones to a negative one. For `Alice wa` → row `s`: weights part 8.09 + bonus 0.93 = logit 9.02. Most comes from the vector; the bonus is a small push.

**Why have it?** Without bonuses, an all-zero vector would give every character the same probability; the bonus lets the model say "when in doubt, a space is a better bet than a `Z`".

**Where else:** every table marked "+ bonus" has one bonus per output: the output layer (75: each character's head start), thinking "spread out" (128: how easily each detector fires; positive = fires readily, negative = stricter), thinking "squeeze back" (32) and the projection (32). The question, label and message tables have none (`bias=False`), the usual choice for attention.

### 4.6 The real run on Alice

Script: [`step4_attention.py`](step4_attention.py). Run it with `uv run character/step4_attention.py data/alice.txt` (about 15 seconds on a laptop CPU). The training loop, batch size (32 chunks = 256 questions), learning rate (0.01) and 10,000 rounds are the same as step 3.

**1. The model's parts** (every number in it starts random and is nudged by training):

```
  A. token embeddings               75 × 32    2,400 numbers
  B. position embeddings              8 × 32      256 numbers
  C. attention: question    32 × 32    1,024 numbers
     attention: label       32 × 32    1,024 numbers
     attention: message     32 × 32    1,024 numbers
  D. output layer           75 × 32    2,475 numbers   (75 rows × 32 weights + 75 bonus numbers)
  Total                                8,203 numbers   (bigram: 5,625)
```

Not many more numbers than the bigram, but used in a much smarter way.

**2. Training:**

```
  round  train loss   val loss
      0       4.724      4.720
  1,000       2.253      2.259
  2,000       2.215      2.222
  5,000       2.187      2.197
  8,000       2.164      2.181
 10,000       2.161      2.183
Bigram (step 3) validation loss: 2.41
```

- **The exam loss drops from the bigram's 2.41 to 2.18.** e^−2.18 ≈ 0.11, so it now gives the right next character about **11%** on average (the bigram: about 9%). The loss can't be compared directly with text quality, but lower is better and the gap is clear.
- Train and validation stay close: still learning, not memorising.
- It flattens after about 2,000 rounds; the small ups and downs after that are noise.

**3. Look inside: where the last character looks before guessing:**

```
'Alice wa'   looks at: w 95%  a 5%              guesses: s 67%, y 8%, t 5%
' said th'   looks at: t 88%  ␣ 8%              guesses: e 74%, ␣ 8%, a 6%
'the Hatt'   looks at: t 68%  H 23%  t 9%       guesses: ␣ 31%, e 18%, h 8%
'the Quee'   looks at: Q 37%  e 32%  e 28%      guesses: n 29%, e 20%, ␣ 17%
```

It learned to look at useful characters on its own (`w` for "was", the `Q` four places back for "Queen"). It's not perfect: after `the Hatt` it guesses a space (31%) before `e` (18%), because one single attention gets only **one look** per guess.

**4. Writing** (it reads the last 8 characters before each pick, instead of the last 1):

```
hony:
“You Queag diny, shes the st, she ourss sflelf laim, an.” The musel youn tle Dor adige sid itry int gonk thoumpat ice then

I’l thelf inyoud,” s_cie_ s mime
chas eary to gart dow the Ther was extar or tho.
“It” ta phie! Turver, aid and somesse
 vallt Aliceewbit_ eis,” Aliicutardoo ou say mands
```

**Compared with the bigram:** more real words (`You`, `she`, `the`, `The`, `to`, `was`, `It`, `and`, `say`), and **`Alice`** appears (`Aliceewbit`, `Aliicutardoo`), as does something like `Queen` (`Queag`). Sentences still don't make sense: it only ever sees 8 characters, and has one look per guess.

**Next improvements** (what real GPT models add): several attentions at once ("heads", each asking a different question), a small "thinking" layer after attention, several such blocks stacked, and a longer context than 8 characters.

### 4.7 Upgrades, one at a time

Each upgrade is tried on its own, everything else unchanged (same data, settings and 10,000 rounds). They'll all go into one script at the end (`step5_tiny_gpt.py`).

#### 4.7a Several attentions at once ("heads")

**The problem:** one attention looks back **once** and must split its 100 points over every clue. In `the Quee` it needs two clues at once (the `Q` far back, and the `e e` just before), so it spread its points (`Q` 37%, `e` 32%, `e` 28%) and was unsure: `n` only 29%.

**The idea:** 4 helpers instead of 1. Each does its own "look back, pick, borrow", with its own question, so each can learn to look for a **different** clue. Like asking four friends to read a sentence for you: one checks the last letter, one the start of the word, one looks for a capital, and so on.

> **The same idea in words (made-up numbers):** in "the cat sat on the mat and it ___", the next word is one of *purred*, *purrs*, *ripped*, *rips*. "it" needs two clues: **who?** (cat → purr, not rip) and **when?** (sat → past, not now). One head's shares add up to 100%, so it can't look hard at both. Head 1 asks "animal?" and gives cat 90.07%; head 2 asks "time word?" and gives sat 88.64%. Their reports go side by side, are blended and added to "it":
>
> | What "it" used | purred | purrs | ripped | rips |
> |---|---:|---:|---:|---:|
> | nothing | 25% | 25% | 25% | 25% |
> | head 1 only (who?) | 49.97% | 49.97% | 0.03% | 0.03% |
> | head 1 + head 2 (who? + when?) | **99.85%** | 0.08% | 0.07% | 0.00% |
>
> Every number worked out: [attention in words, Step 6](Attention-in-words.md#step-6-several-heads-purred-purrs-ripped-or-rips).

**Each head reads the whole vector.** The 32 numbers are *not* cut into 4 slices on the way in. Every head reads all 32, and each has its own three small tables (32 × 8) for its question (query), label (key) and message (value), so each turns the same vector into a different question. What's smaller is the report each head brings back: 8 numbers. Like four friends who each read the **whole** page and write a short note; the four notes stapled together (8 + 8 + 8 + 8 = 32) are then blended by the **projection** and added to the vector.

**Two different 8s.** "8 numbers per head" is 32 ÷ 4 heads. "8 characters" is the context length. They're equal by coincidence: with 2 heads each report would be 16 numbers; with a context length of 16 there would be 16 seats, and still 8 numbers per head. Each head works on every seat, so one head's output is 8 seats × 8 numbers, and the 4 heads together give 8 seats × 32: an updated vector for every seat.

**Keeping the size fair:** each head works with 8 numbers (32 ÷ 4). Their 4 results are put side by side (32 again), and a small 32 × 32 table (the **projection**) blends them before adding to the vector. Total: 9,259 numbers (was 8,203).

| Model | Exam loss |
|---|---|
| Bigram | 2.41 |
| 1 attention | 2.18 |
| **4 heads** | **2.06** |

What each trained head looks at in `the Quee`:

| Head | Looks most at | Probably learned |
|---|---|---|
| 1 | `u` 98% | what came after the capital |
| 2 | the last `e` 91% | the letter right before me |
| 3 | `Q` 100% | which capital started this word |
| 4 | the other `e` 84% | the letter before that |

| Chunk | 1 attention | 4 heads |
|---|---|---|
| `the Quee` → `n` | 29% | **92%** |
| `the Hatt` → `e` | 18% (space was the top guess) | **52%** (now the top guess) |
| ` said th` → `e` | 74% | **84%** |
| `Alice wa` → `s` | 67% | 67% |

Nobody assigned the jobs: the heads split the work on their own, because that lowered the loss.

**Where the 92% comes from.** The head percentages above are *where each head looked*, not probabilities for the next letter. The 92% comes from the usual softmax at the very end:

1. **Each head brings back 8 numbers**, borrowed using its points (head 3, which looked at `Q`, brings back 0.65, 1.97, −1.18, …).
2. **Side by side:** 4 × 8 = 32 numbers. The projection blends them and adds them to the character's own vector: `−0.02, 0.72, −1.18, 0.04, …` ("an `e` in seat 8") becomes `−0.85, 1.12, 0.21, −0.24, …` ("…in a word that started with Q-u and ends in ee").
3. **The 75 output rows give the new vector its logits:** `n` 7.43, `f` 3.38, `r` 3.10, `l` 3.09, space 2.92, …
4. **Softmax:**

| Output row | Logit | `e^logit` | ÷ total 1,839.4 | Probability |
|---|---|---|---|---|
| `n` | 7.43 | 1,687.5 | 1,687.5 ÷ 1,839.4 | **91.7%** |
| `f` | 3.38 | 29.3 | | 1.6% |
| `r` | 3.10 | 22.2 | | 1.2% |
| `l` | 3.09 | 22.0 | | 1.2% |
| space | 2.92 | 18.5 | | 1.0% |
| other 70 | | 60.0 | | 3.3% |

`n`'s logit is about 4 above the next one, and "make positive" turns that gap into 1,687.5 vs 29.3. With one attention, the vector didn't carry both clues clearly, so `n`'s logit wasn't far ahead, which gave only 29%.

```
“fhery for Quear daryausidert hes.

Whe Queents Mock to mustl.” Alice sel youn tle on, and the, with wint gook thoum-at it hey now it thelf...
chas ear-rroughe wan hem! There sele of sor tho.
“It” said
ter some as at eand she lit
```

More real words and names: `Queen(ts)`, `Mock`, `Alice`, `said`, `and the`, `with`, `There`, `she`, `some`.

#### 4.7b The thinking layer

**The problem:** attention **gathers** clues (like a detective interviewing witnesses: "I saw a `Q`", "there's an `e` before you"), but then the vector goes straight to the output layer. Nobody sits down and **combines** the clues: "Q… u… ee… that's *Queen*!"

> **The same idea in words (made-up numbers):** after attention, "it" in "the cat sat on the mat and it ___" carries "animal" (from cat) and "past" (from sat) as two separate numbers. A detector with weights [1, 0, 1, 0] (animal, past) and bonus −1 fires only when **both** are there: 1 + 1 − 1 = 1 stays, but 1 + 0 − 1 = 0 and 0 + 0 − 1 = −1 become 0 after ReLU. That "animal AND past" detector pushes the guess *purred* from 99.85% to **99.99%**. Every number: [attention in words, Step 7](Attention-in-words.md#step-7-the-thinking-layer-animal-and-past).

**The idea:** after attention, every seat gets a small **thinking layer** that works on its own vector only, using what it already holds plus what it just borrowed.

```
attention:       talk to the others  (gather clues)
thinking layer:  think alone         (combine the clues)
```

**How: 128 little detectors.**

1. **Spread out:** the vector's 32 numbers → **128** (a learned 32 × 128 table). Each of the 128 is a detector for one pattern ("end of *Queen*?", "middle of a word?"): positive = "yes, I see it", negative = "no".
2. **Switch off the "no"s:** negative → 0, positive stays (**ReLU**).
3. **Squeeze back:** 128 → 32 (a learned 128 × 32 table).
4. **Add to the vector**, like attention's result.

For the vector of `the Quee`, the first 8 detectors:

```
before:  3.25  −2.92  −1.06  −2.76  −1.53  −1.60  −1.48  0.81
after:   3.25   0      0      0      0      0      0     0.81
```

Only **12 of the 128** fired for this vector; different vectors light up different detectors.

**Why switch off negatives?** Without it, "spread out" then "squeeze back" are two rounds of multiply-and-add, which is no more powerful than one. The on/off switch lets detectors decide ("only if `Q` **and** `ee`"). **Why 128?** 4 × 32, the standard choice in GPT models. It adds 8,352 numbers (total 17,611).

| Model | Exam loss |
|---|---|
| Bigram | 2.41 |
| 1 attention | 2.18 |
| 4 heads | 2.06 |
| **4 heads + thinking layer** | **1.94** |

| Chunk | 4 heads | + thinking layer |
|---|---|---|
| `the Quee` → `n` | 92% | **99%** |
| `the Hatt` → `e` | 52% | **83%** |
| `Alice wa` → `s` | 67% | **90%** |
| ` said th` → `e` | 84% | 84% |

```
Contay for Queen dery, she it her.

Queend; she Mous any feas.” The me they she low. Therself
it it remon gook thout a becphon, andiy they thisoad not_ it, side the shappearto getted she one, whast extale rey of Ragat a’re Dormould shooke net, ands a down, anderisbillled troweliick at of I say mants
```

`Queen` is spelled right; `she`, `her`, `they`, `side the`, `a down`, `I say`; near-words `Therself` (herself), `Dormould` (Dormouse).

**"Talk to the others, then think alone" is one block**, the building block of every GPT model.

#### ReLU, in detail

ReLU is a rule applied to **each number on its own**: **negative → 0, positive → keep it.**

| Input | −3 | −1 | −0.5 | 0 | 0.5 | 1 | 3 |
|---|---|---|---|---|---|---|---|
| ReLU | 0 | 0 | 0 | 0 | 0.5 | 1 | 3 |

(Name: "rectified linear unit"; "rectified" is an old electrical word for "letting current through in one direction only".)

**Why it's needed: without it, two tables are no better than one.** One-number example, spread out = ×2, squeeze back = ×3:

```
without ReLU:   1 → ×2 = 2  → ×3 = 6        −1 → ×2 = −2 → ×3 = −6     always just "×6": one table
with ReLU:      1 → ×2 = 2  → 2 → ×3 = 6    −1 → ×2 = −2 → 0 → ×3 = 0  switched off: a decision
```

With the switch, the layer behaves **differently depending on the input**, which is what makes each of the 128 numbers a detector. Tables alone are **linear** (they only scale and add); a switch makes the layer **non-linear**. Any switch used like this is an **activation function**.

**Other switches:**

| Name | Rule, in plain words | −3 | −1 | 0 | 1 | 3 |
|---|---|---|---|---|---|---|
| ReLU | negatives → 0, positives stay | 0 | 0 | 0 | 1 | 3 |
| Leaky ReLU | like ReLU, but negatives keep a small trickle (×0.1) | −0.3 | −0.1 | 0 | 1 | 3 |
| GELU | a *smooth* ReLU: big negatives → 0, small ones fade out gently | −0.00 | −0.16 | 0 | 0.84 | 3 |
| SiLU (Swish) | another smooth ReLU, very close to GELU | −0.14 | −0.27 | 0 | 0.73 | 2.86 |
| tanh | squashes everything into −1 … 1 | −1.00 | −0.76 | 0 | 0.76 | 1.00 |
| sigmoid | squashes everything into 0 … 1, like a dimmer | 0.05 | 0.27 | 0.5 | 0.73 | 0.95 |

- **ReLU**: simplest and fastest.
- **Leaky ReLU**: a detector that is always off never gets nudged ("dead"); the trickle keeps it alive.
- **GELU**: used by GPT-2 and GPT-3; the smooth edge makes training a little easier.
- **SiLU**: used in many newer models (e.g. Llama, inside a variant called SwiGLU).
- **tanh, sigmoid**: older; they flatten out for big numbers, which slows learning in deep models. Sigmoid is still used where a 0-to-1 "how much" is needed.

**Real test on Alice** (same model and training, only the switch changed, one run each):

| Switch in the thinking layer | Exam loss |
|---|---|
| none (two tables in a row) | 2.081 |
| tanh | 1.997 |
| sigmoid | 1.927 |
| ReLU | 1.940 |
| GELU | **1.924** |

Without a switch it's clearly worse: barely better than no thinking layer at all (4 heads alone: 2.06). With any switch it's better; the differences between ReLU, GELU and sigmoid are small here and could swap on another run. On bigger models, GELU and SiLU win more clearly.

#### What "feed-forward network" means

The technical name for the thinking layer.

- **Feed-forward:** information flows **one way**, forwards (vector → 128 detectors → 32), never looping back. And unlike attention, each seat works **on its own**, without looking at the other seats.
- **Network:** layers of small connected units (our detectors). From "neural network": the detectors are loosely inspired by brain cells that fire or stay quiet.

Also called **MLP** (multi-layer perceptron) or **FFN**. One GPT block = attention (talk to the other seats) + feed-forward (each seat thinks alone).

#### All the tables in the model so far (4 heads + thinking layer)

Two kinds of tables are involved:

- **Learned tables:** the numbers the model *keeps*. They start random and are nudged by training. Their numbers are the model's **parameters**.
- **In-between results:** numbers worked out fresh for every chunk while the model reads it, then thrown away (like the probabilities in the bigram).

**Learned tables**, in the order the vector flows through them:

| # | Table | Shape | Numbers | What it does |
|---|---|---|---|---|
| 1 | token embeddings | 75 × 32 | 2,400 | one 32-number vector per character |
| 2 | Position embeddings | 8 × 32 | 256 | one 32-number stamp per seat |
| 3 | Question tables (one per head) | 4 × (32 × 8) | 1,024 | vector → 8-number query, per head |
| 4 | Label tables (one per head) | 4 × (32 × 8) | 1,024 | vector → 8-number key, per head |
| 5 | Message tables (one per head) | 4 × (32 × 8) | 1,024 | vector → 8-number value, per head |
| 6 | Projection | 32 × 32 + 32 bonus | 1,056 | blends the 4 head reports into one 32-number result |
| 7 | Thinking: spread out | 32 × 128 + 128 bonus | 4,224 | vector → 128 detectors |
| 8 | Thinking: squeeze back | 128 × 32 + 32 bonus | 4,128 | 128 detectors → 32 numbers |
| 9 | Output layer | 32 × 75 + 75 bonus | 2,475 | vector → 75 logits (one row per character) |
| | **Total** | | **17,611** | |

The thinking layer (tables 7 and 8) is almost half the model.

**In-between results**, for one chunk of 8 characters (a batch of 32 chunks has 32 of each):

| Step | Result | Shape | Made by |
|---|---|---|---|
| Look up vectors | token embeddings of the 8 characters | 8 × 32 | table 1 |
| + seat stamps | vectors that know their seat | 8 × 32 | + table 2 |
| Per head: questions, labels, messages | three results per head | 8 × 8 each | tables 3, 4, 5 |
| Per head: matches | every seat's question vs. every seat's label | 8 × 8 | question @ label |
| Per head: mask + softmax | points (each row adds up to 100%, future = 0%) | 8 × 8 | mask, softmax |
| Per head: borrowed report | messages mixed by the points | 8 × 8 | points @ message |
| Side by side | 4 reports of 8 | 8 × 32 | `torch.cat` |
| Blend + add to vector | updated vectors | 8 × 32 | table 6, then + vector |
| Spread out | 128 detector readings per seat | 8 × 128 | table 7 |
| ReLU | negatives switched off | 8 × 128 | ReLU |
| Squeeze back + add to vector | updated vectors | 8 × 32 | table 8, then + vector |
| Output layer | 75 logits per seat | 8 × 75 | table 9 |
| Softmax | 75 probabilities per seat | 8 × 75 | softmax |

The vector stays **32 numbers wide** the whole way (8 × 32), except inside a head (8 numbers) and inside the thinking layer (128). It only becomes 75 at the very end, for the output layer.

#### 4.7c Stacking several blocks

**A block** is the pair we've built so far: **heads (look back and borrow) + thinking layer (think about it)**, each one adding its result onto the vector. A block takes in 8 × 32 vectors and gives back 8 × 32 vectors, the same shape. So you can feed the output of one block into another, like rooms in a row: the vectors walk through room 1, then room 2, then room 3, and are a bit richer after each one. Only after the last room does the output layer turn them into logits.

```
token embedding + position embedding
   → block 1 (heads + thinking)
   → block 2 (heads + thinking)      ← new
   → block 3 (heads + thinking)      ← new
   → output layer → softmax
```

**Why it could help:** in block 1, each seat can only borrow from the *plain* vectors ("I'm a `w`"). In block 2, it borrows from vectors that have *already* borrowed ("I'm a `w` and I'm after `Alice `, so I'm likely the start of *was*"). Deeper rooms can build bigger ideas out of smaller ones. That's how real GPTs work: GPT-2 small has 12 blocks, and big models have around 100.

Each new block brings its **own** tables: its own question (query), label (key) and message (value) tables, projection and thinking tables. That's 12,480 more learned numbers per block. Nothing is shared between blocks.

**The real run** (same settings: 10,000 rounds, batch 32, learning rate 0.01, ReLU, context 8):

| Blocks | Learned numbers | Val loss | Time | `Alice wa` → `s` | `the Hatt` → `e` |
|---|---|---|---|---|---|
| 1 (4.7b) | 17,611 | 1.940 | 41 s | 90% | 83% |
| 2 | 30,091 | 1.939 | 65 s | 43% (`y` 54%) | 83% |
| 3 | 42,571 | **1.938** | 88 s | 89% | 98% |
| 4 | 55,051 | **11.985** 💥 | 107 s | – (`w` 79%) | – (space 25%) |

The loss during training, every 2,000 rounds:

| Round | 1 block | 2 blocks | 3 blocks | 4 blocks |
|---|---|---|---|---|
| 0 | 4.678 | 4.771 | 4.732 | 4.740 |
| 2,000 | 2.004 | 2.029 | 2.082 | 2.070 |
| 4,000 | 1.959 | 1.980 | 2.006 | **1,306** |
| 6,000 | 1.973 | 1.950 | 1.965 | 967 |
| 8,000 | 1.944 | 1.943 | 1.951 | 87 |
| 10,000 | 1.940 | 1.939 | 1.938 | 12.0 |

Text, starting from `Alice wa` (seed 7):

- **3 blocks:** `Alice was have for Queen dinyak. “It herd quieesstop she leplay facl.” The ees so-feettle Dormaking a, with “You goese to out its head dowing told in of on theire…`
- **4 blocks:** `Alice wawohure gh   ao “hTra- Tee”  Txru GW eK uroE” x … ` (garbage)

**Two surprises, and what they teach**

1. **More blocks barely helped: 1.940 → 1.939 → 1.938.** We added 25,000 learned numbers to gain 0.002. The 3-block model is a bit more *confident* about easy cases (`the Hatt` → `e` 98% vs. 83%), but on average it's no better. Why: **the model can only ever see 8 characters back.** Extra rooms give it more thinking, but there's nothing more to think *about*: 8 characters is less than two words. It's like hiring more detectives to study the same tiny photo. The bottleneck is the **context**, not the thinking. That's the next upgrade: a longer context.

2. **4 blocks blew up.** At round 2,000 it was fine (2.070), then by round 4,000 the loss shot to **1,306**. A loss of 1,306 means that, on average, it gave the right answer a probability of about e^−1306: it was extremely sure of wrong answers. Training then crawled back to 12, which is still far worse than the random start (4.74). Why: every block **adds** its result onto the vector. With 4 blocks adding, the numbers on the vector can grow very large. Large numbers make the nudges huge, a huge nudge throws the weights far off, and the model wrecks itself. This is called **training instability** ("exploding"). Real GPTs prevent it with **layer norm**: before each room, the vector is rescaled back to a normal size. That's the upgrade after longer context. Once it's in, we'll re-run 4 blocks to see if it really fixes this.

**In one line:** stacking blocks is how real models get deep, but with an 8-character view it barely helps, and without a "rescale the vector" step, too many blocks can blow up.


#### 4.7d A longer context (look further back)

**The change:** `CONTEXT_LENGTH` (how many characters the model can see) goes from **8** to 16, 32 and 64. 4.7c showed this was the bottleneck: extra thinking didn't help because 8 characters is less than two words.

**Context length is not a block, and not a batch.** Three words that are easy to mix up:

| Word | What it is | Our setting |
|---|---|---|
| **Block** (4.7c) | A room in the model: heads + thinking layer | 1 or 3 rooms |
| **Context length** (`CONTEXT_LENGTH`) | Characters in one chunk; also the most any question can see | 8 → 64 |
| **Batch** (`BATCH_SIZE`) | How many chunks in one training round | 32 |

**How the context length decides the training questions and answers.** One chunk gives one question per character, and each question sees a different amount. A chunk of 8 from the real text `This time Alice wa`:

```
chunk:  T h i s ␣ t i m        (the character after it, "e", is the last answer)

question 1:  sees "T"          → answer h
question 2:  sees "Th"         → answer i
question 3:  sees "Thi"        → answer s
...
question 8:  sees "This tim"   → answer e
```

- Context length 8 → **8 questions per chunk**, and only the last one sees all 8 characters.
- Questions per round = chunks × context length: 32 × 8 = **256**, and with context 64: 32 × 64 = **2,048**.
- The validation loss averages over **all** seats, including early ones that see only a few characters. So even the context-64 model's loss includes plenty of guesses made with little context.

**What has to change in the model: only the position embeddings.** The position table needs one position embedding per seat, so it grows from 8 × 32 to 64 × 32. Everything else stays the same size: heads, thinking layer, output layer. That's why the learned numbers barely move (17,611 → 19,403). Attention doesn't care how many seats there are: each seat just looks back at more of them.

| Context | Seat-vector table | Learned numbers |
|---|---|---|
| 8 | 8 × 32 = 256 | 17,611 |
| 16 | 16 × 32 = 512 | 17,867 |
| 32 | 32 × 32 = 1,024 | 18,379 |
| 64 | 64 × 32 = 2,048 | 19,403 |

**What the model can now see**: a real spot in the book, the last characters before the guess (`\n` = new line):

```
context  8:  "Alice wa"
context 32:  "oking again.\n\nThis time Alice wa"
context 64:  "okah into its mouth and began smoking again.\n\nThis time Alice wa"
```

With 8 it sees two half-words. With 64 it sees the previous sentence too (the Caterpillar smoking its hookah).

**The real run** (1 block, same settings otherwise: 10,000 rounds, 32 chunks, learning rate 0.01, ReLU):

| Context | Val loss | Change | Train loss | Train–val gap | Time |
|---|---|---|---|---|---|
| 8 (4.7b) | 1.940 | – | 1.888 | 0.05 | 49 s |
| 16 | 1.819 | −0.12 | 1.729 | 0.09 | 59 s |
| 32 | 1.706 | −0.11 | 1.593 | 0.11 | 68 s |
| 64 | **1.675** | −0.03 | 1.528 | **0.15** | 100 s |
| 3 blocks, context 32 | 1.667 | | 1.542 | 0.13 | 130 s |

Compare with 4.7c: adding 25,000 learned numbers (3 blocks) gained **0.002**. Letting the model see further back, for under 2,000 extra numbers, gained **0.27**. **The right upgrade matters more than the size of the model.**

Text from `Alice wa` (seed 7):

- **Context 8:** `Alice was hear for Queen dery, she it her. Queend; she Mous any feas.” The me they she low. Therself it it remon gook thout a becphon…`
- **Context 64:** `Alice was his if the Dave why, she it herself seon.” “I do plaim a lated same tloves.” “How, and their it yound glad thought bech then foing told with donle_ in_ siking cansap: “but I may no the poor with you more words them, pan!” said befor the trie…`
- **3 blocks, context 32:** `Alice was his half Queen danyad. “Rea has and see,” she Mock Turtle Rabbit any tho-mone long day?” … said the Knoe of more wo. “Come, pace! … the Gryphon: doesn’t…`

There are more real words (*thought, herself, glad, words, Mock Turtle, Rabbit, Gryphon*), and quotes are more often opened and closed with `“ … ”` as dialogue. To close a quote, the model has to remember that one was opened many characters ago, which context 8 often couldn't.

**Three honest notes**

1. **Each step helps less: −0.12, −0.11, then −0.03.** Most of what helps guess the next *character* is in the last sentence or so. Going from 32 to 64 adds information that's less useful for spelling the next letter.

2. **The train–val gap is growing: 0.05 → 0.15.** With 64 characters to look at, the model starts to **memorise** bits of the training text (the Raj-story effect from Step 3, but milder). The validation loss still went down, so it's not overfitting yet, but it's the warning sign. The usual fix is **dropout** (a later upgrade).

3. **It's not a perfectly fair race.** Each round takes 32 chunks, so with context 64 one round is 32 × 64 = 2,048 questions vs. 256 with context 8. The longer-context models also saw more examples. Part of the gain comes from that, not only from looking further back.

A single example can also go against the average: with context 32, `Alice wa` → `s` was only 54%. The loss is an average over thousands of guesses, so trust the loss over any one example.

**3 blocks start to pay off now (1.706 → 1.667)** at context 32, unlike in 4.7c. With more to look at, the extra rooms finally have something to think about. Its loss also wobbled *up* at the end (1.646 at round 8,000 → 1.667 at 10,000, with the training loss up too). That's a small version of 4.7c's blow-up, and a sign we need the **"rescale the vector" step (layer norm)** next.


#### 4.7e Layer norm: rescale the vector before each room

**The problem, from 4.7c:** with 4 blocks, the loss jumped from 2.07 to 1,306. This time we also measured **how big the vector's numbers were** at each point (the typical size of one vector number), and **how big the biggest nudge was**. Here's 4 blocks, context 8, *without* layer norm:

| Round | Val loss | Vector size: start → after block 1 → 2 → 3 → 4 | Biggest nudge so far |
|---|---|---|---|
| 0 | 4.74 | 1.4 → 1.5 → 1.6 → 1.6 → 1.8 | – |
| 1,000 | 2.13 | 0.9 → 1.1 → 1.2 → 1.4 → 1.8 | 4.3 |
| 2,000 | 2.07 | 0.7 → 0.8 → 1.0 → 1.1 → 1.5 | 4.3 |
| **3,000** | **1,708** | 0.8 → 55 → 1,512 → 4,509 → **7,296** | **193,315,440** |
| 10,000 | 11.99 | 0.5 → 14 → 181 → 637 → 100 | (same) |

Somewhere between round 2,000 and 3,000, one nudge was about **45 million times bigger** than any before it (193 million vs. 4.3). It threw the weights far off, and from then on the vector numbers grew room by room: each block **adds** its result onto the vector, so a big vector makes a bigger result, which makes an even bigger vector. By block 4 a vector number was around 7,000 instead of around 1. The model never fully recovered.

**The fix: layer norm.** Before each room reads the vector, rescale its 32 numbers to a normal size. It has two steps.

**Step 1: center and squash (fixed maths, nothing learned).**
- Take the vector's 32 numbers. Find their **average** and their **spread** (how far they typically are from the average).
- From each number, subtract the average and divide by the spread.
- Now the vector has an average of 0 and a spread of 1, *whatever* size it was before. A vector full of 7,000s and a vector full of 0.7s both come out the same normal size. Only the **pattern** is kept (which numbers are high and which are low), not the overall loudness.

**Step 2: a learned volume knob and a learned shift per number.**
- Each of the 32 positions has its own **gain** (multiply) and **shift** (add), learned by nudging like everything else. They start at gain 1, shift 0.
- This lets the model choose its own "normal size", instead of being forced to exactly 0 and 1.

**Real numbers** (the trained 4-block model, the vector for `a` at the end of `Alice wa`, just before block 1 reads it; first 6 of 32 shown, rounded):

| Vector position | Vector number | Step 1: (number − 0.10) ÷ 1.22 | × gain | + shift | = What the room reads |
|---|---|---|---|---|---|
| 1 | 2.89 | 2.29 | × 0.17 | −0.02 | 0.38 |
| 2 | 0.66 | 0.46 | × 0.26 | +0.15 | 0.27 |
| 3 | 2.68 | 2.11 | × 0.36 | −0.11 | 0.65 |
| 4 | 0.23 | 0.11 | × 0.15 | −0.03 | −0.01 |
| 5 | −0.97 | −0.88 | × 0.26 | −0.09 | −0.32 |
| 6 | −0.48 | −0.48 | × 0.35 | −0.01 | −0.17 |

All 32 numbers of this vector: average 0.10, spread 1.22. (Small differences in the last column come from rounding.) Training chose gains of about 0.15–0.45, i.e. "a bit quieter than 1".

**Where it goes:** in front of the heads and in front of the thinking layer inside every block, and once more in front of the output layer:

```
vector → [rescale] → heads    → add to vector
     → [rescale] → thinking → add to vector      (× 4 blocks)
     → [rescale] → output layer → softmax
```

The vector itself still grows as rooms keep adding to it, but **every room always reads a normal-sized copy**. So no room is ever fed giant numbers, and the nudges stay small.

**Cost:** 64 learned numbers per rescale (32 gains + 32 shifts). With 4 blocks that's 9 rescales × 64 = **576**, so 55,051 → 55,627.

**The real run:**

| Model | Without layer norm | With layer norm | Biggest nudge (with) |
|---|---|---|---|
| 4 blocks, context 8 | **11.985** 💥 | **1.815** | 1.0 |
| 1 block, context 8 | 1.940 | 1.865 | 0.9 |
| 3 blocks, context 32 | 1.667 | 1.596 | 0.8 |
| 4 blocks, context 64 | (not run) | **1.564** | 1.0 |

The 4-block model with layer norm (round by round):

| Round | Val loss | Vector size: start → after block 1 → 2 → 3 → 4 |
|---|---|---|
| 1,000 | 2.005 | 1.4 → 8.9 → 11.4 → 13.5 → 14.2 |
| 3,000 | 1.913 | 1.3 → 12.4 → 17.4 → 22.6 → 24.6 |
| 10,000 | 1.815 | 1.3 → 14.5 → 18.7 → 25.3 → 29.0 |

It's smooth and never blows up. The vector does grow (up to about 29), but steadily, and the rooms only ever read the rescaled copy.

**What we learned**

1. **It fixed the blow-up:** 11.985 → 1.815. The biggest nudge stayed around 1 the whole time, instead of 193 million.
2. **Now extra blocks pay off, even at context 8:** 4 blocks with layer norm (1.815) beat 1 block (1.865 with layer norm, 1.940 without). In 4.7c, extra blocks seemed useless. Part of the reason was that, without rescaling, deep models are hard to train.
3. **It helps even a single block** (1.940 → 1.865), because the nudges are steadier.
4. **The best model so far: 4 blocks + context 64 + layer norm = 1.564.** Its text: `Alice was having she had day, and the herdly heads oper into a large at the must when that the Gryphon, with diffegulkly of the bring neathing told it, and replied simpaticers, “Lywho hardly she knew what ser arm round.`

**The warning sign got louder.** For that best model, train loss is 1.228 and val loss is 1.564, a **gap of 0.34** (it was 0.05 for the small model). The val loss reached 1.563 at round 4,000, and then stayed there or went up a little (1.578 at round 7,000) while the training loss kept falling. That's the start of **overfitting**: the model is now big enough to memorise the 130,000 training characters. That's the next upgrade: **dropout**.

**Scoreboard so far** (validation loss, lower is better):

| Model | Val loss |
|---|---|
| Bigram (Step 3) | 2.41 |
| 1 attention (Step 4) | 2.183 |
| + 4 heads (4.7a) | 2.055 |
| + thinking layer (4.7b) | 1.940 |
| 3 blocks (4.7c) | 1.938 |
| 1 block, context 64 (4.7d) | 1.675 |
| 3 blocks, context 32 (4.7d) | 1.667 |
| 4 blocks, context 64, layer norm (4.7e) | **1.564** |


#### 4.7f Dropout: randomly switch off some numbers while training

> **In plain words:** dropout zeroes **random single numbers**, not whole columns: each number gets its own 10% coin flip, so in one round "it" may lose its number 3 while "cat" keeps its number 3. We only choose the rate; PyTorch picks which ones, anew every round. It zeroes the **in-between numbers** flowing through (vectors, shares, results), never the learned weights, and only in training. Worked through on the cat example: [attention in words, Step 8](Attention-in-words.md#step-8-dropout-switching-off-random-numbers-in-training-only).

**The problem, from 4.7e:** the best model (4 blocks, context 64, layer norm) had train loss 1.228 but val loss 1.564, a **gap of 0.34**. Its val loss stopped improving after about round 4,000 while the train loss kept falling. The model was starting to **memorise** the training text instead of learning patterns that work on new text.

**The idea: in every training round, randomly switch off some numbers (set them to 0).** With dropout 0.1, each number has a 10% probability of being switched off. A *different* random 10% is switched off each round.

**Why that stops memorising.** Imagine a study group where, every day, a random tenth of the members stay home. Nobody can rely on one particular friend always being there to answer, so **everyone has to understand the material themselves**. In the model, no weight can depend on one exact detail on the vector (one specific number, which is how memorising works), because that number might be 0 this round. It has to learn patterns that are spread over many numbers, and those also work on new text.

**Real numbers** (dropout 0.1, the first 8 numbers of a vector, three different training rounds):

| | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Vector | 2.60 | −0.13 | 2.48 | −2.34 | −0.35 | −0.29 | 0.86 | 1.60 |
| Round 1 | 2.89 | −0.14 | 2.76 | −2.60 | −0.39 | −0.32 | 0.95 | 1.77 |
| Round 2 | 2.89 | −0.14 | 2.76 | −2.60 | −0.39 | −0.32 | **0** | 1.77 |
| Round 3 | 2.89 | −0.14 | **0** | −2.60 | −0.39 | −0.32 | 0.95 | 1.77 |

- In round 1, by chance, none of these 8 were switched off. In round 2, number 7 was. In round 3, number 3 was.
- **The survivors are scaled up**, by ÷ 0.9 (that's × 1.11): 2.60 → 2.89. Since about 10% of the numbers are missing, the rest are made a bit louder, so the total stays about the same as without dropout.

**Only during training.** When we measure the loss or write text, dropout is **turned off**: every number is used, nothing is scaled. In PyTorch: `model.train()` turns it on, `model.eval()` turns it off. If you forget `model.eval()`, the writing gets randomly damaged.

**Where it goes** (the usual places, as in GPT-2): on the starting vector (token embedding + position embedding), on the attention points, after the projection, and after the thinking layer. It adds **no learned numbers** (57,419 either way): it's a switch, not a table.

**The real run, 10,000 rounds** (4 blocks, context 64, layer norm):

| Dropout | Train loss | Val loss | Gap |
|---|---|---|---|
| 0 (4.7e) | 1.228 | **1.564** | 0.34 |
| 0.1 | 1.462 | 1.574 | 0.11 |
| 0.2 | 1.671 | 1.736 | 0.07 |

**Surprise: dropout made val loss *worse* after 10,000 rounds.** The gap shrank a lot (0.34 → 0.11 → 0.07), so the memorising stopped, but learning also got slower. With a tenth of the vector missing every round, the model learns each pattern more slowly. With 0.2 it's even slower.

The two runs were moving differently, though, so I trained both for **20,000 rounds**:

| Round | Val loss, no dropout | Val loss, dropout 0.1 |
|---|---|---|
| 4,000 | 1.563 | 1.632 |
| 8,000 | 1.569 | 1.583 |
| 12,000 | **1.552** (its best) | 1.558 |
| 16,000 | 1.563 | **1.541** (its best) |
| 20,000 | **1.591** (getting worse) | **1.546** |
| Train loss at 20,000 | 1.196 | 1.422 |
| Gap at 20,000 | **0.40** | **0.12** |
| Time | 592 s | 784 s |

- **No dropout:** stuck between 1.55 and 1.59 since round 4,000, wobbling, and worse at the end (1.591). The training loss kept falling (1.196), so it was memorising more and more.
- **Dropout 0.1:** kept improving slowly, overtook at round 16,000, and ended **1.546**, the best score so far. The gap stayed small (0.12).

Text after 20,000 rounds with dropout 0.1: `Alice was his if Cheshat did a side this down seemed to Mouse, it bea.” The Cat, “I shall wonder they’re mark intoge, and bout it; he neveried to her, of the _cime_ “No appearty: betwen?” said the Knave…`

**What we learned**

1. **Dropout trades speed for honesty.** It learns more slowly, but what it learns works on new text. It only pays off if you train long enough.
2. **It's only needed once the model can memorise.** The small models in 4.7a–4.7d had gaps of 0.05–0.15 and didn't need it. This one (57,000 numbers, context 64, 130,000 training characters) did.
3. **Small amounts are usually best.** 0.1 was better than 0.2 here. Real GPTs use 0–0.1. Very big models trained on huge datasets often use 0, because with so much text they can't memorise it anyway.
4. **Our data is the real limit now.** 130,000 characters is tiny: GPT-2 was trained on about 40 GB of text. More text is the biggest upgrade left, and that's the reason to try word / BPE tokens and bigger books later.

**Scoreboard so far** (validation loss):

| Model | Val loss |
|---|---|
| Bigram (Step 3) | 2.41 |
| 1 attention (Step 4) | 2.183 |
| + 4 heads (4.7a) | 2.055 |
| + thinking layer (4.7b) | 1.940 |
| 1 block, context 64 (4.7d) | 1.675 |
| 4 blocks, context 64, layer norm (4.7e) | 1.564 |
| + dropout 0.1, 20,000 rounds (4.7f) | **1.546** |


---

#### 4.7g The whole model in one picture: blocks, layer norm, and where the weights come from

**The whole path of one vector:**

```
token embedding + position embedding                  (once, at the start)
        │
        ▼
┌─────────────── block (×4) ────────────────┐
│ 1. layer norm      rescale the vector     │
│ 2. attention       4 heads + projection   │  look back and borrow
│    → add the result to the vector         │
│ 3. layer norm      rescale again          │
│ 4. thinking layer  work on it, alone      │
│    → add the result to the vector         │
└───────────────────────────────────────────┘
        │   (4 blocks, one after another)
        ▼
final layer norm  →  output layer  →  logits  →  softmax  →  probabilities
```

| Part | Job | Looks at other characters (seats)? |
|---|---|---|
| **Layer norm** | keeps the vector's numbers at a normal size | no |
| **Attention** | borrows from earlier characters | **Yes. The only part that does.** |
| **Thinking layer** | each seat works on what it just borrowed | no |
| **Add** | puts the result on top of the old vector, instead of replacing it | no |

Attention **collects** the clues; the thinking layer **works out** what they mean together.

**What is a block?** One round of "look back, then think": layer norm → attention → add, then layer norm → thinking layer → add. TinyGPT stacks **4**. All 4 have the same parts in the same order, but **each has its own weights** (12,608 each), nudged separately. Each block starts from the vectors the previous one made, which already carry borrowed clues, so each round builds on the last, like reading a sentence several times and understanding a bit more each time. Nobody decides what each block does; training finds it. Real runs (context 8, with layer norm): 1 block 1.865, 4 blocks **1.815**. GPT-2 small has 12 blocks.

**What layer norm does, with small numbers.** Every block *adds* onto the vector, so block after block the numbers can grow (without layer norm, 4 blocks blew up: the validation loss spiked to 1,708 during training and ended at 11.985, against 1.815 with it). Layer norm makes two moves. On the 4-number vector [2.834, 1.017, 1.773, 0] (made up, from [attention in words, Step 6](Attention-in-words.md#step-6-several-heads-purred-purrs-ripped-or-rips)):

```
1. center:   average = (2.834 + 1.017 + 1.773 + 0) ÷ 4 = 1.406
             1.428, −0.389, 0.367, −1.406            (each number − 1.406)
2. squash:   average of squares = (2.039 + 0.151 + 0.135 + 1.977) ÷ 4 = 1.0755
             spread = √1.0755 = 1.037
             1.377, −0.375, 0.354, −1.356            (each ÷ 1.037)
```

Now the average is 0 and the spread 1, and the pattern is kept (the biggest is still the biggest). Ten times bigger in, [28.34, 10.17, 17.73, 0], gives exactly the same out (checked with PyTorch's `layer_norm`). Then each of the 32 positions has a learned **knob** (starts at 1) and **shift** (starts at 0): final = squashed × knob + shift. That is 32 + 32 = **64 weights** per layer norm. It rescales each character's vector on its own.

**Where the weights come from, one table at a time.** A table's size is always *rows × numbers going in*: each row makes one number coming out, with one weight per number going in (in the cat example, 2 rows × 2 = 4 weights).

| Part | Calculation | Alice (75 characters) | Alice + Luna (86) |
|---|---|---:|---:|
| Token embedding | characters × 32 | 75 × 32 = 2,400 | 86 × 32 = 2,752 |
| Position embedding | 64 seats × 32 | 2,048 | 2,048 |
| One head: question, label, message | 3 × (8 rows × 32), no bonus (`bias=False`) | 3 × 256 = 768 | 768 |
| 4 heads | 4 × 768 | 3,072 | 3,072 |
| Projection | 32 × 32 + 32 bonus | 1,056 | 1,056 |
| *Attention, one block* | 3,072 + 1,056 | *4,128* | *4,128* |
| Thinking layer | (32 × 128 + 128) + (128 × 32 + 32) | 4,224 + 4,128 = 8,352 | 8,352 |
| 2 layer norms | 2 × (32 + 32) | 128 | 128 |
| **One block** | 4,128 + 8,352 + 128 | **12,608** | **12,608** |
| 4 blocks | 4 × 12,608 | 50,432 | 50,432 |
| Final layer norm | 32 + 32 | 64 | 64 |
| Output layer | characters × 32 + bonus each | 75 × 32 + 75 = 2,475 | 86 × 32 + 86 = 2,838 |
| **Total** | | **57,419** | **58,134** |

The match, the softmax, the mix and the adds have no weights: they are plain arithmetic.

> **How do the question, label and message tables learn?** The same loop as the bigram: guess, loss, nudge. The answer ("purred" after "the cat sat on the mat and it") is passed **backwards**, link by link: output layer → the mixed vector ("more animal") → the shares ("cat's message helps, raise cat") → the matches → the question ("look more for cat's label") → the question table. In a made-up example, one such nudge on an untrained question table took cat's share from 12.5% to 44.75%, and *purred* from 73.1% to 97.9%. Nobody told it to look at cat. Every number: [attention in words, Step 9](Attention-in-words.md#step-9-how-training-nudges-the-attention-tables-one-nudge-by-hand). This backwards pass is **backpropagation** (`loss.backward()`).

## Step 5: The tiny GPT (every upgrade in one script)

### Algorithm

[`step5_tiny_gpt.py`](step5_tiny_gpt.py) puts all of 4.7 together. It is the same idea as Step 4 (vectors, look back, output layer), with every upgrade switched on:

```
"…This time Alice wa"  (the last 64 characters)
  → token embedding + position embedding (64 seats)                        4.2, 4.3, 4.7d
  → dropout                                               4.7f
  → block 1:  rescale → 4 heads look back → blend → add   4.7a, 4.7e
              rescale → thinking layer          → add     4.7b
  → block 2, block 3, block 4 (the same, own tables)      4.7c
  → rescale → output layer → softmax → probabilities               4.5
```

The code has three small classes, each one a box inside the next:

| Class | What it is | Inside it |
|---|---|---|
| `Head` | one attention (4.4) | question (query), label (key), message (value) tables (32 → 8 each) |
| `Block` | one room (4.7c) | 2 rescales, 4 `Head`s, projection, thinking layer |
| `TinyGPT` | the whole model | token embeddings, position embeddings, 4 `Block`s, final rescale, output layer |

Settings: context 64, D = 32, 4 heads, 4 blocks, dropout 0.1, batch 32, learning rate 0.01, 20,000 rounds.

1. Build the model and count its learned numbers.
2. Train for 20,000 rounds (each round 32 chunks × 64 = 2,048 questions), printing the loss every 2,000.
3. Show its guesses after a few phrases.
4. Let it write 300 characters after `Alice wa`.
5. Save the trained model to `checkpoints/<run>/pretrained.pt` (here `checkpoints/alice/pretrained.pt`).

### Output

```
1. The model: its parts
  token embeddings                      2,400 numbers
  position embeddings                    2,048 numbers
  per block: heads (q, k, v)    3,072 numbers   × 4 blocks = 12,288
  per block: projection         1,056 numbers   × 4 blocks = 4,224
  per block: thinking layer     8,352 numbers   × 4 blocks = 33,408
  per block: 2 rescales           128 numbers   × 4 blocks = 512
  final rescale                    64 numbers
  output layer                  2,475 numbers
  Total                        57,419 numbers

2. Training: 20,000 rounds × 2,048 questions
  round  train loss   val loss    gap  minutes
      0       4.492      4.485  -0.01      0.1
  2,000       1.647      1.718   0.07      1.2
  4,000       1.541      1.632   0.09      2.3
  8,000       1.474      1.583   0.11      4.5
 12,000       1.447      1.558   0.11      6.7
 16,000       1.430      1.541   0.11      8.9
 20,000       1.422      1.546   0.12     11.2

3. Guesses: what comes next?
  'Alice wa'         → s 77%, y 8%, l 4%
  ' said th'         → e 86%, a 6%, i 5%
  'the Hatt'         → e 98%, i 1%, h 0%
  'the Quee'         → n 94%, o 2%, d 1%
  'said the Mock '   → T 97%, H 2%, S 0%

4. The model writes 300 characters after 'Alice wa'
Alice was his
if Cheshat did a side this down seemed to Mouse, it bea.” The Cat, “I shall wonder
they’re mark intoge, and bout it; he neveried to her, of the _cime_

“No appearty: betwen?” said the Knave are ret of sayittaing eat of about peant cometsen to be
riguly: them—is againinutaged: the day afte

5. Saved the trained model to checkpoints/alice/pretrained.pt
```

(Some rows of the training table are left out here. The run takes about 11 minutes on a laptop.)

**Where the 57,419 numbers are:** most of them, 33,408, are in the 4 thinking layers. Next come the heads (12,288) and the projections (4,224). The rescales are tiny (576 in total).

**The same question, every model** (validation loss, and the guess after `Alice wa`):

| Model | Learned numbers | Val loss | `Alice wa` → `s` |
|---|---|---|---|
| Bigram (Step 3) | 5,625 | 2.41 | 13% |
| 1 attention, context 8 (Step 4) | 8,203 | 2.183 | 67% |
| Tiny GPT (Step 5) | 57,419 | **1.546** | 77% |

`said the Mock ` → `T` 97%: the model knows *Mock Turtle*. To guess that, it needs the word *Mock* from 5 characters back. The bigram could only see the space.

### Why

**What a loss of 1.546 means.** e^1.546 ≈ 4.7, so on average the model is about as unsure as picking between **4.7 equally likely characters**. The random start (4.49) was like picking between e^4.49 ≈ 89, and the bigram (2.41) between about 11. It started at "any of 75", and now it's "one of about 5".

**What it still can't do.** It writes Alice-like *shapes*: real words (*seemed, Mouse, Cat, shall, wonder, Knave, the day*), dialogue with `“ … ”` and `said the …`, names. But it also makes up words (*intoge, riguly*), and the sentences don't mean anything. That's what you'd expect from 57,000 numbers trained on 130,000 characters. GPT-2 small has 124 million numbers, and was trained on about 40 GB of text.

**And it can't answer questions.** It only continues text. Ask it "Who is Alice?" and it carries on writing whatever looks like Alice in Wonderland. Answering is a separate skill, taught later by **fine-tuning** on question/answer examples (your end goal).

**Why save it (the checkpoint).** Training took 11 minutes. `torch.save` writes every learned number (`model.state_dict()`, i.e. all 57,419 numbers by name) and the vocabulary (`char_to_id`) to `checkpoints/alice/pretrained.pt` (265 KB). Later steps, like fine-tuning and chat, can load it and start from the trained model instead of from random numbers. Loading it back:

```python
from common.model import load_checkpoint      # does the 4 lines below for you

checkpoint = torch.load("checkpoints/alice/pretrained.pt")
model = TinyGPT(len(checkpoint["char_to_id"]), checkpoint["context"])
model.load_state_dict(checkpoint["model"])
model.eval()
```

`checkpoints/` is in `.gitignore`: it's an output of the script, which anyone can recreate by running it, so it doesn't go into git.

**Next:** [Post-training](#post-training-teaching-the-trained-model-to-answer): fine-tuning it to answer questions. (The word / BPE comparison, Option 2 from 4.7, comes later.)

---

### Step 5 again: Alice + Luna

For post-training, we switched from Alice to the story **Luna and the Magic Garden** ([`data/luna.txt`](../data/luna.txt)). It is 25,645 characters, about 5.6 times smaller than Alice. It also has 11 characters Alice doesn't: straight `"` and `'`, the dash `–`, and the digits `1`, `2`, `4`–`9`. A model can't read characters it has no token embedding for, so the Alice model couldn't read Luna. We re-ran Step 5 on **both books**:

- **The vocabulary** is built from both books: 75 → **86** characters. Only the ID-vector table and the output layer grow: 58,134 learned numbers instead of 57,419.
- **Validation** = the last 10% of Alice, as before. **All of Luna goes into training**, because in Step 6 we ask questions about all of it, including the ending.
- When copying the story, we removed two invisible things that would have become stray characters: a byte-order mark at the start, and Windows line endings.

```
0. The text
  alice.txt     144,599 characters
  luna.txt       25,645 characters
  vocabulary         86 different characters
  training      155,786   (90% of alice.txt + all of the rest)
  validation     14,460   (the last 10% of alice.txt)

  round  train loss   val loss    gap  minutes
      0       4.623      4.620  -0.00      0.1
 10,000       1.513      1.601   0.09      5.6
 20,000       1.477      1.579   0.10     11.1

  'Nana Bunn'        → y 99%, e 0%, i 0%
  'said Celes'       → t 72%, s 9%, ␣ 6%

Luna hoppes,’s no—and which Alice, and lugh two sother! But I pleatly I, wish of her till the Kindnes here seem reack out the talk aars…
```

- **Alice's val loss is a little worse: 1.546 → 1.579.** The same 58,000 numbers now have to cover two books.
- **It mixes the books:** *Alice … the Kindnes(s)*, and *Luna … which Alice*. It has one "memory" for both.
- **A curiosity:** the two texts (starting from `Alice wa` and from `Luna hop`) end up identical after a while. Both use the same marble seed, so once the two contexts give similar probabilities, the same random pulls pick the same characters, and the texts lock together.

The Alice-only model is kept as `checkpoints/alice/pretrained.pt` (and its fine-tuned version as `checkpoints/alice/finetuned.pt`). Every run is described by a small file in `configs/`: `alice.toml` (Alice only), `luna.toml` (Alice + Luna, the default) and `luna-ctx128.toml` (the same with 128 characters of context, for vLLM). Pick one with `--config`.

# Post-training: teaching the trained model to answer

Everything up to Step 5 is **pretraining**: the model reads lots of text and learns to continue it. Everything after that is **post-training**, which turns a "text continuer" into something that answers. Real chat models work the same way:

| Stage | What the model learns | In real models | Here |
|---|---|---|---|
| **Pretraining** | spelling, words, grammar, facts, style: "continue the text" | trillions of words from the web and books | Steps 1–5: *Alice*, 130,000 characters |
| **Post-training: fine-tuning** | the question → answer format, and when to stop | many thousands of example conversations written by people | Step 6: a small file of Alice questions and answers |
| **Post-training: RL** | write answers, get a score (reward), do more of what scored well | RLHF, RL with checkable answers, DPO | Step 7: RL with checkable answers on the Luna questions |
| **The chat wrapper** | nothing: it isn't training, it's the program around the model | the chat app | Step 6.4: `chat()` |

Without post-training, the pretrained model just continues whatever you type. Real Step 5 model, seed 7:

```
you type:  Who is Alice?
it writes: Who is Alice?” heard over, an did a sided just aft seed on she leply must at the must of she low…
```

It treats the question as a line of dialogue from the book (hence the `”`) and carries on with the story.

### What is RL (reinforcement learning)?

**RL means learning by trying and getting a score, instead of copying the right answer.**

Think of teaching a dog. You can't show the dog the "right answer" character by character. It tries something, you give it a treat (good) or nothing (bad), and over time it does more of what earned treats. The treat is called the **reward**.

**Fine-tuning vs. RL, side by side:**

| | Fine-tuning (Step 6) | RL |
|---|---|---|
| What the model gets | the **right answer**, written out | **no answer**, just a score for what it wrote |
| How it learns | copy it, character by character: a loss at **every character** | write a whole answer, get **one score** for all of it |
| The nudge | "make the right next character more likely" | "make answers that scored high more likely, and low ones less likely" |
| Like | a student copying worked examples | a student doing a test and only being told the mark |

**An imaginary example** (not a real run): ask the model "Who is always late?" and let it write 4 answers:

```
answer 1: "The White Rabbit."     → score 1   (right)
answer 2: "The Rabbit."           → score 1   (also right)
answer 3: "The Dormouse."         → score 0   (wrong)
answer 4: "Alice was beginning…"  → score 0   (didn't answer)
```

Nudge: make answers 1 and 2 more likely, 3 and 4 less likely. Repeat with many questions.

**Why do RL at all, if fine-tuning works?**

1. **There may be many good answers.** Fine-tuning says "this exact answer". RL only says "this was good", so the model can find its own good answers (answer 2 above).
2. **Some things are easy to judge but hard to write out.** It's hard to write the perfect answer to every question, but easy for a person to say "A is better than B", or for a program to check "is this maths answer correct?" or "does this code run?".
3. **It learns from its own mistakes.** In fine-tuning the model only sees perfect examples. In RL it sees what *it actually* writes, including the bad habits, and is pushed away from them.

**Who gives the score?** That's the main difference between the kinds of RL in real chat models:

| Kind | Who scores | Used for |
|---|---|---|
| **RLHF** (RL from human feedback) | people compare answers ("A is better than B"). A second model, the **reward model**, learns to predict their choices, and then scores millions of answers | helpful, polite, safe answers |
| **RL with checkable answers** | a program checks the result (is the maths right, do the tests pass) | maths and coding; the "thinking" models |
| **DPO** | not really RL: learns straight from "A is better than B" pairs, with no reward model and no scoring loop | a simpler, cheaper way to do the same as RLHF |

**The usual order** in real models: pretraining → fine-tuning (learn the format) → RL (get better at it). RL starts from a model that already answers in the right format. A pretrained model that only continues text would almost never write an answer worth a treat.

**In this project:** fine-tuning first (Step 6), then a tiny RL step (Step 7): let the model answer Luna questions, score 1 if the answer is right and 0 if not, and nudge. That's RL with a checkable answer.

## Step 6: Fine-tuning

### 6.1 The plan: what changes, what stays the same

**Fine-tuning means taking the already trained model and training it a bit more on a different kind of text.** We don't start from random numbers.

| | Pretraining (Step 5, done) | Fine-tuning (Step 6) |
|---|---|---|
| Starts from | random numbers | **the trained model** (`checkpoints/luna/pretrained.pt`) |
| Reads | the whole book (130,000 characters) | a small file of question/answer examples |
| Learns | spelling, words, dialogue, the style | the format: "after `Answer:` comes a short reply, then stop" |
| Training loop | guess the next character → loss → nudge | **exactly the same** |
| Learning rate | 0.01 | smaller, so the nudges don't wipe out what it already knows |
| Rounds | 20,000 | far fewer |

The model itself doesn't change: same tables, same 57,419 numbers, same loop. Only the text it practises on changes. That's the main point of fine-tuning.

**The data format.** Each example is one question and one answer, followed by a blank line:

```
Question: Who is always late?
Answer: The White Rabbit.

Question: What does Alice drink?
Answer: A bottle that says DRINK ME.
```

The blank line means "the answer is over". The model learns to write the blank line itself, and `chat()` stops there.

**The chat wrapper** (6.4):

```
you type:        Who is late?
model is given:  "Question: Who is late?\nAnswer:"
model continues: " The White Rabbit.\n\n"      (one character at a time, as always)
you see:         The White Rabbit.
```

Underneath, it's still next-character prediction. The wrapper only hides it.

**Limits we already know about** (checked against the real vocabulary):

- **Only the book's 75 characters.** There are no digits except `0` and `3`, no straight `'` (the book only uses `’`) and no straight `"`. Example text must use only those 75 characters, and `chat()` must refuse any other character politely instead of crashing with a `KeyError`.
- **The book contains the words `Question` and `Answer` zero times**, so the format is completely new to the model.
- **It only knows Alice.** "What is an atom?" can never be answered, because there are no atoms in the book.

**The honest test.** We hold back some questions it never trains on, phrased differently (train on "Who is always late?", test with "Which animal is late?"). A tiny model will probably memorise the training examples and struggle with new phrasings. We'll measure that instead of guessing.

**The plan:**

| Sub-step | What |
|---|---|
| 6.2 | Build the question/answer file (`data/alice_qa.txt`): about 200 examples from the book's facts, plus a held-back test set |
| 6.3 | `step6_finetune.py`: load the checkpoint, train on the examples, compare losses before and after |
| 6.4 | `chat()`: type a question, get an answer |
| 6.5 | Results: trained questions vs. new phrasings, with real numbers |

### 6.2 The question/answer examples

Two files, both written from facts in the book. I checked each fact against `alice.txt` first (for example "pink eyes", "DRINK ME", "Elsie, Lacie, and Tillie", "painting them red"):

| File | What | Examples | Characters |
|---|---|---|---|
| [`data/alice_qa.txt`](../data/alice_qa.txt) | for training | **208** | 14,566 |
| [`data/alice_qa_test.txt`](../data/alice_qa_test.txt) | **held back**: never trained on | **52** | 3,681 |

**How they're built:** 48 facts from the book. Each fact has **one fixed answer** and is asked **4 different ways** in training, plus **1 new way** that only the test file has:

```
Training:                                       Test (held back):
Question: Who is always late?                   Question: Which animal is late?
Answer: The White Rabbit.                       Answer: The White Rabbit.

Question: Who says I shall be late?
Answer: The White Rabbit.

Question: Who has pink eyes?
Answer: The White Rabbit.

Question: Who has a watch in his waistcoat-pocket?
Answer: The White Rabbit.
```

Asking the same fact several ways is how the model can learn that *different questions can mean the same thing*. With only one phrasing it would just memorise that exact string.

**Questions that aren't about Alice** get one fixed answer: `I only know about Alice in Wonderland.` There are 16 of them in training ("What is an atom?", "Where is London?"…) and 4 new ones in the test ("What is a planet?"…). This teaches the model to say it doesn't know, instead of making up an Alice-style answer to everything.

| | Training | Test |
|---|---|---|
| Alice facts | 48 × 4 = 192 | 48 × 1 = 48 |
| Not about Alice | 16 | 4 |
| **Total** | **208** | **52** |

**Checks the script does** (it refuses to write the files if one fails):
- **Every character is one of the model's 75.** So there's no straight `'` (always `’`, as in `Alice’s`), no digits (*six o’clock*, not *6*), no `é`.
- **No test question also appears in training.** Otherwise the test would measure memory, not understanding.

**Sizes to keep in mind:**
- An example is 47–132 characters (70 on average). The context is 64, so in longer examples the model can no longer see the start of the question by the time it reaches the end of the answer. Short answers help.
- 14,566 characters is about **one-ninth of the book**. Small, so fine-tuning will be quick, but it's also easy to memorise. That's why we need the held-back test.

**Two meanings of "question".** Like "block" in 4.7d, the word is used for two different things:

| | What it means | Size |
|---|---|---|
| **Training question** (from Step 2 on) | "Given the characters so far, what is the **next character**?" | the answer is always **1 character** |
| **`Question:` in the Q&A file** | just text in the file, like any sentence in the book | a whole line |

The model never sees a "Question → Answer" pair as one unit. To the model, `alice_qa.txt` is just more text, and training is exactly the same as in pretraining: one character in, the next character out. Seat by seat, through one real example:

```
text:  ...Who has pink eyes?\nAnswer: The White Rabbit.\n\n

training question                              → answer (1 character)
"...pink eyes?"                                → \n
"...pink eyes?\n"                              → A
"...pink eyes?\nA"                             → n
...
"...pink eyes?\nAnswer: "                      → T
"...pink eyes?\nAnswer: T"                     → h
...
"...pink eyes?\nAnswer: The White Rabbit."     → \n
"...pink eyes?\nAnswer: The White Rabbit.\n"   → \n
```

So one Q&A example of about 70 characters gives about 70 one-character training questions.

**What fine-tuning changes is which next characters the model practises.** In the book, after `eyes?` the next character is usually `”` (end of dialogue). In the Q&A file it's always `\n` and then `Answer: `. After `Answer: ` come the letters of the right name, then `\n\n`. After enough practice, `chat()` (6.4) gives the model `Question: <your text>\nAnswer:` and lets it guess one character at a time until it writes the blank line.

**A "meaningful answer" is just many next-character guesses, practised in this format.**

**Do the questions and answers need to be the same length? No.** Real lengths in `alice_qa.txt`:

| | Shortest | Longest |
|---|---|---|
| Question line | 20 characters | 64 |
| Answer | 6 (`The tarts.`) | 68 (`One side makes her grow taller and the other side makes her shorter.`) |
| Whole example | 47 | 132 |

Why any length works:

1. **Training doesn't read one example at a time.** All 208 examples are glued into one long text, like the book. `get_batch` then cuts random 64-character chunks from it, exactly as in pretraining. A real chunk:

   ```
   "The White Rabbit.\n\nQuestion: Who has pink eyes?\nAnswer: The Whit"
   ```

   It starts in the middle of one example and ends in the middle of the next. That's fine: each seat still asks "what comes next, given what's before me?". Every question has a real answer, so nothing needs to line up.

2. **The blank line marks the end, not a length.** The model learns "after the answer comes `\n\n`". So it can stop after 6 characters or after 68, whatever the answer needs. `chat()` stops at the blank line.

3. **Big models do need equal lengths, for speed.** When they put examples side by side in a batch, they pad short ones with filler up to the same length and tell the loss to ignore the filler (**padding** and **masking**). We don't need that, because we glue everything into one text.

What length *does* matter for here is the **context (64)**. 124 of the 208 examples are longer than 64 characters. By the time the model writes the end of a long answer, the start of the question has scrolled out of view. Usually it doesn't matter, because the answer's start is still visible and says enough. But it's a reason to keep answers short.

**What to check:** read through `data/alice_qa.txt`. If an answer is wrong, or you'd like to add questions, edit the file directly: keep the format (`Question: …`, new line, `Answer: …`, blank line), use only the book's characters, and use `’` for apostrophes.

#### The Luna examples (what Step 6 uses now)

Built the same way, from facts in `luna.txt`: [`data/luna_qa.txt`](../data/luna_qa.txt) and [`data/luna_qa_test.txt`](../data/luna_qa_test.txt).

| | Training | Held back |
|---|---|---|
| Luna facts | 45 × 4 = 180 | 45 × 1 = 45 |
| Not about Luna → `I only know about Luna and the Magic Garden.` | 16 | 4 |
| **Total** | **196** | **49** |

They use the straight `'` (as in `Luna's`), because Luna's text has it and it's what you type on a keyboard. They also use the story's spelling (*color*, *favorite*). Example:

```
Question: Where does Pip live?
Answer: In the roots of a willow tree near a babbling brook.
```

### 6.3 Fine-tuning: the real runs (and what went wrong first)

We first fine-tuned on **Alice** (the examples from 6.2). The first tries failed, and the reasons are the main lessons of this step.

**How we measure "right":** for each question, the model writes an answer by always picking **the most likely next character** (no marbles: for answers we want its best guess, not variety), until it writes the blank line. The answer counts as right only if it matches **exactly**.

**Try 1: like pretraining, just on the Q&A file** (learning rate 0.001, dropout 0.1, 3,000 rounds):

```
'Which animal is late?'   → 'The Mock Turtle.'   (want 'The White Rabbit.')
'Which cat can disappear?' → 'The Mock Turtle.'   (want 'The Cheshire Cat.')
'Who is the thief of the tarts?' → 'The Mock Turtle.'
```

**5 of 208** training questions right. It learned the *format* (`Answer: The ….` then a blank line), but answered almost everything with the same name. And the **book loss rose from 1.541 to 2.916**: it was forgetting the book.

**What we changed, one thing at a time** (Alice, 3,000 rounds unless noted):

| Try | Change | Training right | Held-back right | Book loss (start 1.541) |
|---|---|---|---|---|
| 1 | like pretraining | 5/208 | 2/52 | 2.916 |
| 2 | **loss on answer characters only** | 9/208 | 1/52 | 4.287 |
| 3 | + bigger nudges (learning rate 0.001 → 0.003) | 134/208 | 19/52 | 5.464 |
| 4 | + **dropout off** | **207/208** | 25/52 | 5.476 |
| 5 | + **8 book chunks in every round**, 6,000 rounds | 194/208 | **26/52** | **1.570** |

**Lesson 1: count the loss only on the answers.** Two-thirds of the Q&A text is questions (9,842 of 14,566 characters are not answer characters). The model can't know which question comes next, so most of its effort went into guessing questions. With the loss on the **4,724 answer characters** only, all the effort goes into "given this question, write this answer". The question is still *read* (it's in the context), it just isn't *scored*. This is standard in real fine-tuning, and is called **loss masking**.

**Lesson 2: dropout gets in the way of recall.** Dropout (4.7f) stops memorising, but here we *want* exact recall: "pink eyes" must lead to exactly `The White Rabbit.`. With dropout on, 134/208. With it off, 207/208.

**Lesson 3: it forgets the book unless it keeps reading it.** Trained on Q&A alone, the book loss went from 1.541 to 5.476: worse than the bigram (2.41). It overwrote its book knowledge with the Q&A file. This is called **catastrophic forgetting**. The fix is simple: in every round, also train on 8 chunks of the book (next to the 32 Q&A chunks). The book loss stayed at 1.570, and held-back answers didn't suffer (26/52 vs. 25/52). Real models do the same: they mix some pretraining text into fine-tuning.

**Lesson 4 (my own bug, kept here because it's instructive):** in one version, the test prompt ended at `Answer:` without the space, but in training every answer starts after `Answer: ` with a space. Asked something slightly different from what it practised, the model often answered nothing at all. **The prompt in use must match the training format exactly**, down to the space. In real chat models this is the **chat template**.

**Final settings** (in [`step6_finetune.py`](step6_finetune.py)): start from the Step 5 model, answer-only loss, learning rate 0.003, dropout off, 32 Q&A chunks + 8 book chunks per round, 6,000 rounds (about 5 minutes).

**The real run on Luna:**

```
1. Before fine-tuning: the step-5 model
  'Who is Luna?'         → 'and the Mock Turtle to the thing and the something to the so'

2. Fine-tuning: 6,000 rounds × (32 Q&A + 8 book chunks)
 round  answer loss  held-back  book loss    right  held-back   min
     0        1.733      1.769      1.575    0/196       0/49   0.9
 2,000        0.207      0.246      1.647  108/196      15/49   2.4
 4,000        0.175      0.236      1.603  169/196      25/49   3.9
 6,000        0.166      0.236      1.586  175/196      24/49   5.4

3. After: the held-back questions (some of them)
  ✓ Where is Luna's burrow?                    → In a cozy burrow beneath a giant oak tree.
  ✓ What did Pip collect for winter?           → Seeds for his family's winter storage.
  ✓ What present did Celeste give Luna?        → A golden locket shaped like a flower.
  ✓ What is a planet?                          → I only know about Luna and the Magic Garden.
  ✗ Tell me who Luna is.                       → A tiny silver trowel.          (want: A little white rabbit.)
  ✗ What do they call the field mouse?         → Dandelions for Nana Bunny's tea. (want: Pip.)
  ✗ How many squirrels were crying?            → Their favorite acorn.          (want: Three.)
  ✗ What is a car?                             → To the Magic Garden.           (want: I only know about…)

  'Who is Luna?'         → 'A little white rabbit.'
  'What is an atom?'     → 'I only know about Luna and the Magic Garden.'
  'Who is Alice?'        → 'A tiny silver trowel.'
```

| | Training questions right | Held-back right |
|---|---|---|
| Alice | 194/208 (93%) | 26/52 (50%) |
| **Luna** | **175/196 (89%)** | **24/49 (49%)** |

**What it learned, and what it didn't**

- **It answers.** The same model that wrote `and the Mock Turtle to the thing…` now answers in the format, with an answer from the story, and stops. That's fine-tuning working.
- **It's matching words, not understanding.** It gets held-back questions right when they share words with a training question: "What did Pip **collect for winter**?" works, because training had "What was Pip **collecting**?". It fails when the words are different: "**Tell me** who Luna is." gives `A tiny silver trowel.`, even though "Who is Luna?" works. A character model with 58,000 numbers can only notice that letter patterns look similar; it has no idea what "tell me" means.
- **The answers are always one of the trained answers.** Even when wrong, it picks a real answer, just for a different question. It never invents a new answer, because it only ever practised these 45 answers.
- **"I don't know" partly works:** 1 of 4 held-back non-Luna questions. "Who is Alice?" → `A tiny silver trowel.`: Alice is a name it read in pretraining, but no Q&A example covered it.
- **The book barely suffered:** Alice val loss 1.575 → 1.586, thanks to the book chunks.

**Why ChatGPT is different:** it has billions of numbers, read trillions of words (so it really learned that "tell me who X is" and "who is X?" mean the same), and was fine-tuned on huge numbers of varied examples. Our model goes through the same *steps* (pretrain → fine-tune with masked loss → template), at a tiny size.

### 6.4 `chat()`: ask it yourself

[`step6_chat.py`](step6_chat.py) is the **chat wrapper**. It doesn't train anything; it only loads `checkpoints/luna/finetuned.pt` (made by step 6) and answers.

```bash
uv run character/step6_chat.py                    # type questions; empty line or Ctrl-D stops
uv run character/step6_chat.py "Who is Luna?"     # one question, one answer
```

Every time you press Enter, it does five things:

0. **Tidies the question** so it looks like the training questions: a capital first letter, a `?` at the end, and **names with their capitals back** (`who is luna` → `Who is Luna?`). All 196 training questions have both, and the model learned "`?` + new line + `Answer: ` → write a short answer". Without them it writes book text instead (real numbers in 7.4, "Why `who is Luna` failed").
1. **Checks the characters.** The model only knows its 86 characters. Anything else (an emoji, Chinese letters) has no token embedding, so `chat()` says so politely instead of crashing. A curly `’` is turned into a straight `'` first, because the Q&A files use the straight one.
2. **Wraps your text in the training format:** `Question: <your text>\nAnswer: `. This must be exactly the format it was fine-tuned on, space included (lesson 5 in 6.3).
3. **Lets the model write**, one character at a time, always its best guess (no marbles), until it writes the blank line.
4. **Shows only the answer**, not the wrapper.

There is no search and no lookup anywhere: the answer comes only from the 58,134 learned numbers. That's the "no RAG" goal.

**A real session** (these are the actual answers):

| You type | Model answers | Right? | Why |
|---|---|---|---|
| Who is Luna? | A little white rabbit. | ✓ | trained question |
| Where does Luna live? | In a cozy burrow beneath a giant oak tree. | ✓ | new wording, shares "Luna" and "live" |
| who is luna? | A little white rabbit. | ✓ | lower-case still works: `l` vs `L` is a small difference |
| What did Celeste give Luna? | A golden locket shaped like a flower. | ✓ | |
| What is the capital of France? | I only know about Luna and the Magic Garden. | ✓ | not about the story |
| Who is Nana Bunny? | Luna's grandmother. | ✓ | |
| Tell me about Pip. | He was lost. | ✗ | that's the answer to "Why was Pip crying?" |
| Who is Pip? | He was lost. | ✗ | the only training questions with the word "Pip" in them ("What was wrong with Pip?", "What happened to Pip?") all have the answer `He was lost.`. The right answer, `A tiny field mouse named Pip.`, was only asked as "Who did Luna find crying?" and similar |
| What's Luna's favourite food? 🥕 | (I can't read these characters: 🥕. …) | | not in the vocabulary |

**Long questions.** The model can only see 64 characters (its context length). `chat()` adds 19 characters around your question (`Question: `, the new line, `Answer: `), so only **45 characters** of a question fit. Longer, and the start falls out of view, including the `Question:` part. Then it's guessing: "Why did Luna go into the garden, and what happened to her when she met the fairy?" → `A fountain of white marble.`. `chat()` adds a note when that happens.

**What it shows.** This is a real, working question-answering model built from nothing: it reads your question and writes an answer it learned. But it's the same as 6.3: it **matches letter patterns** and picks one of the 45 answers it practised. Ask in words close to the training questions and it's usually right; ask differently and it confidently gives a wrong answer from the list.

#### What if a question has a character that's not in the vocabulary?

**In our code: it stops with an error, and nothing is added.** `encode` looks up every character in `char_to_id`. For a character that isn't there, there's no ID:

```
encode("Who is Luna? 🥕", char_to_id)   →   KeyError: '🥕'
```

That's why the Q&A and RL files were checked against the vocabulary (6.2, 7.2), and why `chat()` refuses such characters politely (6.4).

**Why we don't just add it during SFT or RL:** a character's ID is a row number in two tables, the token embeddings (input) and the output layer (output). Adding a character means adding a row to both. That new row starts as random numbers: the model has never seen the character, so it knows nothing about it. It would only learn it from training examples that contain it.

**If you did add one, it must go at the end, never in sorted order.** Our vocabulary is sorted (Step 1), which is fine *before* training. *After* training, every learned row belongs to an ID: row 24 of the ID-vector table is what the model learned about `A`. If you re-sort, the IDs shift and every row now belongs to the wrong character. That's exactly what happened when Luna was added (real numbers):

| Character | ID (Alice only) | ID (Alice + Luna, re-sorted) |
|---|---|---|
| `A` | 14 | 24 |
| `a` | 43 | 53 |
| `?` | 13 | 23 |
| `’` | 72 | 83 |

72 of the 75 IDs changed, because the new characters (`" ' 1 2 4–9 –`) were sorted in among the old ones. So the Alice-only model couldn't be reused: we trained Step 5 again from scratch.

The safe way, if a model is already trained: give the new character the next free number (86, 87, …), so no old ID moves; add one new random row to the ID-vector table and one new output row; then train on text that uses it. Real libraries do exactly this (`resize_token_embeddings` in Hugging Face).

**What real LLMs do:**
- **Nothing is ever unknown.** Their tokenizers (byte-level BPE, as in GPT-2) can fall back to the raw bytes of any text. Every possible byte (256 of them) has its own token, so even an emoji or a new language can always be written, just as several small tokens. (See [Tokenization](Tokenization.md).)
- **New tokens are added at the end, and only for special purposes.** For example, chat models add markers like `<|im_start|>` for their chat template during fine-tuning. They get the next free IDs, so no existing ID moves.
- **Changing the vocabulary in a bigger way** means retraining, as we did for Luna.

### 6.5 Results: the whole path, in one place

**From nothing to answering**, every number from a real run:

| Stage | Learned numbers | What it can do | Real result |
|---|---|---|---|
| Random start | | nothing: every character equally likely | loss 4.49 (≈ 1 of 89) |
| Bigram (Step 3) | 5,625 | "which letter follows which" | val loss 2.41 (≈ 1 of 11) |
| 1 attention, context 8 (Step 4) | 8,203 | looks back 8 characters: first real words | 2.183 |
| Tiny GPT, Alice (Step 5) | 57,419 | 4 blocks, context 64, layer norm, dropout: Alice-like sentences | **1.546** (≈ 1 of 5) |
| Tiny GPT, Alice + Luna (Step 5 again) | 58,134 | the same, two books | 1.579 |
| Fine-tuned on Luna Q&A (6.3) | 58,134 | answers in the format, and stops | **175/196** trained, **24/49** new phrasings |
| `chat()` (6.4) | (no training) | you type, it answers | see 6.4 |

**What worked best, per upgrade** (the lessons that are true for big models too):

1. **Seeing further back mattered most.** Context 8 → 64 gained 0.27 for under 2,000 extra numbers; 2 more blocks at context 8 gained 0.002 for 25,000 extra numbers. The right upgrade beats a bigger model (4.7c, 4.7d).
2. **Deep models need layer norm.** 4 blocks without it blew up (loss 11.985); with it, 1.815 at context 8, and 1.564 at context 64 (4.7e).
3. **Dropout pays off only with longer training** (1.546 at 20,000 rounds, worse at 10,000) (4.7f).
4. **Fine-tuning needs the right loss:** count only the answer characters. Plain training got 5/208; answer-only loss with dropout off got 207/208 (6.3).
5. **Keep some of the old data in**, or it forgets: book loss 1.541 → 5.476 without, 1.570 with 8 book chunks per round (6.3).
6. **The prompt must match training exactly**, down to the space after `Answer:` (6.3).

**What this tiny model can do:**
- write text in the style of the books;
- answer questions about Luna, **without looking anything up**, when the wording is close to a training question;
- say "I only know about Luna and the Magic Garden." to many questions that aren't about the story.

**What it can't do, and why:**

| Can't | Why | What bigger models do |
|---|---|---|
| Understand new wording ("Tell me who Luna is." ✗) | It learned letter patterns from 45 facts; it never saw enough text to learn that "tell me who X is" = "who is X?" | Pretrain on vastly more text, so meanings, not just spellings, are learned |
| Give an answer it didn't practise | Fine-tuning only ever showed it 45 answers, so it picks one of them | Fine-tune on huge numbers of varied examples; the pretrained model already knows how to write new sentences |
| Know it doesn't know | "Who is Alice?" → `A tiny silver trowel.`: confident and wrong | Partly solved with more "I don't know" examples and preference tuning; still a known weakness of all LLMs |
| Read long questions | It sees only 64 characters; questions over 45 fall out of view | Contexts of thousands to millions of tokens |
| Learn new facts after training | Facts live in the weights; a new fact means training again | The same, which is why products add RAG or tools; we skipped that on purpose |

**The honest summary.** The steps are the real ones: tokenize → pretrain on text → fine-tune on question/answer examples with answer-only loss → wrap in a chat template. ChatGPT-style models follow the same stages. The difference is size: GPT-2 small alone has 124 million learned numbers (about 2,000 times ours) and read about 40 GB of text (ours: about 180 KB, the two books). Size is what turns "matching letter patterns" into something that looks like understanding.

**Where to go next** (options, not done):

| Option | What it would show |
|---|---|
| More phrasings per fact (e.g. 10 instead of 4) | Whether held-back accuracy (49%) goes up when it sees more ways of asking |
| Word or BPE tokens instead of characters | Whether it handles wording better when it sees whole words (the comparison postponed from Step 5) |
| A tiny RL step | Reward 1 for an exact right answer, 0 otherwise; nudge toward rewarded answers (see "What is RL") |

## Step 7: RL (reinforcement learning) with checkable answers

Real chat models are made in three stages: pretraining (Steps 1–5), fine-tuning (Step 6) and RL. This step adds the third one, at our tiny size. "What is RL" above explains the idea; this is how we'll do it.

### 7.1 The plan

**The kind of RL:** *RL with checkable answers*. A tiny program gives the score: **1 if the answer is exactly right, 0 if not.** No people, no reward model. This is the kind used for maths and coding in today's "thinking" models.

**The big difference from Step 6:** in fine-tuning we *showed* the model the right answer and it copied it, character by character. In RL it never sees the right answer. It only writes its own answers and gets told 1 or 0.

**One round of RL:**

1. Pick a few questions.
2. For each question, the model **writes 8 answers**, pulling marbles (so they differ). Each written answer is called a **try** (also *sample* or *rollout*).
3. **Score each try:** 1 if it's exactly the right answer, 0 if not.
4. **Compare each try with its group's average.** If 3 of 8 tries were right, the average is 0.375. A right try is 0.625 *above* average, and a wrong one 0.375 *below*. That difference is called the **advantage**.
5. **Nudge:** make the characters of above-average tries more likely, and the characters of below-average tries less likely, in proportion to the advantage.
6. If all 8 tries were right, or all 8 were wrong, every advantage is 0: **nothing to learn** from that question this round.

This "compare with the group's average" idea is how **GRPO** works, the RL method behind DeepSeek-R1. We use a simplified version of it.

**Questions:** a new file, `data/luna_qa_rl.txt`, with 2 new wordings per fact (90) plus 8 new not-about-Luna questions. The right answers in it are only used by the score-checker; the model never trains on them as text. The held-back test file from Step 6 (49 questions) stays untouched, so we can compare: **does RL on new wordings help with other new wordings it never saw?** That's where fine-tuning was weak (24/49).

**What stays from Step 6:** start from the fine-tuned model (`checkpoints/luna/finetuned.pt`), dropout off, and a few book chunks every round so it doesn't forget the book.

**The first real measurement: can RL work here at all?** RL can only reward a right answer that the model actually writes. If the model never writes the right answer, it always scores 0 and there is nothing to learn. So before building anything, we let the fine-tuned model answer the 49 held-back questions 8 times each, pulling marbles:

| How it answers | Questions answered right |
|---|---|
| Best guess, once (Step 6) | 24/49 |
| Marbles, 8 tries: **at least one** try right | **31/49** |
| Marbles, 8 tries, but every probability flattened (temperature 1.5) | 11/49 |

Counted one by one: on **8 questions** the best guess is wrong but at least one try is right. Those are the questions RL can fix: it rewards the right tries until they become the best guess. On **17** none of the 8 tries was right, so RL gets no signal there. (And on 1 question the best guess is right but no marble-pulled try was: marbles add mistakes too.)

The flattened row (temperature 1.5 makes unlikely characters more likely) is much worse: the answers get misspelled, and a misspelled answer scores 0. So we pull marbles with the model's normal probabilities.

**This is a real lesson about RL in big models too:** RL mostly *sharpens* what the model can already sometimes do; it rarely teaches something completely new. That's why fine-tuning comes first.

The plan for the rest of Step 7:

| Sub-step | What |
|---|---|
| 7.1 | The plan, and checking that RL can work (above) |
| 7.2 | Build `data/luna_qa_rl.txt` (new wordings, answers only for scoring) |
| 7.3 | `step7_rl.py`: the RL loop, real runs, before/after on the held-back questions |
| 7.4 | Results: what RL fixed, what it couldn't, and the three stages side by side |

### 7.2 The RL questions (`data/luna_qa_rl.txt`)

**What's in it:** 98 questions, in the same `Question: … / Answer: … / blank line` format as Step 6, so the same reader works.

| Part | Count | Example |
|---|---|---|
| 2 new wordings per fact | 45 × 2 = 90 | `What animal is Luna?` → `A little white rabbit.` |
| new not-about-Luna questions | 8 | `How do fish swim?` → `I only know about Luna and the Magic Garden.` |

**How the answers are used, and how they aren't.** In Step 6, the answer was *training text*: the model copied it character by character. Here the model never reads the answer. The answer is only used by the **score-checker**, the tiny program that compares what the model wrote with it and says 1 or 0. That's the whole difference between fine-tuning data and RL data. (In maths RL it's the same: you only need the final number to check, not a worked-out solution.)

**Checks, by the generator script** (like 6.2):
- every character is in the 86-character vocabulary;
- no question appears twice;
- no question is the same as one in the Step 6 training or held-back files. Three were, and I replaced them;
- by eye: none is a near-copy of a held-back question. Six were too close (for example `What gift did Celeste give Luna?` next to the held-back `What present did Celeste give Luna?`), so I reworded them. Otherwise RL could "pass" the held-back test just by learning nearly the same sentence.

**The starting point** (the fine-tuned model, before any RL):

| | Best guess right | At least one of 8 tries right |
|---|---|---|
| RL questions (98) | 52/98 | 63/98 |
| Held-back questions (49), from 7.1 | 24/49 | 31/49 |

Counted one by one, on the RL questions:

| Best guess | Some of 8 tries right? | Questions | What RL can do |
|---|---|---|---|
| right | yes | 48 | make it surer |
| **wrong** | **yes** | **15** | **fix it**: reward the right tries |
| right | no | 4 | nothing to reward; the best guess is right anyway |
| wrong | no | 31 | nothing: it never writes the right answer |

#### Two questions about RL, with real answers

**1. Does the model give a different answer every time it's asked the same question?**

It depends on how it picks the next character:

- **Best guess** (Step 6 and `chat()`): **always the same answer.** It always takes the most likely character, so the same question always gives the same characters.
- **Pulling marbles** (RL tries): **different answers, often.** Every character is a random pick, weighted by the probabilities, so one unlucky pick early on sends the answer somewhere else.

Real tries from the fine-tuned model: the same question, 8 tries, asked twice:

```
What color is the secret gate?   (right: "A faded blue."   best guess: "A faded blue.")
  1st 8 tries: 3 right   A faded blue. ×3 | Behind a curtain of climbing roses. ×4 | Behind a cursies fadenth specions…
  2nd 8 tries: 4 right   A faded blue. ×4 | Behind a curtain of climbing roses. ×2 | A f“Ke and you think you’re rootmady table. | Behile THED the March Hare was sadders.
Why was Pip sad?   (right: "He was lost.")
  1st 8 tries: 6 right   the other 2 start "He was lo…" and then run off into book text
  2nd 8 tries: 4 right   wrong ones: "Hole." and three that run off into book text
```

**That variety is what RL needs.** If all 8 tries were the same, they'd all score the same, every advantage would be 0, and there would be nothing to learn. RL learns from the *difference* between tries that scored 1 and tries that scored 0. Here it learns two things at once: "say `A faded blue.`, not `Behind a curtain…`", and "stop after the answer instead of running off into the book".

**Marbles make more mistakes than the best guess.** With one marble-pulled try, only 31/98 RL questions are right, compared with 52/98 for the best guess. Pulling marbles is for *exploring* during training; for a final answer you still use the best guess.

**2. How many times should the same question be tried?**

There are two numbers to choose:

**(a) Tries per question in one round (the group size).** More tries means more chance that at least one is right, and a question with no right try teaches nothing. Real counts, RL questions:

| Tries per question | Questions with at least one right try |
|---|---|
| 1 | 31/98 |
| 2 | 43/98 |
| 4 | 60/98 |
| **8** | **64/98** |
| 16 | 72/98 |
| 32 | 74/98 |

Each doubling helps less (**diminishing returns**), but costs twice as much: every try is up to 80 characters the model has to write. 8 is a common middle choice (real GRPO runs often use 8 to 64 per question). We'll use 8; 16 is something to try later.

**(b) How many rounds in total.** There's no formula; it's decided like the number of training rounds in pretraining: **train, and measure every so often on questions it never trains on** (here, the 49 held-back questions). Stop when the score stops improving, or starts getting worse. Every round asks different questions, so across all rounds each question is asked many times, each time with 8 fresh tries.

RL has one extra reason to stop early: the model can drift. Pushed hard toward "the answers that scored", it can get worse at the book or at things the score doesn't check. That's why we keep the book chunks in, and watch the book loss as well.

#### Inside one RL nudge: how "right" and "wrong" reach the model

**The short version:** the score never goes into the model as an input. It's a **weight on the loss**. For each try we ask "how likely did the model think these exact characters were?", then push that up for above-average tries and down for below-average ones. The same backward pass and optimizer as in pretraining do the rest.

A real example, step by step: "What color is the secret gate?", the 8 tries of the first set above.

**Step 1: score the 8 tries, and subtract the average.**

```
scores      1      1      0      1      0      0      0      0       average 0.375
advantages +0.625 +0.625 -0.375 +0.625 -0.375 -0.375 -0.375 -0.375
```

**Step 2: for each try, look up the probability the model gave every one of its characters.** This is the same "probability of the right character" as in the loss since Step 3. Only now, "right" means "the character this try actually wrote". Real numbers:

```
"A faded blue."      A:0.52 ␣:1.00 f:0.97 a:0.93 d:0.97 e:1.00 d:1.00 ␣:0.99 b:0.99 l:0.96 u:0.99 e:1.00 .:0.96 ⏎:1.00 ⏎:1.00
                     whole answer: 0.52 × 1.00 × 0.97 × … = 0.403
"Behind a curtain…"  B:0.42 e:0.99 h:1.00 … .:0.95 ⏎:0.99 ⏎:0.99
                     whole answer: 0.225
```

The whole decision is in the **first character**: `A` 0.52 vs `B` 0.42. After that, each answer is almost certain to finish the way it started.

Multiplying many probabilities gives tiny numbers, so (as in the loss) we add up their **logs** instead: the **log(probability)** of the whole try. For `A faded blue.` it's −0.91 (e^−0.91 = 0.403).

**Step 3: the RL loss.**

```
loss = −(average over the 8 tries of:  advantage × log(probability) of that try)
```

- For a try with a **plus** advantage, lowering the loss means **raising** its log(probability): those characters become more likely.
- For a try with a **minus** advantage, lowering the loss means **lowering** its log(probability): those characters become less likely.
- The bigger the advantage, the stronger the push. If the advantage is 0, there's no push at all.

So the advantage is like the "right answer" of pretraining, but instead of "this character, 100%", it says "these characters, more" or "these characters, less", and by how much.

**Step 4: the usual nudge.** `loss.backward()` works out, for every one of the 58,134 numbers, which way to move it. `optimizer.step()` moves them. This is exactly the code from Step 3. The only new thing in RL is how the loss is built.

**What one nudge did** (real numbers):

| Nudge size | `A faded blue.` (right here) | `Behind a curtain…` for **"Where is the gate hidden?"** (right there) | Best guess for "Where is the gate hidden?" |
|---|---|---|---|
| before | 0.403 | 0.357 | Behind a curtain of climbing roses. ✓ |
| 0.003 (Step 6's size) | **0.744** | **0.000** | `A fountain of white marble.` ✗ |
| 0.0003 | 0.658 | 0.290 | Behind a curtain of climbing roses. ✓ |
| 0.00003 | 0.434 | 0.351 | Behind a curtain of climbing roses. ✓ |


#### A reminder: softmax and log, the two tools RL uses

**Softmax: logits → probabilities** (first in Step 3, "1b"). The output layer gives every character a logit. Softmax turns them into probabilities in two moves:

1. **Make positive:** e^logit. (e = 2.718. A bigger logit gives a *much* bigger result.)
2. **Divide by the total**, so the probabilities add up to 100%.

Real logits for the first character of the answer to "What color is the secret gate?", top 3 of the 86:

| Character | Logit | Minus the top logit | e^that | ÷ total of these 3 (1.875) |
|---|---|---|---|---|
| A | 18.74 | 0 | 1.000 | 0.533 |
| B | 18.53 | −0.21 | 0.811 | 0.432 |
| C | 16.00 | −2.74 | 0.065 | 0.034 |

("Minus the top logit" first, to keep the numbers small: it doesn't change the result, because the same factor cancels when dividing.) With all 86 characters included, the real probabilities are A 0.519, B 0.422, C 0.034: almost the same, because the other 83 are tiny.

**The one thing to remember: only the *gap* between logits matters.** A is 0.21 above B, so A is e^0.21 = **1.23×** as likely as B (0.519 ÷ 0.422 = 1.23). A gap of 1 gives 2.7×, a gap of 2 gives 7.4×, and a gap of 0 gives 50/50.

**So a nudge changes probabilities by changing gaps.** After the one RL nudge in step 7 below, A is 0.834 and B 0.118: A is now 7.07× as likely as B, which means the gap grew from **0.21 to 1.96**. The nudge pushed A's logit up and B's down.

**Log: probabilities → something we can add up.** The log of a probability is always 0 or below:

| Probability | 1 (sure) | 0.9 | 0.5 | 0.1 | 0.01 |
|---|---|---|---|---|---|
| log | 0 | −0.105 | −0.693 | −2.303 | −4.605 |

Two reasons to use it: logs of the characters **add up** to the log of the whole answer (instead of multiplying tiny numbers), and the loss since Step 3 is exactly −log(probability of the right character). In RL, "log(probability) of a try" is just that, added up over the try's characters.

#### Where every number comes from (a full walkthrough, real numbers)

**1. The scores and the average.** The score-checker compares each try with `A faded blue.`: 3 tries match, so 3 ones and 5 zeros. Average = 3 ÷ 8 = **0.375**. Advantage = score − average: right tries 1 − 0.375 = **+0.625**, wrong ones 0 − 0.375 = **−0.375**.

**2. The probability of one character: 0.52 for `A`.** This is exactly Step 3/4. The model reads `Question: What color is the secret gate?\nAnswer: `, and the 86 output rows each give a logit. Softmax turns logits into probabilities: probability = e^logit ÷ (sum of e^logit of all 86).

```
'A': logit 18.74 → probability 0.519
'B': logit 18.53 → probability 0.422
'C': logit 16.00 → probability 0.034
```

For the next character, the model reads the prompt **plus** `A`, and so on. So every character of a try gets its own probability.

**3. The probability of the whole try: 0.403.** Multiply the probabilities of all its characters. Multiplying many numbers below 1 gets tiny fast, so instead we add up their logs (log turns × into +). This is the same log as in the loss since Step 3:

```
char   A      ␣      f      a      d      e      d      ␣      b      l      u      e      .      ⏎      ⏎
probability 0.519  0.997  0.974  0.929  0.971  0.999  0.999  0.990  0.995  0.957  0.987  0.998  0.960  0.999  0.999
log   −0.657 −0.003 −0.026 −0.074 −0.030 −0.001 −0.001 −0.010 −0.005 −0.044 −0.013 −0.002 −0.041 −0.001 −0.001
sum of logs = −0.909      e^−0.909 = 0.403  (the whole try's probability)
```

That −0.909 is the try's **log(probability)**: "the log *of* the probability" (log(0.403) = −0.909), not "log minus probability". A log(probability) is always 0 or below: 0 means "100% sure", and very negative means "very unlikely".

**4. The loss: −1.903.** Multiply each try's advantage by its log(probability), then average, then flip the sign:

| Try | Text | Score | Advantage | log(probability) | Advantage × log(probability) |
|---|---|---|---|---|---|
| 1, 2, 4 | A faded blue. | 1 | +0.625 | −0.91 | −0.568 each |
| 3, 5, 7, 8 | Behind a curtain of climbing roses. | 0 | −0.375 | −1.49 | +0.559 each |
| 6 | Behind a cursies⏎fadenth specions, | 0 | −0.375 | −39.18 | +14.692 |
| | | | | **sum** | **+15.224** |

Average = 15.224 ÷ 8 = 1.903. Loss = −1.903.

**5. Why lowering this loss does the right thing.** As always, training changes the numbers to make the loss *lower*:

- Right try: 0.625 × (log(probability)). To make the loss lower, the term must go *up*, so the log(probability) must go up (toward 0): `A faded blue.` becomes more likely.
- Wrong try: −0.375 × (log(probability)). To make the loss lower, this term must go up too, but the minus flips it: the log(probability) must go *down*: `Behind a curtain…` becomes less likely.

So "lower the loss" means "more of the right tries, less of the wrong ones", and the advantage sets how hard each one pulls.

**6. `loss.backward()`: a direction for every number.** For each of the 58,134 numbers, PyTorch works out which way, and how strongly, it would raise the loss (the **gradient**, Step 3). Real, the first 4 numbers of the output rows for `A` and `B`:

```
row 'A':   numbers [−0.0507, 0.3122, 0.5456, 0.3363]   direction [+0.459, −0.356, +0.120, −0.143]
row 'B':   numbers [−0.1623, 0.5104, −0.4007, 0.8819]   direction [−0.459, +0.356, −0.120, +0.143]
```

The directions for `A` and `B` are exact opposites: whatever helps `A` hurts `B`, which is the choice this question is about.

**7. `optimizer.step()`: move every number a little the other way.** On this first nudge, the optimizer (AdamW) moves **every number by about the nudge size**, against its direction. Measured: the median move was **0.000300**, the largest 0.000319, with a nudge size of 0.0003. Output row `A`'s first number had direction +0.459, so it moved *down*: −0.0507 → −0.0510.

Tiny moves, but in 58,134 numbers at once, all chosen to help:

```
first character   'A' 0.519 → 0.834    'B' 0.422 → 0.118
'A faded blue.'   log(probability) −0.909 → −0.418   whole probability 0.403 → 0.658
loss              −1.903 → −2.456
```

**8. The nudge-size table.** The same step, starting again from the same fine-tuned model each time, with the nudge size set to 0.003, 0.0003 and 0.00003. After each step, we measure the probabilities of both answers again (step 3). With 0.003, every number moves about 0.003: 10× more. That's enough to wipe out `Behind a curtain…` everywhere, including for "Where is the gate hidden?", where it is the right answer.

**Something the numbers show: one silly try dominates.** Try 6 (`Behind a cursies⏎fadenth…`) contributes +14.7 of the +15.2 total. It was already almost impossible (probability 0.00000000000000001), yet the loss works hardest on pushing it down even further: the log of a tiny probability is a big negative number. That's wasted effort, and one reason real RL methods add brakes (clipping), or average per character instead of per try. We'll watch for it in 7.3.


#### The same walkthrough, every calculation shown

Every number below is computed from the real fine-tuned model, and every step is written out, so each one can be checked by hand.

**About `log`:** it is the *natural* log (`math.log`). log(x) answers "e to what power gives x?". For example, log(0.519) = −0.657, because e^−0.657 = 0.519. And e^ undoes log: e^(log(x)) = x.

##### Table 1: scores → average → advantage

| Try | Text | Score (checker) | Advantage = score − average |
|---|---|---|---|
| 1 | 'A faded blue.' | 1 | 1 − 0.375 = **+0.625** |
| 2 | 'A faded blue.' | 1 | 1 − 0.375 = **+0.625** |
| 3 | 'Behind a curtain of climbing roses.' | 0 | 0 − 0.375 = **-0.375** |
| 4 | 'A faded blue.' | 1 | 1 − 0.375 = **+0.625** |
| 5 | 'Behind a curtain of climbing roses.' | 0 | 0 − 0.375 = **-0.375** |
| 6 | 'Behind a cursies\nfadenth specions,' | 0 | 0 − 0.375 = **-0.375** |
| 7 | 'Behind a curtain of climbing roses.' | 0 | 0 − 0.375 = **-0.375** |
| 8 | 'Behind a curtain of climbing roses.' | 0 | 0 − 0.375 = **-0.375** |

Average = (1 + 1 + 0 + 1 + 0 + 0 + 0 + 0) ÷ 8 = 3 ÷ 8 = **0.375**

##### Table 2: softmax for the first character

The model reads `Question: What color is the secret gate?\nAnswer: ` and its 86 output rows each give a logit. (Gap first, so the e^ numbers stay small; it gives the same probabilities.)

| Character | Logit | Gap = logit − top logit | e^gap | Probability = e^gap ÷ total |
|---|---|---|---|---|
| A | 18.739 | 18.739 − 18.739 = 0.000 | e^0.000 = 1.0000 | 1.0000 ÷ 1.9283 = **0.519** |
| B | 18.533 | 18.533 − 18.739 = -0.206 | e^-0.206 = 0.8139 | 0.8139 ÷ 1.9283 = **0.422** |
| C | 16.001 | 16.001 − 18.739 = -2.737 | e^-2.737 = 0.0648 | 0.0648 ÷ 1.9283 = **0.034** |
| T | 14.745 | 14.745 − 18.739 = -3.994 | e^-3.994 = 0.0184 | 0.0184 ÷ 1.9283 = **0.010** |
| S | 14.578 | 14.578 − 18.739 = -4.161 | e^-4.161 = 0.0156 | 0.0156 ÷ 1.9283 = **0.008** |
| other 81 | | | together 0.0156 | 0.0156 ÷ 1.9283 = 0.008 |

Total = 1.0000 + 0.8139 + 0.0648 + 0.0184 + 0.0156 + 0.0156 = **1.9283**

##### Table 2b: where the logits in Table 2 come from

Each logit is made by one **output row** (Step 4.5), with a "multiply and add" calculation:

1. The model reads the 49 characters of `Question: What color is the secret gate?⏎Answer: `. Each character gets its token embedding plus its position embedding (Step 4), and they pass through the 4 blocks (Step 5) and the final layer norm.
2. What comes out at the **last seat** (the space after `Answer:`) is a **vector of 32 numbers**: everything the model has worked out about "what comes next".
3. Each of the 86 output rows has its own **weights**: 32 learned numbers, plus 1 bonus number (the bias). Its logit = (vector number 1 × weight 1) + (vector number 2 × weight 2) + … + (vector number 32 × weight 32) + bonus.

The **vector is the same** for every output row; **only the weights differ**. Real numbers:

##### Output row A: logit = vector · row A's weights + bonus

| # | Vector number | Row A weight | Vector × weight |
|---|---|---|---|
| 1 | -1.960 | -0.051 | -1.960 × -0.051 = 0.099 |
| 2 | 1.518 | 0.312 | 1.518 × 0.312 = 0.474 |
| 3 | -0.513 | 0.546 | -0.513 × 0.546 = -0.280 |
| 4 | 0.609 | 0.336 | 0.609 × 0.336 = 0.205 |
| 5 | -0.265 | 0.221 | -0.265 × 0.221 = -0.059 |
| 6 | -4.293 | -0.719 | -4.293 × -0.719 = 3.085 |
| 7 | 0.658 | 0.700 | 0.658 × 0.700 = 0.461 |
| 8 | -1.052 | -0.667 | -1.052 × -0.667 = 0.702 |
| 9 | -0.629 | -0.382 | -0.629 × -0.382 = 0.240 |
| 10 | -0.309 | -0.354 | -0.309 × -0.354 = 0.109 |
| 11 | 0.255 | 1.017 | 0.255 × 1.017 = 0.259 |
| 12 | -0.441 | -0.881 | -0.441 × -0.881 = 0.389 |
| 13 | -0.546 | 0.404 | -0.546 × 0.404 = -0.221 |
| 14 | 1.867 | 0.867 | 1.867 × 0.867 = 1.618 |
| 15 | -1.849 | -0.104 | -1.849 × -0.104 = 0.193 |
| 16 | 0.702 | 1.309 | 0.702 × 1.309 = 0.919 |
| 17 | -0.296 | 0.544 | -0.296 × 0.544 = -0.161 |
| 18 | -1.457 | -0.821 | -1.457 × -0.821 = 1.196 |
| 19 | 0.930 | 1.716 | 0.930 × 1.716 = 1.596 |
| 20 | -0.624 | -0.142 | -0.624 × -0.142 = 0.089 |
| 21 | -0.740 | 0.724 | -0.740 × 0.724 = -0.535 |
| 22 | -0.301 | -0.553 | -0.301 × -0.553 = 0.166 |
| 23 | 0.295 | 0.246 | 0.295 × 0.246 = 0.073 |
| 24 | -1.713 | -0.860 | -1.713 × -0.860 = 1.473 |
| 25 | -0.092 | -0.425 | -0.092 × -0.425 = 0.039 |
| 26 | -0.288 | -0.650 | -0.288 × -0.650 = 0.187 |
| 27 | 3.912 | 0.964 | 3.912 × 0.964 = 3.771 |
| 28 | -1.986 | -1.111 | -1.986 × -1.111 = 2.208 |
| 29 | 0.523 | 1.467 | 0.523 × 1.467 = 0.767 |
| 30 | -0.083 | 1.142 | -0.083 × 1.142 = -0.095 |
| 31 | -0.889 | -0.576 | -0.889 × -0.576 = 0.512 |
| 32 | -0.666 | 0.723 | -0.666 × 0.723 = -0.481 |

Sum of the 32 products = **18.998**  
Logit = 18.998 + bonus (-0.259) = **18.739** (the model itself gives 18.739)


##### Output row B: logit = vector · row B's weights + bonus

| # | Vector number | Row B weight | Vector × weight |
|---|---|---|---|
| 1 | -1.960 | -0.162 | -1.960 × -0.162 = 0.318 |
| 2 | 1.518 | 0.510 | 1.518 × 0.510 = 0.775 |
| 3 | -0.513 | -0.401 | -0.513 × -0.401 = 0.206 |
| 4 | 0.609 | 0.882 | 0.609 × 0.882 = 0.537 |
| 5 | -0.265 | -0.097 | -0.265 × -0.097 = 0.026 |
| 6 | -4.293 | -0.496 | -4.293 × -0.496 = 2.130 |
| 7 | 0.658 | 2.040 | 0.658 × 2.040 = 1.342 |
| 8 | -1.052 | -0.796 | -1.052 × -0.796 = 0.838 |
| 9 | -0.629 | 0.144 | -0.629 × 0.144 = -0.091 |
| 10 | -0.309 | -0.129 | -0.309 × -0.129 = 0.040 |
| 11 | 0.255 | 0.121 | 0.255 × 0.121 = 0.031 |
| 12 | -0.441 | 0.032 | -0.441 × 0.032 = -0.014 |
| 13 | -0.546 | -0.623 | -0.546 × -0.623 = 0.340 |
| 14 | 1.867 | 1.506 | 1.867 × 1.506 = 2.812 |
| 15 | -1.849 | -0.153 | -1.849 × -0.153 = 0.283 |
| 16 | 0.702 | 1.228 | 0.702 × 1.228 = 0.862 |
| 17 | -0.296 | 0.975 | -0.296 × 0.975 = -0.289 |
| 18 | -1.457 | -1.204 | -1.457 × -1.204 = 1.754 |
| 19 | 0.930 | 1.825 | 0.930 × 1.825 = 1.697 |
| 20 | -0.624 | -0.475 | -0.624 × -0.475 = 0.296 |
| 21 | -0.740 | -0.318 | -0.740 × -0.318 = 0.235 |
| 22 | -0.301 | 0.245 | -0.301 × 0.245 = -0.074 |
| 23 | 0.295 | -0.243 | 0.295 × -0.243 = -0.072 |
| 24 | -1.713 | 1.035 | -1.713 × 1.035 = -1.774 |
| 25 | -0.092 | -0.103 | -0.092 × -0.103 = 0.009 |
| 26 | -0.288 | 1.242 | -0.288 × 1.242 = -0.357 |
| 27 | 3.912 | 1.805 | 3.912 × 1.805 = 7.062 |
| 28 | -1.986 | 0.129 | -1.986 × 0.129 = -0.256 |
| 29 | 0.523 | 0.061 | 0.523 × 0.061 = 0.032 |
| 30 | -0.083 | 0.621 | -0.083 × 0.621 = -0.052 |
| 31 | -0.889 | -0.519 | -0.889 × -0.519 = 0.462 |
| 32 | -0.666 | -0.089 | -0.666 × -0.089 = 0.059 |

Sum of the 32 products = **19.168**  
Logit = 19.168 + bonus (-0.635) = **18.533** (the model itself gives 18.533)

**Why A ends up 0.206 above B:** both rows like vector number 27 (3.912): A gets 3.771 from it, B 7.062. But A gets more from numbers 6, 28 and 24 (3.085 vs 2.130, 2.208 vs −0.256, 1.473 vs −1.774). After all 32 products, A's sum is 18.998 and B's 19.168. Then the bonus decides it: A −0.259, B −0.635. So 18.739 vs 18.533.

**What training changes:** the weights, the bonuses, and everything before them that makes the vector (token embeddings, position embeddings, the 4 blocks). The RL nudge in this section changed all of them a little, so that row A's logit rose compared with row B's.

##### What are the 86 output rows, and why 86?

**One output row per character the model can write.** The model's job is always "which character comes next?", so it needs one logit for every possible answer. The possible answers are the **vocabulary**: every different character found in the two books (Step 1). Alice has 75, and Luna adds 11 more (`" ' 1 2 4 5 6 7 8 9 –`), so 75 + 11 = **86**.

All 86, with their IDs (sorted by the computer's character code, as in Step 1):

```
0:⏎  1:␣  2:!  3:"  4:'  5:(  6:)  7:*  8:,  9:-  10:.
11:0 12:1 13:2 14:3 15:4 16:5 17:6 18:7 19:8 20:9  21::  22:;  23:?
24:A … 49:Z   (26 capitals)
50:[  51:]  52:_
53:a … 78:z   (26 small letters)
79:ù  80:–  81:—  82:‘  83:’  84:“  85:”
```

Row number 24 gives the logit for `A`, row 25 for `B`, and so on.

**In the code** it's one line in `step5_tiny_gpt.py`: `nn.Linear(32, 86)`, a table of 86 rows × 32 weights, plus 86 bonuses: 86 × 32 + 86 = 2,752 + 86 = **2,838** learned numbers.

**What follows from "only 86":**
- It can never write a character outside the 86, like `🥕`, `é` or Chinese characters. There is no output row for it.
- It can't read one either: there's no token embedding for it. That's why `chat()` refuses them (6.4).
- If the books changed, the vocabulary would change, and the output layer would no longer match: the model would have to be trained again (Step 5 again: Alice + Luna).

**In big models**, the output layer has one row per **token**, not per character. GPT-2 has 50,257 tokens, so 50,257 output rows, each one for a whole word or a piece of a word (see [Tokenization](Tokenization.md)).

##### Table 3.1: 'A faded blue.', character by character

| # | Character | Probability (softmax, as Table 2) | log(probability) |
|---|---|---|---|
| 1 | A | 0.519 | log(0.519) = -0.657 |
| 2 | ␣ | 0.997 | log(0.997) = -0.003 |
| 3 | f | 0.974 | log(0.974) = -0.026 |
| 4 | a | 0.929 | log(0.929) = -0.074 |
| 5 | d | 0.971 | log(0.971) = -0.030 |
| 6 | e | 0.999 | log(0.999) = -0.001 |
| 7 | d | 0.999 | log(0.999) = -0.001 |
| 8 | ␣ | 0.990 | log(0.990) = -0.010 |
| 9 | b | 0.995 | log(0.995) = -0.005 |
| 10 | l | 0.957 | log(0.957) = -0.044 |
| 11 | u | 0.987 | log(0.987) = -0.013 |
| 12 | e | 0.998 | log(0.998) = -0.002 |
| 13 | . | 0.960 | log(0.960) = -0.041 |
| 14 | ⏎ | 0.999 | log(0.999) = -0.001 |
| 15 | ⏎ | 0.999 | log(0.999) = -0.001 |

log(probability of the whole try) = (-0.657) + (-0.003) + (-0.026) + (-0.074) + (-0.030) + (-0.001) + (-0.001) + (-0.010) + (-0.005) + (-0.044) + (-0.013) + (-0.002) + (-0.041) + (-0.001) + (-0.001) = **-0.909**  
Probability of the whole try = e^-0.909 = **0.403**

##### Table 3.2: 'Behind a curtain of climbing roses.', character by character

| # | Character | Probability (softmax, as Table 2) | log(probability) |
|---|---|---|---|
| 1 | B | 0.422 | log(0.422) = -0.863 |
| 2 | e | 0.992 | log(0.992) = -0.008 |
| 3 | h | 0.996 | log(0.996) = -0.004 |
| 4 | i | 0.970 | log(0.970) = -0.030 |
| 5 | n | 0.994 | log(0.994) = -0.006 |
| 6 | d | 0.980 | log(0.980) = -0.021 |
| 7 | ␣ | 0.962 | log(0.962) = -0.038 |
| 8 | a | 0.982 | log(0.982) = -0.019 |
| 9 | ␣ | 0.950 | log(0.950) = -0.052 |
| 10 | c | 1.000 | log(1.000) = -0.000 |
| 11 | u | 0.998 | log(0.998) = -0.002 |
| 12 | r | 0.995 | log(0.995) = -0.005 |
| 13 | t | 0.973 | log(0.973) = -0.027 |
| 14 | a | 0.992 | log(0.992) = -0.008 |
| 15 | i | 0.985 | log(0.985) = -0.015 |
| 16 | n | 0.999 | log(0.999) = -0.001 |
| 17 | ␣ | 0.996 | log(0.996) = -0.004 |
| 18 | o | 0.999 | log(0.999) = -0.001 |
| 19 | f | 0.996 | log(0.996) = -0.004 |
| 20 | ␣ | 0.990 | log(0.990) = -0.010 |
| 21 | c | 0.999 | log(0.999) = -0.001 |
| 22 | l | 0.982 | log(0.982) = -0.018 |
| 23 | i | 0.978 | log(0.978) = -0.022 |
| 24 | m | 0.984 | log(0.984) = -0.016 |
| 25 | b | 0.991 | log(0.991) = -0.009 |
| 26 | i | 0.999 | log(0.999) = -0.001 |
| 27 | n | 0.991 | log(0.991) = -0.010 |
| 28 | g | 0.962 | log(0.962) = -0.039 |
| 29 | ␣ | 0.988 | log(0.988) = -0.013 |
| 30 | r | 0.905 | log(0.905) = -0.100 |
| 31 | o | 0.955 | log(0.955) = -0.046 |
| 32 | s | 0.980 | log(0.980) = -0.020 |
| 33 | e | 0.990 | log(0.990) = -0.010 |
| 34 | s | 0.997 | log(0.997) = -0.003 |
| 35 | . | 0.948 | log(0.948) = -0.053 |
| 36 | ⏎ | 0.991 | log(0.991) = -0.009 |
| 37 | ⏎ | 0.995 | log(0.995) = -0.005 |

log(probability of the whole try) = (-0.863) + (-0.008) + (-0.004) + (-0.030) + (-0.006) + (-0.021) + (-0.038) + (-0.019) + (-0.052) + (-0.000) + (-0.002) + (-0.005) + (-0.027) + (-0.008) + (-0.015) + (-0.001) + (-0.004) + (-0.001) + (-0.004) + (-0.010) + (-0.001) + (-0.018) + (-0.022) + (-0.016) + (-0.009) + (-0.001) + (-0.010) + (-0.039) + (-0.013) + (-0.100) + (-0.046) + (-0.020) + (-0.010) + (-0.003) + (-0.053) + (-0.009) + (-0.005) = **-1.491**  
Probability of the whole try = e^-1.491 = **0.225**

##### Table 3.3: 'Behind a cursies\nfadenth specions,', character by character

| # | Character | Probability (softmax, as Table 2) | log(probability) |
|---|---|---|---|
| 1 | B | 0.422 | log(0.422) = -0.863 |
| 2 | e | 0.992 | log(0.992) = -0.008 |
| 3 | h | 0.996 | log(0.996) = -0.004 |
| 4 | i | 0.970 | log(0.970) = -0.030 |
| 5 | n | 0.994 | log(0.994) = -0.006 |
| 6 | d | 0.980 | log(0.980) = -0.021 |
| 7 | ␣ | 0.962 | log(0.962) = -0.038 |
| 8 | a | 0.982 | log(0.982) = -0.019 |
| 9 | ␣ | 0.950 | log(0.950) = -0.052 |
| 10 | c | 1.000 | log(1.000) = -0.000 |
| 11 | u | 0.998 | log(0.998) = -0.002 |
| 12 | r | 0.995 | log(0.995) = -0.005 |
| 13 | s | 0.002 | log(0.002) = -6.105 |
| 14 | i | 0.300 | log(0.300) = -1.202 |
| 15 | e | 0.639 | log(0.639) = -0.448 |
| 16 | s | 0.213 | log(0.213) = -1.546 |
| 17 | ⏎ | 0.009 | log(0.009) = -4.702 |
| 18 | f | 0.233 | log(0.233) = -1.455 |
| 19 | a | 0.469 | log(0.469) = -0.757 |
| 20 | d | 0.202 | log(0.202) = -1.602 |
| 21 | e | 0.998 | log(0.998) = -0.002 |
| 22 | n | 0.511 | log(0.511) = -0.671 |
| 23 | t | 0.735 | log(0.735) = -0.308 |
| 24 | h | 0.007 | log(0.007) = -5.015 |
| 25 | ␣ | 0.416 | log(0.416) = -0.878 |
| 26 | s | 0.034 | log(0.034) = -3.383 |
| 27 | p | 0.030 | log(0.030) = -3.497 |
| 28 | e | 0.670 | log(0.670) = -0.401 |
| 29 | c | 0.471 | log(0.471) = -0.753 |
| 30 | i | 0.094 | log(0.094) = -2.363 |
| 31 | o | 0.419 | log(0.419) = -0.870 |
| 32 | n | 0.923 | log(0.923) = -0.080 |
| 33 | s | 0.670 | log(0.670) = -0.401 |
| 34 | , | 0.184 | log(0.184) = -1.693 |

log(probability of the whole try) = (-0.863) + (-0.008) + (-0.004) + (-0.030) + (-0.006) + (-0.021) + (-0.038) + (-0.019) + (-0.052) + (-0.000) + (-0.002) + (-0.005) + (-6.105) + (-1.202) + (-0.448) + (-1.546) + (-4.702) + (-1.455) + (-0.757) + (-1.602) + (-0.002) + (-0.671) + (-0.308) + (-5.015) + (-0.878) + (-3.383) + (-3.497) + (-0.401) + (-0.753) + (-2.363) + (-0.870) + (-0.080) + (-0.401) + (-1.693) = **-39.179**  
Probability of the whole try = e^-39.179 = **9.66e-18**

##### Table 4: the loss

| Try | Text | Advantage (Table 1) | log(probability) (Table 3) | Advantage × log(probability) |
|---|---|---|---|---|
| 1 | 'A faded blue.' | +0.625 | -0.909 | +0.625 × (-0.909) = **-0.568** |
| 2 | 'A faded blue.' | +0.625 | -0.909 | +0.625 × (-0.909) = **-0.568** |
| 3 | 'Behind a curtain of climbing roses.' | -0.375 | -1.491 | -0.375 × (-1.491) = **+0.559** |
| 4 | 'A faded blue.' | +0.625 | -0.909 | +0.625 × (-0.909) = **-0.568** |
| 5 | 'Behind a curtain of climbing roses.' | -0.375 | -1.491 | -0.375 × (-1.491) = **+0.559** |
| 6 | 'Behind a cursies\nfadenth specions,' | -0.375 | -39.179 | -0.375 × (-39.179) = **+14.692** |
| 7 | 'Behind a curtain of climbing roses.' | -0.375 | -1.491 | -0.375 × (-1.491) = **+0.559** |
| 8 | 'Behind a curtain of climbing roses.' | -0.375 | -1.491 | -0.375 × (-1.491) = **+0.559** |

Sum = (-0.568) + (-0.568) + (+0.559) + (-0.568) + (+0.559) + (+14.692) + (+0.559) + (+0.559) = **+15.224**  
Average = +15.224 ÷ 8 = **+1.903**  
Loss = −(average) = −(+1.903) = **-1.903**


**A big lesson about RL:** "Behind a curtain of climbing roses." was *wrong* for the colour question, so RL pushed it down. But it's the *right* answer to "Where is the gate hidden?". The model doesn't know the push was meant for one question only, and with the fine-tuning nudge size, one nudge wiped out the other answer (0.357 → 0.000). A wrong answer here is often a right answer somewhere else.

Real RL protects against this in three ways, and we'll use the first two:

1. **Small nudges:** 10× smaller than fine-tuning (0.0003) or less.
2. **Many questions per round:** if "Where is the gate hidden?" is in the same round, its right tries push `Behind a curtain…` back up, *for that question*. Averaged over many questions, the model learns "which answer for which question", not just "this answer is bad".
3. **"Don't move too far" brakes:** PPO and GRPO cap how much a try's probability may change in one round (**clipping**), and many runs also add a penalty for drifting away from the starting model (a **KL penalty**). Step 7.3 starts without these, and we'll see if we need them.

### 7.3 RL: the real runs

**The settings:** start from the fine-tuned model (`checkpoints/luna/finetuned.pt`), dropout off. Every round: 8 RL questions picked at random, 8 tries each (64 tries), each try at most 60 characters; score 1 or 0; advantage = score − the question's group average; nudge size 0.0003; plus 8 book chunks, as in Step 6. 300 rounds, measured every 50 rounds with the best guess (no marbles).

Two versions of the RL loss, to fix the problem seen in 7.2 (one silly try contributed 14.7 of the 15.2 total):

- **"sum"**: exactly the walkthrough: advantage × (log(probability) of each character, **added up**).
- **"mean"**: advantage × (log(probability) of each character, **averaged**). A 34-character silly try then counts like a 15-character one. GRPO does the same.

**Run "sum"** (real output):

| Round | RL questions (98) | Held-back (49) | Trained questions (196) | Book loss |
|---|---|---|---|---|
| 0 | 52 | 24 | 175 | 1.586 |
| 50 | 63 | 28 | 181 | 1.577 |
| 100 | 70 | 26 | 186 | 1.576 |
| 150 | 70 | 23 | 180 | 1.575 |
| 200 | 70 | 22 | 179 | 1.571 |
| 250 | 71 | 24 | 179 | 1.573 |
| 300 | 72 | 21 | 179 | 1.577 |

**Run "mean"** (real output):

| Round | RL questions (98) | Held-back (49) | Trained questions (196) | Book loss |
|---|---|---|---|---|
| 0 | 52 | 24 | 175 | 1.586 |
| 50 | 59 | 24 | 183 | 1.555 |
| 100 | 59 | 22 | 181 | 1.549 |
| 150 | 62 | 21 | 179 | 1.542 |
| 200 | 66 | 23 | 184 | 1.539 |
| 250 | 69 | 22 | 188 | 1.540 |
| 300 | 68 | 24 | 186 | 1.538 |

**Before → after 300 rounds, with the calculation:**

| | "sum" | "mean" |
|---|---|---|
| RL questions | 72 − 52 = **+20** (52/98 = 53% → 72/98 = 73%) | 68 − 52 = **+16** (53% → 68/98 = 69%) |
| Held-back questions | 21 − 24 = **−3** | 24 − 24 = **0** |
| Trained questions | 179 − 175 = **+4** | 186 − 175 = **+11** |
| Book loss | 1.577 − 1.586 = −0.009 | 1.538 − 1.586 = −0.048 |
| Time for 300 rounds | about 20 min | about 16 min |

**What this shows:**

1. **RL works on the questions it practises.** 52 → 72 (or 68) of 98, *without ever being shown an answer*: only 1s and 0s. 20 more is more than the 15 "fixable" questions counted in 7.2, because as the model improves, questions that never got a right try start getting one.
2. **It didn't help the held-back questions.** 24 → 21 or 24. With 49 questions, a change of ±3 is about one lucky or unlucky question here and there, so: no real change. RL made the model better at *these 98 wordings*, not at "understanding questions" in general. That's the same limit as fine-tuning (6.3): a 58,000-number character model matches letter patterns.
3. **The trained questions got a bit better too** (175 → 179 or 186): RL questions share words with them.
4. **The book didn't suffer.** The book chunks did their job.
5. **"mean" is the steadier choice:** similar gains, a better book loss, and no single silly try can dominate the loss. We'll use it in `step7_rl.py`.

**This is also true of big models:** RL improves what it is scored on, and that only carries over to other questions when the model already "understands" enough to see that they're alike.

#### `step7_rl.py`: the real run

The script uses the "mean" version, nudge size 0.0003, 300 rounds × 8 questions × 8 tries, plus 8 book chunks per round. It takes about 15 minutes and saves `checkpoints/luna/rl.pt`.

**Part 1, before** (real output). The same question as in 7.2, a new set of 8 tries:

```
'What color is the secret gate?'   right answer: 'A faded blue.'
  score 1   advantage 1 − 0.500 = +0.500   'A faded blue.'
  score 0   advantage 0 − 0.500 = -0.500   'Behind a curtain of climbing roses.'
  score 0   advantage 0 − 0.500 = -0.500   'Behind a curtain of climbing roses.'
  score 1   advantage 1 − 0.500 = +0.500   'A faded blue.'
  score 0   advantage 0 − 0.500 = -0.500   'Behind a curtain of climbing roses.'
  score 1   advantage 1 − 0.500 = +0.500   'A faded blue.'
  score 0   advantage 0 − 0.500 = -0.500   'Behind a curtain of climbing roses.'
  score 1   advantage 1 − 0.500 = +0.500   'A faded blue.'
  average = 1 + 0 + 0 + 1 + 0 + 1 + 0 + 1 = 4 ÷ 8 = 0.500
```

This time 4 of 8 were right (in 7.2 it was 3 of 8): the marbles fall differently every time.

**Part 2, RL** (real output):

```
 round    RL qs  held-back  trained  book loss  avg try score   min
     0   52/98      24/49  175/196      1.586                  0.5
    50   57/98      22/49  183/196      1.555           0.32   2.9
   100   57/98      24/49  182/196      1.549           0.38   5.3
   150   59/98      24/49  188/196      1.549           0.41   7.6
   200   65/98      27/49  185/196      1.546           0.42  10.0
   250   67/98      23/49  181/196      1.542           0.41  12.4
   300   72/98      23/49  186/196      1.543           0.41  14.8
```

"avg try score" = the average score of all tries since the last report. For example 0.41 means 41% of the tries written during those 50 rounds were right.

**Before → after, with the calculation:**

| | Before | After | Change |
|---|---|---|---|
| RL questions | 52/98 = 53% | 72/98 = 73% | 72 − 52 = **+20** |
| Held-back questions | 24/49 = 49% | 23/49 = 47% | 23 − 24 = **−1** (noise) |
| Trained questions | 175/196 = 89% | 186/196 = 95% | 186 − 175 = **+11** |
| Book loss | 1.586 | 1.543 | 1.543 − 1.586 = **−0.043** |

**Part 3, what changed on the RL questions:** 21 fixed, 1 broken, so 21 − 1 = +20 (matches the table). Some real examples:

```
fixed   Who is the Guardian?               'A fountain of white marble.'  → 'Celeste, the Guardian of the Magic Garden.'
fixed   What are the Comfort Flowers for?  'They help you be brave.'      → 'They ease any sadness.'
fixed   What are the Courage Roses for?    'They ease any sadness.'       → 'They help you be brave.'
fixed   What opens the secret gate?        'A faded blue.'                → 'A golden key.'
fixed   How do fish swim?                  'new a curtain of climbing roses.' → 'I only know about Luna and the Magic Garden.'
broken  How many squirrels were there?     'Three.'                       → 'Their favorite acorn.'
```

- The **Comfort Flowers / Courage Roses** pair was swapped before RL, and both got fixed: RL taught it which answer goes with which question, from 1s and 0s alone.
- **Not-about-Luna RL questions: 3/8 right before, 7/8 after** (7 − 3 = +4: fish, phone, pyramids, ice). It learned to say "I only know about Luna…" for them. Still wrong: "How do trees grow?".
- The **one broken** question is the "a wrong answer here is a right answer there" effect from 7.2: "Their favorite acorn." was pushed up for the squirrel questions, and it took over "How many squirrels…" too.

**The held-back questions didn't improve** (24 → 23). The fixes are tied to the exact RL wordings. For example, "What are the Comfort Flowers for?" got fixed (RL question), but the held-back "How do Comfort Flowers help?" now answers `The first snow of winter.` This matches the 7.3 experiments: RL sharpens the questions it practises, and this tiny model can't carry that over to new wordings.

### 7.4 Results: pretraining vs fine-tuning vs RL, side by side

[`step7_compare.py`](step7_compare.py) loads the three saved models and asks them all the **same questions**. They are the same machine (same 86-character vocabulary, same 58,134 numbers); only the values of the numbers differ, because each stage nudged them with a different signal.

```bash
uv run character/step7_compare.py       # about 2 minutes
```

| Model | File | Made by | What it learned from |
|---|---|---|---|
| pretrained | `checkpoints/luna/pretrained.pt` | step 5 | the books: "guess the next character", never saw a question |
| fine-tuned | `checkpoints/luna/finetuned.pt` | step 6 | 196 questions **with the right answer shown** (copy it) |
| RL | `checkpoints/luna/rl.pt` | step 7 | 98 questions, **its own tries**, each scored 1 (right) or 0 (wrong) |

#### 1. Right answers (best guess, exact match), real run

| Question set | pretrained | fine-tuned | RL |
|---|---|---|---|
| trained (step 6), 196 | 0/196 = 0% | 175/196 = 89% | 186/196 = 95% |
| RL practice (step 7), 98 | 0/98 = 0% | 52/98 = 53% | 72/98 = 73% |
| held-back (never trained), 49 | 0/49 = 0% | 24/49 = 49% | 23/49 = 47% |
| book loss (Alice, held back; lower = better) | 1.575 | 1.586 | 1.543 |

![The same table as a chart](../assets/stages.png)

Changes, step by step:

| | Pretrained → fine-tuned | Fine-tuned → RL |
|---|---|---|
| trained | 175 − 0 = +175 | 186 − 175 = +11 (not practised in RL, but the same facts in other wordings) |
| RL practice | 52 − 0 = +52 | 72 − 52 = **+20** |
| held-back | 24 − 0 = +24 | 23 − 24 = −1 |
| book loss | 1.586 − 1.575 = +0.011 (forgot a little) | 1.543 − 1.586 = −0.043 (the 8 book chunks per round, 300 rounds) |

#### 2. The 98 RL questions: where each one went

Each question is ✓ or ✗ for the fine-tuned model, then ✓ or ✗ for the RL model, so there are 4 boxes:

| Fine-tuned → RL | Questions |
|---|---|
| ✓ → ✓ stayed right | 51 |
| ✗ → ✓ **fixed** | 21 |
| ✓ → ✗ **broke** | 1 |
| ✗ → ✗ stayed wrong | 25 |
| total | 51 + 21 + 1 + 25 = 98 |

- Right **before** RL = stayed right + broke = 51 + 1 = **52**.
- Right **after** RL = stayed right + fixed = 51 + 21 = **72**.
- Net change = fixed − broke = 21 − 1 = **+20**, the same as 72 − 52.

#### 3. The same questions, three answers

| Question | Set | Right answer | pretrained | fine-tuned | RL |
|---|---|---|---|---|---|
| What color is the secret gate? | RL | A faded blue. | and the Mock Turtle and the to the something to the… ✗ | A faded blue. ✓ | A faded blue. ✓ |
| What do the Comfort Flowers do? | RL | They ease any sadness. | and the Mock Turtle and the to the something… ✗ | They ease any sadness. ✓ | They ease any sadness. ✓ |
| What opens the secret gate? | RL | A golden key. | and the something to the something… ✗ | A faded blue. ✗ | **A golden key. ✓** (fixed) |
| How many squirrels were there? | RL | Three. | and the Mock Turtle to the to the something… ✗ | Three. ✓ | **Their favorite acorn. ✗** (broke) |
| How do trees grow? | RL | I only know about Luna and the Magic Garden. | and the Mock Turtle to the to the somether… ✗ | A Kindness Flower. ✗ | A Kindness Flower. ✗ |
| How do Comfort Flowers help? | held-back | They ease any sadness. | and the something to the something… ✗ | Three. ✗ | The first snow of winter. ✗ |
| How many squirrels were crying? | held-back | Three. | and the something to the something… ✗ | Their favorite acorn. ✗ | Their favorite acorn. ✗ |

**Why the pretrained model babbles:** it never saw `Question: … Answer: …`, so after `Answer: ` it does what it learned: write book-like text (*Alice* has a Mock Turtle). It never writes the blank line that ends an answer, so it stops only at the 80-character limit. **The facts were in the books, but the format wasn't**: fine-tuning taught the format (and which fact goes with which question); RL then sharpened the answers on the questions it practised.

#### 4. One question, character by character: "What color is the secret gate?"

The right answer is `A faded blue.` + the blank line (`\n\n`): 13 + 2 = **15 characters**. For each character, we give the model the question and the right characters before it, and read off the probability it gives the right next character (softmax over the 86 output rows). ✓ = it's the model's top pick, so the best guess writes it.

| # | Char | pretrained probability | log(probability) | fine-tuned probability | log(probability) | RL probability | log(probability) |
|---|---|---|---|---|---|---|---|
| 1 | `A` | 0.0108 ✗ | log(0.0108) = −4.528 | 0.5186 ✓ | log(0.5186) = −0.657 | 0.7544 ✓ | log(0.7544) = −0.282 |
| 2 | space | 0.0240 ✗ | log(0.0240) = −3.730 | 0.9965 ✓ | log(0.9965) = −0.004 | 0.9968 ✓ | log(0.9968) = −0.003 |
| 3 | `f` | 0.0210 ✗ | log(0.0210) = −3.863 | 0.9742 ✓ | log(0.9742) = −0.026 | 0.9798 ✓ | log(0.9798) = −0.020 |
| 4 | `a` | 0.0672 ✗ | log(0.0672) = −2.700 | 0.9290 ✓ | log(0.9290) = −0.074 | 0.9484 ✓ | log(0.9484) = −0.053 |
| 5 | `d` | 0.0053 ✗ | log(0.0053) = −5.240 | 0.9707 ✓ | log(0.9707) = −0.030 | 0.9768 ✓ | log(0.9768) = −0.023 |
| 6 | `e` | 0.4023 ✓ | log(0.4023) = −0.911 | 0.9990 ✓ | log(0.9990) = −0.001 | 0.9972 ✓ | log(0.9972) = −0.003 |
| 7 | `d` | 0.0820 ✗ | log(0.0820) = −2.501 | 0.9994 ✓ | log(0.9994) = −0.001 | 0.9994 ✓ | log(0.9994) = −0.001 |
| 8 | space | 0.8895 ✓ | log(0.8895) = −0.117 | 0.9897 ✓ | log(0.9897) = −0.010 | 0.9948 ✓ | log(0.9948) = −0.005 |
| 9 | `b` | 0.0305 ✗ | log(0.0305) = −3.490 | 0.9946 ✓ | log(0.9946) = −0.005 | 0.9954 ✓ | log(0.9954) = −0.005 |
| 10 | `l` | 0.0158 ✗ | log(0.0158) = −4.148 | 0.9572 ✓ | log(0.9572) = −0.044 | 0.9842 ✓ | log(0.9842) = −0.016 |
| 11 | `u` | 0.0146 ✗ | log(0.0146) = −4.227 | 0.9870 ✓ | log(0.9870) = −0.013 | 0.9933 ✓ | log(0.9933) = −0.007 |
| 12 | `e` | 0.0527 ✗ | log(0.0527) = −2.943 | 0.9984 ✓ | log(0.9984) = −0.002 | 0.9942 ✓ | log(0.9942) = −0.006 |
| 13 | `.` | 0.0165 ✗ | log(0.0165) = −4.104 | 0.9597 ✓ | log(0.9597) = −0.041 | 0.9822 ✓ | log(0.9822) = −0.018 |
| 14 | `\n` | 0.6602 ✓ | log(0.6602) = −0.415 | 0.9990 ✓ | log(0.9990) = −0.001 | 0.9982 ✓ | log(0.9982) = −0.002 |
| 15 | `\n` | 0.8703 ✓ | log(0.8703) = −0.139 | 0.9985 ✓ | log(0.9985) = −0.002 | 0.9982 ✓ | log(0.9982) = −0.002 |

How each model's 15 numbers become one score (the script's sums use the unrounded logs):

| Model | Sum of the 15 log(probability) | ÷ 15 = average log(probability) | e^average = "typical probability per character" | Top pick every time? |
|---|---|---|---|---|
| pretrained | −43.060 | −43.060 ÷ 15 = −2.871 | e^−2.871 = 0.0567 (about 6%) | No. Only 4 of 15 (`e`, the space, both `\n`). |
| fine-tuned | −0.909 | −0.909 ÷ 15 = −0.061 | e^−0.061 = 0.9412 (94%) | yes, 15 of 15 |
| RL | −0.445 | −0.445 ÷ 15 = −0.030 | e^−0.030 = 0.9708 (97%) | yes, 15 of 15 |

What this shows:

- **Pretrained:** d gets 0.0053 (½%): no idea the answer is "A faded blue". Only common book patterns (`e` after `fad`, a space after a word, line breaks) get a decent probability.
- **Fine-tuned:** already right, but the first character is shaky: `A` gets only 0.5186 (52%). With marbles (temperature 1), about 48% of its tries (1 − 0.5186 = 0.4814) start with something else, so they score 0.
- **RL:** the same answer, more certain: `A` 0.5186 → 0.7544 (+0.2358), `l` 0.9572 → 0.9842. That's exactly what RL's nudge does: tries that scored above the group average get their log(probability) pushed up, so the right characters become more likely. **RL changed no words here; it made the right answer more sure.**

#### Chat with the RL model

```bash
uv run character/step6_chat.py --rl                         # the RL model instead of the fine-tuned one
uv run character/step6_chat.py --rl "What opens the secret gate?"
```

Real answers, the same three questions to both:

| Question | fine-tuned (`step6_chat.py`) | RL (`step6_chat.py --rl`) |
|---|---|---|
| How many squirrels were there? | Three. ✓ | Their favorite acorn. ✗ |
| What opens the secret gate? | A faded blue. ✗ | A golden key. ✓ |
| Who is Luna? | A little white rabbit. ✓ | A little white rabbit. ✓ |

#### Why `who is Luna` failed: one missing `?`

Typed into `step6_chat.py --rl` **before** the tidy-up step existed, the questions `what opens the secret gate` and `who is Luna` gave book text ("she had not the time…", "seeds for his family's winter storage."). Here is the RL model's probability for the **first character** of the answer, real numbers:

| Typed | 1st pick | 2nd pick | 3rd pick | Best-guess answer |
|---|---|---|---|---|
| `Who is Luna?` | `A` 0.993 | `I` 0.005 | `P` 0.001 | A little white rabbit. ✓ |
| `Who is Luna` | `s` 0.179 | `I` 0.179 | `A` 0.143 | seeds for his family's winter storage. ✗ |
| `who is Luna` | `s` 0.188 | `I` 0.113 | `“` 0.108 | seeds for his family's winter storage. ✗ |
| `What opens the secret gate?` | `A` 0.934 | `B` 0.036 | `C` 0.012 | A golden key. ✓ |
| `what opens the secret gate` | `s` 0.270 | `“` 0.166 | `L` 0.150 | she had not the time… ✗ |

All four ways of typing one question, both models:

| Typed | fine-tuned | RL |
|---|---|---|
| `what opens the secret gate` | book text ✗ | book text ✗ |
| `What opens the secret gate` | book text ✗ | book text ✗ |
| `what opens the secret gate?` | A little brown bunny. ✗ | A golden key. ✓ |
| `What opens the secret gate?` | A faded blue. ✗ | A golden key. ✓ |

- **The `?` matters most:** 0.993 → 0.179 for the top pick. Without it, the model doesn't recognise a question, so it falls back on what pretraining taught it: book text.
- **The capital matters less, but it matters:** for a character model `w` and `W` are as different as `w` and `z`.
- **The fix is in `chat()`, not in the model:** `tidy()` adds the capital and the `?`, just as it already swapped `’` for `'`. Real LLMs don't need this: they saw so much messy text (lowercase, typos, no `?`) that all these forms mean the same thing to them.

#### And `who is luna`: names need their capitals too

After the `?` fix, `Who is luna?` (small `l`) still answered "A golden key." The 196 training questions always write `Luna`, and for a character model `l` and `L` are different letters, so `luna` is a word it never saw. `tidy()` now puts the capitals back, using a list it builds from the Q&A files (`find_names()` in `step6_chat.py`):

| Rule | Example | Kept? |
|---|---|---|
| a capitalised run of words in the middle of a sentence is a name | `Nana Bunny`, `Magic Garden`, `Fountain of Kindness`, `Mr. Badger` | yes |
| a single capitalised word counts only if it is **never** written in lowercase | `Luna`, `Pip`, `Celeste`, `Hazel` | yes |
| | `Magic`, `Garden` (lowercase in "kindness is magic", "the garden") | no, only as part of `Magic Garden` |
| only whole words are fixed | `who is pip` → `Who is Pip?`, but `pipe` stays `pipe` | |

22 names in all, longest first: `Fountain of Kindness`, `Pool of Reflection`, `Comfort Flowers`, `Kindness Flower`, `Sharing Circle`, `Courage Roses`, `Mrs. Hedgehog`, `Magic Garden`, `Magic Seeds`, `Mr. Badger`, `Mr. Turtle`, `Nana Bunny`, `Guardian`, `Celeste`, `France`, `Hamlet`, `London`, `Python`, `Hazel`, `Luna`, `Pip`, `I`.

Checked on all 343 questions, typed in lowercase without the `?`: `tidy()` gives back the original question for 336 of 343. Of the other 7, 6 end with `.` (like "Tell me who Luna is."), which becomes `?`. The 7th has `Magic Seed`, which only appears as the plural `Magic Seeds` in the files.

#### The three stages, in one table

| | Pretraining (step 5) | Fine-tuning / SFT (step 6) | RL (step 7) |
|---|---|---|---|
| Data | raw books | questions + right answers | questions + a score-checker (answers only for scoring) |
| What the model sees as "right" | the next character of the book | the answer we wrote | its own tries that scored 1 |
| Loss | −log(probability of the next book character) | the same, on the answer characters only | −(advantage × average log(probability) of the try) |
| Learning rate | 0.01 | 0.003 | 0.0003 |
| Result here | writes book-like text, can't answer | 175/196 trained, 24/49 new wordings | 52 → 72 of 98 practised, 23/49 new wordings |
| Real LLMs | trillions of words: knowledge and language | thousands of chats: the assistant format | maths, code, checkable tasks: reasoning gets sharper |

**What we learned:** each stage needs the one before it. Pretraining with no format can't answer; fine-tuning gives the format and most facts; RL, with nobody writing the answers, only 1s and 0s, fixed 21 practised questions (and broke 1). On a model this small, the gains stay on the practised wordings; big LLMs carry them much further, because they understand the meaning of a question, not only its letters.

---

## Cleaning the book: the Gutenberg extra text (done)

The original Project Gutenberg file had extra text that isn't the story:

| Part | Lines in the original file | Characters |
|---|---|---|
| Gutenberg header (title, "START OF" line) | 1–27 | about 800 |
| **The story** | 28–3411 | about 144,600 |
| "END OF" line and the **licence** | 3412–3762 | about 18,500 |

That was 11.8% of the file. The licence is at the **end**, and the validation set is the **last 10%**, so the validation set was almost all licence text: `'of this license and intellectual propert'`. A model trained on the story would have been tested on legal text.

**Fix (done):** lines 1–27 and 3412 to the end were deleted from `data/alice.txt`, so the file now holds only the story (3,384 lines). On purpose, the code doesn't search for the Gutenberg markers: any `.txt` file works.

What changed:

| | Before | After |
|---|---|---|
| Unique characters | 91 | **75** |
| Book length | 163,947 | **144,599** |
| Train / validation | 147,552 / 16,395 | **130,139 / 14,460** |
| Validation starts with | licence text | the trial at the end of the story |

The 16 characters that disappeared appeared only in the licence: `# $ % ' + / 1 2 4 5 6 7 8 9 • ™`. Because IDs are sorted, removing them changed most IDs (for example `A` went from 28 to 14). That's fine now, because nothing has been trained yet. After training, the vocabulary must never change.

---

## Run it

Run everything from the repository folder (`py-tlm/`). `uv sync` once installs PyTorch and the shared `common/` code.

```bash
uv sync                                 # once: PyTorch + common/
uv run character/step2_dataset.py       # steps 1 and 2 on Alice
uv run character/step3_bigram.py        # step 3: train the bigram and let it write
uv run character/step4_attention.py     # step 4: the same, with attention
uv run character/step5_tiny_gpt.py      # step 5: the tiny GPT on Alice + Luna (about 11 minutes), saves checkpoints/luna/pretrained.pt
uv run character/step6_finetune.py      # step 6: fine-tune it on the Luna questions (about 5 minutes), saves checkpoints/luna/finetuned.pt
uv run character/step6_chat.py          # step 6.4: ask the fine-tuned model your own questions
uv run character/step7_rl.py            # step 7: RL on the Luna questions (about 15 minutes), saves checkpoints/luna/rl.pt
uv run character/step7_compare.py       # step 7.4: pretrained vs fine-tuned vs RL on the same questions (about 2 minutes)
uv run character/look_at_vectors.py     # which characters got similar vectors (4.2, a few seconds)
uv run character/step6_chat.py --rl     # chat with the RL model
uv run character/step2_dataset.py data/other_book.txt   # or any .txt file
```

Steps 5 to 7 read a **run** file from `configs/` (default `configs/luna.toml`): which books, which Q&A files, how many characters of context, how many rounds. Another run is one flag:

```bash
uv run character/step5_tiny_gpt.py --config configs/alice.toml        # Alice only (the 57,419-number model above)
uv run character/step5_tiny_gpt.py --config configs/luna-ctx128.toml  # 128 characters of context, for vLLM
```

To train on **your own** text and questions, see "Use your own files" in the [main README](../README.md#use-your-own-files).

### Things to try

- Change `CONTEXT_LENGTH` to 16 and look at part 5: twice as many quiz questions per chunk.
- Change `SEED`: different random chunks in part 6.
- Encode a character that isn't in the book, like `encode("é", char_to_id)`: you get a `KeyError: 'é'`. A character-level vocabulary can only handle characters it has seen.
