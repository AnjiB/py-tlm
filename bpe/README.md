# The BPE model

> **Status: done.** All six steps are done (tokenizer, dataset, pretraining, fine-tuning, RL, comparison) and the RL model is served by vLLM. Next: a same-size test and more text. Every term is in the [Glossary](../GLOSSARY.md).

The [character model](../character/README.md) reads one letter at a time: `b e g i n n i n g` is 9 guesses. Real LLMs read **BPE tokens**, pieces like `begin` + `ning`. This part trains the **same tiny GPT** on BPE pieces and measures what changes.

## The results so far, next to the character model

| | Character model | BPE model |
|---|---:|---:|
| Tokens (vocabulary) | 86 characters | 586 pieces = 86 characters + 500 merges |
| **Parameters** (learned numbers) | **58,134** | **90,634** (1.56×) |
| One chunk of 64 seats covers | 64 characters | about 160 characters |
| Pretraining: validation loss **per character** (fair) | 1.579 | **1.489** |
| Fine-tuning: 196 trained questions right | 175 | **192** |
| Fine-tuning: 49 held-back wordings right | **24** | 21 |
| RL: 98 RL questions right (from) | 72 (52) | **73** (55) |
| RL: 49 held-back wordings right | 23 | **26** |
| RL: 196 trained questions right | 186 | **195** |
| vLLM gives the same answers as our code | 343 / 343 | 343 / 343 |

**Read the pretraining win with care.** The BPE model is better per character, but it is not a like-for-like contest:

1. **It has 32,500 more parameters**, all in the two tables that have one row per token (below).
2. **It sees further back**: 64 pieces are about 160 characters; the character model sees 64.

So the 1.489 against 1.579 is "BPE, with a bigger vocabulary table and a longer reach", not "BPE alone". A stricter test would give the character model the same number of parameters and the same reach in characters; that is on the list at the end.

### Where the extra parameters are

Only the way in (piece → vector) and the way out (vector → a logit (score) for every piece) depend on the vocabulary. Everything in between works on vectors of 32 numbers and doesn't change:

| Part | Character model | BPE model |
|---|---:|---:|
| token embeddings: one vector of 32 numbers per token | 86 × 32 = 2,752 | 586 × 32 = 18,752 |
| Output layer: one row per token, each with 32 weights + 1 bonus | 86 × 33 = 2,838 | 586 × 33 = 19,338 |
| Position embeddings, heads, thinking layers, layer norms | 52,544 | 52,544 |
| **Total** | **58,134** | **90,634** |

**An output row**, in plain words: after the blocks, every seat has a final vector of 32 numbers, and each row of the output layer scores it for its own piece: `logit = vector[1] × weight[1] + … + vector[32] × weight[32] + bonus`. The 32 weights say how much the row cares about each number on the vector; the bonus is a head start, the same for every vector, for how common the piece is. Softmax turns the 586 logits into probabilities (chances). Every piece needs its own output row, so the table grows with the vocabulary. (In PyTorch: `nn.Linear(32, 586)`; the bonus is called the bias.)

(A bigram for BPE would be a 586 × 586 grid: 343,396 logits, almost 4 times this whole model, and it would still see only the last piece.)

## Run it

```bash
uv run bpe/step1_bpe_tokenizer.py     # learn the tokenizer (11 s) → checkpoints/luna-bpe/bpe.json
uv run bpe/step2_dataset.py           # the books as pieces, and the model's size
uv run bpe/step3_pretrain.py          # pretrain (about 12 min)
uv run bpe/step4_finetune.py          # fine-tune (about 5 min)
uv run bpe/step5_rl.py                # RL (about 5 min)
uv run --with matplotlib bpe/step6_compare.py --chart assets/character-vs-bpe.png   # both models, every stage
```

The run is `configs/luna-bpe.toml`: the same books and questions as `configs/luna.toml`, plus `merges = 500`. Serving: [vLLM](../vllm/README.md), with the `tinygpt-bpe` service on port 8011.

## Step 1: the tokenizer

[`step1_bpe_tokenizer.py`](step1_bpe_tokenizer.py), shared code in [`common/bpe.py`](../common/bpe.py).

1. **Cut the text into chunks**: a word with the space in front of it, a run of punctuation, or a run of spaces / new lines. Pieces never cross a chunk:

   ```
   'Alice was beginning to get very tired'  →  Alice | ␣was | ␣beginning | ␣to | ␣get | ␣very | ␣tired
   ```
2. **Start with single characters**: every chunk is split into its characters. The starting vocabulary is every character of every file (86), so nothing is ever unknown.
3. **Count every pair of neighbours**, over the whole training text. Real counts, first round (42,436 chunks, 4,108 different):

   | Pair | Count |
   |---|---:|
   | `␣` + `t` | **4,233** |
   | `h` + `e` | 4,201 |
   | `t` + `h` | 3,626 |
   | `␣` + `a` | 2,896 |
   | `␣` + `s` | 2,489 |

4. **Glue the most common pair** into one new piece, everywhere: merge 1 is `␣t`, so `␣the` becomes `␣t h e`.
5. **Repeat.** Merge 2 is `he` (4,201), merge 6 is `␣t` + `he` = `␣the`, merge 15 is `in` + `g` = `ing`. (`t` + `h` never wins on its own: after merge 1, the `t` at the start of most words already belongs to `␣t`.)

The merges are learned from **training text only** (the first 90% of Alice, all of Luna, the training questions). The held-back Alice text and the held-back and RL questions stay unseen.

**How many merges?** Real counts on the training text:

| Merges | Vocabulary | Book (pieces) | Characters per piece |
|---:|---:|---:|---:|
| 0 | 86 | 155,786 | 1.00 |
| 250 | 336 | 72,999 | 155,786 ÷ 72,999 = 2.13 |
| **500** | **586** | **61,816** | 155,786 ÷ 61,816 = **2.52** |
| 1,000 | 1,086 | 52,518 | 2.97 |
| 2,000 | 2,086 | 45,792 | 3.40 |

Each doubling helps less, and every piece costs 65 parameters (a token embedding of 32 and an output row of 33) and needs text to learn from. We use 500.

**Nothing is lost**: every file turns into pieces and back into exactly the same text. Examples: `Who is Luna?` → `␣Who | ␣is | ␣Luna | ?`; `beginning` (first word, no space) → `b | e | g | in | ning`.

## Step 2: the books as pieces

[`step2_dataset.py`](step2_dataset.py).

| | Characters | Pieces | Characters per piece |
|---|---:|---:|---:|
| Training | 155,786 | 61,816 | 2.52 |
| Validation (last 10% of Alice) | 14,460 | 5,931 | 2.44 |

The 90 / 10 line is drawn on the **text**, then each part is turned into pieces, so the validation text is exactly the text the tokenizer never saw.

**Rare pieces get little practice**: 51 pieces appear only 1–9 times in the training text, and 7 never appear in the books. Five of those are stepping stones (`lice`, `ryph`, `este`, `uche`, `ormouse`), learned on the way to `Alice`, `␣Gryphon`, `␣Celeste`, `␣Duchess`, `␣Dormouse`; the other two, `Question` and `Answer`, appear only in the questions.

## Step 3: pretraining, and the fair comparison

[`step3_pretrain.py`](step3_pretrain.py). Everything as the character model's step 5 (4 blocks, 4 heads, vectors of 32, dropout 0.1, 20,000 rounds of 32 chunks, learning rate 0.01, 64 seats).

**The fair number is the loss per character.** A piece is harder to guess than one character, so its loss is higher even for a better model. Spread over the characters it covers:

```
loss per character = loss per piece × pieces ÷ characters
                   = loss per piece × 5,931 ÷ 14,460 = loss per piece × 0.4102
```

| Round | Validation loss per piece | Per character |
|---:|---:|---:|
| 0 | 6.552 | 6.552 × 0.4102 = 2.687 |
| 2,000 | 3.765 | 3.765 × 0.4102 = 1.544 |
| 10,000 | 3.624 | 3.624 × 0.4102 = 1.487 |
| 20,000 | 3.631 | 3.631 × 0.4102 = **1.489** |

The character model, measured the same way on the same text: **1.579**. (Remember the two caveats above: more parameters, longer reach.)

The gap between training and validation loss grew to 0.92 per piece: with 586 pieces and only 61,816 pieces of training text, the model starts to memorise. More text would help BPE most.

Next-piece guesses after training: `said the Mock` → `␣Turtle` 99%; `Nana` → `␣Bunny` 99%; ` said the` → `␣Mock` 14%, `␣Hatter` 8%, `␣Queen` 8%.

## Step 4: fine-tuning

[`step4_finetune.py`](step4_finetune.py). The same recipe as the character model's step 6 (answer-only loss, a little book text every round, dropout off, learning rate 0.003, 6,000 rounds).

**One BPE detail: the space after `Answer:`.** In the training text, it belongs to the answer's first piece:

```
Question | : | ␣Who | ␣is | ␣Luna | ? | ⏎ | Answer | : | [␣A] [␣little] [␣wh] [ite] [␣r] [abbit] [.] [⏎⏎]
```

(the answer pieces, the only ones in the loss, in brackets: 2,348 of 5,393). So the prompt ends at `Answer:` without the space, and the model writes `␣A` itself. A prompt ending in a lone space would show the model a piece it never saw there.

| Round | Answer loss | Held-back | Book loss (per piece) | Right (trained) | Right (held-back) |
|---:|---:|---:|---:|---:|---:|
| 0 | 4.134 | 4.110 | 3.638 | 0/196 | 0/49 |
| 2,000 | 0.117 | 0.322 | 4.078 | 190/196 | 21/49 |
| 6,000 | 0.102 | 0.345 | 4.280 | **192/196** | **21/49** |

It learns the trained answers better than the character model (192 against 175), but not new wordings (21 against 24): it even gets `Who is Luna?` wrong ("Celeste, the Guardian of the Magic Garden."). The book loss rises from 3.638 to 4.280: it forgets more of the book than the character model did.

## Step 5: RL

[`step5_rl.py`](step5_rl.py). The same recipe as the character model's step 7: 300 rounds; each round 8 RL questions × 8 tries by pulling marbles, a score of 1 (exactly right) or 0, advantage = score − the group's average, learning rate 0.0003, plus 8 book chunks. A try is up to 25 pieces (about 60 characters); it is right if it reaches the blank line and the text before it is exactly the right answer.

**A very sure model gives RL little to learn from.** Before RL, for `What color is the secret gate?`, 7 of 8 tries were the same wrong answer:

```
score 0 ×8   (7 × "Behind a curtain of climbing roses.", 1 × garbled)
average = 0 ÷ 8 = 0, so every advantage = 0 − 0 = 0: no nudge from this question this round
```

Only questions whose tries disagree (some 1, some 0) teach anything. There were enough of them:

| Round | RL questions | Held-back | Trained | Book loss | Average try score |
|---:|---:|---:|---:|---:|---:|
| 0 | 55/98 | 21/49 | 192/196 | 4.280 | |
| 50 | 65/98 | 27/49 | 195/196 | 4.247 | 0.49 |
| 150 | 66/98 | 22/49 | 195/196 | 4.225 | 0.57 |
| 200 | 69/98 | 29/49 | 195/196 | 4.222 | 0.59 |
| 300 | **73/98** | **26/49** | **195/196** | 4.225 | 0.63 |

18 RL questions fixed, none broken, among them `What color is the secret gate?` → `A faded blue.` and `What opens the secret gate?` → `A golden key.` Unlike the character model (24 → 23), the held-back questions, never used in RL, also went up: 21 → 26. The one trained question it still misses is `Who is Luna?` (it says `Her grandmother, Nana Bunny.`).

## Step 6: the comparison, stage by stage

[`step6_compare.py`](step6_compare.py) measures both models again, from their saved checkpoints, at every stage (best guess, exact match):

![Character model vs BPE model: right answers after each stage](../assets/character-vs-bpe.png)

| Stage | Model | Trained (196) | RL (98) | Held-back (49) | Book loss per character |
|---|---|---:|---:|---:|---:|
| Pretrained | character | 0 | 0 | 0 | 1.579 |
| | BPE | 0 | 0 | 0 | **1.489** |
| Fine-tuned | character | 175 | 52 | **24** | **1.591** |
| | BPE | **192** | **55** | 21 | 1.752 |
| RL | character | 186 | 72 | 23 | **1.548** |
| | BPE | **195** | **73** | **26** | 1.730 |

What it shows:

1. **BPE ends ahead on all three question sets**, by a little on the RL questions (73 against 72) and more on the trained (195 against 186) and held-back ones (26 against 23).
2. **BPE learns the trained answers faster**: a training answer is on average 11.0 pieces instead of 26.9 characters, so there are fewer guesses to get right.
3. **BPE forgets more of the book.** Its book loss per character goes from 1.489 to 1.752 in fine-tuning, while the character model's barely moves (1.579 → 1.591). From 61,816 pieces of book, the 586-piece model has less to hold on to, and fine-tuning pulls it toward the questions.
4. **The parameter caveat still holds** (90,634 against 58,134, and about 160 characters of reach against 64), and 49 held-back questions is a small test: 26 against 23 is 3 questions.

## Serving with vLLM

The RL model (or the fine-tuned one), with the same exact rewrite as GPT-2 ([vllm/README.md](../vllm/README.md)), with a real BPE `tokenizer.json`: our 586 pieces, our 500 merges in their learned order, and our chunk rule as the pre-tokenizer. The export checks it with the `tokenizers` version inside the vLLM image (0.23.3): on all five files, the same IDs as ours and the same text back.

```bash
uv run --with safetensors --with numpy --with "tokenizers==0.23.3" vllm/export_hf.py --config configs/luna-bpe.toml
docker compose -f vllm/compose.yaml --profile bpe up -d --build tinygpt-bpe      # port 8011
uv run --with openai vllm/client.py --url http://localhost:8011/v1 "Where is Luna's burrow?"
```

On all 343 questions, vLLM writes exactly the same answers as our own code. Answers start with the space of their first piece (`␣Luna's grandmother.`); `client.py` strips it.

## Still to do

- **A stricter comparison**: a character model with the same number of parameters and the same reach in characters.
- **More text**: add *Shakespeare* (1.1 million characters) and train both models again; BPE should gain the most.
