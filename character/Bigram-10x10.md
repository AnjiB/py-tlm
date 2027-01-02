# The bigram model at 10 × 10: every step, every calculation

> A supplement to [the character model guide](README.md), Step 3. Every term is in the [Glossary](../GLOSSARY.md).

Step 3's bigram model has a 75 × 75 table: too big to see. Here is the **same model, shrunk to 10 letters (`a` to `j`)**, so every number fits on screen. Everything below is a **real number** from PyTorch, made with the same code as [`step3_bigram.py`](step3_bigram.py): `torch.manual_seed(42)`, `nn.Embedding(10, 10)`, `F.cross_entropy`, and `torch.optim.AdamW(lr=0.01)`.

| Step | What happens | Result |
|---|---|---|
| 1 | A 10 × 10 grid of random logits (scores) | random: means nothing yet |
| 2 | A 31-letter text → 30 questions and answers | the target: what row `a` *should* say |
| 3 | Softmax: row `a`'s logits → probabilities (chances) | d gets 0.5% (target: 50%) |
| 4 | The loss: −log(probability of the right answer), averaged | 3.125 (best possible: 1.033) |
| 5 | One nudge: direction for every cell, AdamW moves it | loss 3.125 → 3.1096 |
| 6 | 5,000 nudges | row `a`: d 49.9%, b 33.3%, c 16.7%; loss 1.0348 |
| 7 | The whole grid after training vs. plain counting | the same numbers |


## Step 1: Lay out the grid with random numbers

- 10 letters, so 10 rows × 10 columns = 100 cells.
- **Row** = the letter you just read. **Column** = a letter that might come next.
- **Cell** = a **logit** (score) for "this column comes next after this row". Higher means "more likely", but it's not a percentage yet.
- Before training, every cell is a random number (`torch.randn`, a bell curve around 0). They mean nothing yet.

| this letter ↓ / next letter → | a | b | c | d | e | f | g | h | i | j |
|---|---|---|---|---|---|---|---|---|---|---|
| **a** (row 0) | 1.93 | 1.49 | 0.90 | -2.11 | 0.68 | -1.23 | -0.04 | -1.60 | -0.75 | 1.65 |
| **b** (row 1) | -0.39 | -1.40 | -0.73 | -0.56 | -0.77 | 0.76 | 1.64 | -0.16 | -0.50 | 0.44 |
| **c** (row 2) | -0.76 | 1.08 | 0.80 | 1.68 | 1.28 | 1.30 | 0.61 | 1.33 | -0.23 | 0.04 |
| **d** (row 3) | -0.25 | 0.86 | -1.38 | -0.87 | -0.22 | 1.72 | 0.32 | -0.42 | 0.31 | -0.77 |
| **e** (row 4) | -1.56 | 1.00 | -0.88 | -0.60 | -1.27 | 2.12 | -1.23 | -0.49 | -0.91 | -0.66 |
| **f** (row 5) | 0.08 | 0.53 | -0.49 | 1.19 | -0.81 | -0.74 | -1.40 | 0.04 | -0.06 | 0.68 |
| **g** (row 6) | -0.10 | 1.84 | -1.18 | 1.38 | 1.45 | 0.86 | 2.22 | 0.52 | 0.35 | -0.20 |
| **h** (row 7) | -1.05 | 1.28 | -0.17 | 0.52 | 0.06 | 0.43 | 0.58 | -0.64 | -2.21 | -0.75 |
| **i** (row 8) | 0.01 | -0.34 | -1.34 | -0.59 | 0.64 | 0.58 | 1.07 | -0.45 | -0.68 | 0.57 |
| **j** (row 9) | 0.19 | -0.36 | 0.26 | 1.27 | -0.00 | -0.30 | -0.99 | 0.12 | 0.35 | 0.62 |

How to read one cell: row **a**, column **b** = 1.49 is the logit for "after `a` comes `b`". Row **a**, column **d** = −2.11 is the logit for "after `a` comes `d`". Right now `ab` has a higher logit than `ad`, but only by chance: nothing has been learned.

## Do we need questions and answers to get probabilities?

Two different things:

1. **Turning logits into probabilities** (softmax) needs no questions: it works on any row of logits, even random ones. But from random logits you get random probabilities, which are meaningless.
2. **Making the probabilities *right*** needs questions and answers from real text. Training compares the probabilities with the real answers and nudges the logits.

## Step 2: The text, and its questions and answers

A made-up text that only uses `a`–`j` (some words glued together, no spaces): `badcabfacebeadjabbedhighheadegg`, 31 letters. IDs are the position in `abcdefghij` (a = 0 … j = 9):

```
text: b a d c a b f a c e b e a d j a b b e d h i g h h e a d e g g
IDs:  1 0 3 2 0 1 5 0 2 4 1 4 0 3 9 0 1 1 4 3 7 8 6 7 7 4 0 3 4 6 6
```

Every letter is a question, "what comes next?", and the next letter is its answer. 31 letters give 31 − 1 = **30 questions** (the last `g` has no next letter):

| # | Question: after | Answer: comes |
|---|---|---|
| 1 | b | a |
| 2 | a | d |
| 3 | d | c |
| 4 | c | a |
| 5 | a | b |
| 6 | b | f |
| 7 | f | a |
| 8 | a | c |
| 9 | c | e |
| 10 | e | b |
| 11 | b | e |
| 12 | e | a |
| 13 | a | d |
| 14 | d | j |
| 15 | j | a |
| 16 | a | b |
| 17 | b | b |
| 18 | b | e |
| 19 | e | d |
| 20 | d | h |
| 21 | h | i |
| 22 | i | g |
| 23 | g | h |
| 24 | h | h |
| 25 | h | e |
| 26 | e | a |
| 27 | a | d |
| 28 | d | e |
| 29 | e | g |
| 30 | g | g |

**The questions that start with `a`** (row `a` of the grid): numbers 2, 5, 8, 13, 16 and 27. Their answers are d, b, c, d, b, d. So after `a`: `d` 3 times, `b` 2 times, `c` 1 time, out of 6. If training works, row `a` should end up close to d = 3 ÷ 6 = 50%, b = 2 ÷ 6 = 33%, c = 1 ÷ 6 = 17%, and everything else near 0%.

## Step 3: Softmax on row `a`: 10 random logits → 10 probabilities

Two moves (more in [the character model guide](README.md), Step 7, "A reminder: softmax and log"):

1. **Make every logit positive:** e^logit (e = 2.718). A negative logit gives a small positive number, a big logit a big one.
2. **Divide each by the total**, so the 10 probabilities add up to 100%.

(The grid in step 1 shows 2 decimals; here are the same numbers with 4.)

| Next letter | Logit (row `a`) | 1. e^logit | 2. ÷ total = probability | Target (step 2) |
|---|---|---|---|---|
| a | 1.9269 | e^1.9269 = 6.8683 | 6.8683 ÷ 22.9687 = **0.2990** (29.9%) | 0% |
| b | 1.4873 | e^1.4873 = 4.4251 | 4.4251 ÷ 22.9687 = **0.1927** (19.3%) | 33% |
| c | 0.9007 | e^0.9007 = 2.4614 | 2.4614 ÷ 22.9687 = **0.1072** (10.7%) | 17% |
| d | −2.1055 | e^−2.1055 = 0.1218 | 0.1218 ÷ 22.9687 = **0.0053** (0.5%) | 50% |
| e | 0.6784 | e^0.6784 = 1.9708 | 1.9708 ÷ 22.9687 = **0.0858** (8.6%) | 0% |
| f | −1.2345 | e^−1.2345 = 0.2910 | 0.2910 ÷ 22.9687 = **0.0127** (1.3%) | 0% |
| g | −0.0431 | e^−0.0431 = 0.9578 | 0.9578 ÷ 22.9687 = **0.0417** (4.2%) | 0% |
| h | −1.6047 | e^−1.6047 = 0.2010 | 0.2010 ÷ 22.9687 = **0.0087** (0.9%) | 0% |
| i | −0.7521 | e^−0.7521 = 0.4714 | 0.4714 ÷ 22.9687 = **0.0205** (2.1%) | 0% |
| j | 1.6487 | e^1.6487 = 5.2003 | 5.2003 ÷ 22.9687 = **0.2264** (22.6%) | 0% |

Total = 6.8683 + 4.4251 + 2.4614 + 0.1218 + 1.9708 + 0.2910 + 0.9578 + 0.2010 + 0.4714 + 5.2003 = **22.9687**. The 10 probabilities add up to 1.0000 (100%).

### Is 22.9687 the row total?

**Yes. It is the row total of the e^logit numbers**, not of the raw logits. The raw logits add up to 1.9269 + 1.4873 + 0.9007 − 2.1055 + 0.6784 − 1.2345 − 0.0431 − 1.6047 − 0.7521 + 1.6487 = 0.9021, but those can't be used: some are negative, and a probability can't be. **Every row has its own total**, because every row answers its own question ("after `a`…", "after `b`…"), and each row's probabilities add up to 100% on their own.

### Does softmax flip the order?

**No. Softmax keeps the order: high logit → high probability, low logit → low probability.** It doesn't flip anything. Row `a` sorted by logit: a 1.9269 → 29.9%, j 1.6487 → 22.6%, b 1.4873 → 19.3%, c 0.9007 → 10.7%, e 0.6784 → 8.6%, g −0.0431 → 4.2%, i −0.7521 → 2.1%, f −1.2345 → 1.3%, h −1.6047 → 0.9%, d −2.1055 → 0.5%. Both go down together. Softmax only changes the *format* (logits → percentages). The "opposite" below is between the random probabilities and the text, and it's training's job to fix it.

### How wrong it is

The random row says "after `a` comes `a`" (29.9%) or `j` (22.6%), which never happens in the text. The real favourite, `d` (50% in the text), gets only 0.5%. Training has to fix that.

## Step 4: The loss: how surprised is the model by the right answer?

For each question: look up the probability the model gave the **right answer**, and take **−log(probability)**. That's the question's loss, the "surprise":

| Probability given to the right answer | 1 (sure, and right) | 0.5 | 0.1 | 0.01 |
|---|---|---|---|---|
| −log(probability) | 0 (no surprise) | 0.693 | 2.303 | 4.605 (very surprised) |

### The 6 "after `a`" questions

The probabilities come from the step 3 table:

| # | After | Right answer | Probability it gave that answer (step 3) | Loss = −log(probability) |
|---|---|---|---|---|
| 2 | a | d | 0.0053 | −log(0.0053) = **5.240** |
| 5 | a | b | 0.1927 | −log(0.1927) = **1.647** |
| 8 | a | c | 0.1072 | −log(0.1072) = **2.233** |
| 13 | a | d | 0.0053 | −log(0.0053) = **5.240** |
| 16 | a | b | 0.1927 | −log(0.1927) = **1.647** |
| 27 | a | d | 0.0053 | −log(0.0053) = **5.240** |

Sum = 5.240 + 1.647 + 2.233 + 5.240 + 1.647 + 5.240 = 21.246. Average = 21.246 ÷ 6 = **3.541**.

The three `d` questions hurt most (5.240 each): `d` is the most common answer, and the random row gave it only 0.5%.

### All 30 questions

Each row of the grid gives its own probabilities, the same way step 3 did for row `a`:

| # | After | Right answer | Probability | Loss |
|---|---|---|---|---|
| 1 | b | a | 0.0529 | −log(0.0529) = 2.939 |
| 2 | a | d | 0.0053 | −log(0.0053) = 5.240 |
| 3 | d | c | 0.0179 | −log(0.0179) = 4.026 |
| 4 | c | a | 0.0182 | −log(0.0182) = 4.006 |
| 5 | a | b | 0.1927 | −log(0.1927) = 1.647 |
| 6 | b | f | 0.1680 | −log(0.1680) = 1.784 |
| 7 | f | a | 0.0917 | −log(0.0917) = 2.389 |
| 8 | a | c | 0.1072 | −log(0.1072) = 2.233 |
| 9 | c | e | 0.1397 | −log(0.1397) = 1.969 |
| 10 | e | b | 0.1888 | −log(0.1888) = 1.667 |
| 11 | b | e | 0.0363 | −log(0.0363) = 3.315 |
| 12 | e | a | 0.0147 | −log(0.0147) = 4.220 |
| 13 | a | d | 0.0053 | −log(0.0053) = 5.240 |
| 14 | d | j | 0.0329 | −log(0.0329) = 3.416 |
| 15 | j | a | 0.0908 | −log(0.0908) = 2.400 |
| 16 | a | b | 0.1927 | −log(0.1927) = 1.647 |
| 17 | b | b | 0.0193 | −log(0.0193) = 3.950 |
| 18 | b | e | 0.0363 | −log(0.0363) = 3.315 |
| 19 | e | d | 0.0382 | −log(0.0382) = 3.264 |
| 20 | d | h | 0.0466 | −log(0.0466) = 3.066 |
| 21 | h | i | 0.0092 | −log(0.0092) = 4.687 |
| 22 | i | g | 0.2410 | −log(0.2410) = 1.423 |
| 23 | g | h | 0.0540 | −log(0.0540) = 2.918 |
| 24 | h | h | 0.0441 | −log(0.0441) = 3.122 |
| 25 | h | e | 0.0886 | −log(0.0886) = 2.424 |
| 26 | e | a | 0.0147 | −log(0.0147) = 4.220 |
| 27 | a | d | 0.0053 | −log(0.0053) = 5.240 |
| 28 | d | e | 0.0570 | −log(0.0570) = 2.864 |
| 29 | e | g | 0.0203 | −log(0.0203) = 3.898 |
| 30 | g | g | 0.2942 | −log(0.2942) = 1.224 |

Sum of all 30 = **93.751**. Average = 93.751 ÷ 30 = **3.125**. That's the loss: one number for how wrong the whole table is. `F.cross_entropy(table(x), y)` gives exactly 3.125.

### Two numbers to compare with
- Fair guessing (every letter 1 in 10): −log(0.1) = **2.303**. The random table is worse than that.
- The best possible for row `a`: the text's own shares (d 50%, b 33%, c 17%) give (3 × −log(0.5) + 2 × −log(0.333) + 1 × −log(0.167)) ÷ 6 = (3 × 0.693 + 2 × 1.099 + 1 × 1.792) ÷ 6 = (2.079 + 2.197 + 1.792) ÷ 6 = 6.068 ÷ 6 = **1.011**. It can't reach 0: even a perfect model can't know for sure whether `d`, `b` or `c` comes next.

Training's job: bring 3.125 down, as close as possible to that best.

### The same idea as a betting game (row `a` only)

After each `a`, the model spreads 100% across the 10 letters; then the real answer is revealed, and the loss is −log(what it bet on that answer). The 6 answers after `a` are d, b, c, d, b, d.

| Bet | d | b | c | Losses for d, b, c, d, b, d | Average |
|---|---|---|---|---|---|
| Random table (now) | 0.0053 | 0.1927 | 0.1072 | 5.240, 1.647, 2.233, 5.240, 1.647, 5.240 | 21.246 ÷ 6 = **3.541** |
| Fair: 10% on each letter | 0.1 | 0.1 | 0.1 | 2.303 × 6 | 13.816 ÷ 6 = **2.303** |
| All-in on d (90 / 5 / 5) | 0.90 | 0.05 | 0.05 | 0.105, 2.996, 2.996, 0.105, 2.996, 0.105 | 9.303 ÷ 6 = **1.551** |
| **The text's own shares (50 / 33 / 17)** | 0.500 | 0.333 | 0.167 | 0.693, 1.099, 1.792, 0.693, 1.099, 0.693 | 6.068 ÷ 6 = **1.011** |

### Where the bet numbers come from

each bet is one fixed split of the 100% for "after `a`". For the text's own shares, it's the count from step 2 divided by 6: d 3 ÷ 6 = 0.500, b 2 ÷ 6 = 0.333, c 1 ÷ 6 = 0.167, all others 0 (total 1.000). For each question we read off what was bet on the letter that turned out to be the answer. Question 2 (answer `d`) reads 0.500, question 5 (answer `b`) reads 0.333, question 8 (answer `c`) reads 0.167, and so on. The random table's split comes from step 3 (d 0.0053, b 0.1927, c 0.1072).

- **The text's own shares give the lowest loss.** No other split of the 100% does better; that's what training aims for.
- **Going all-in on the favourite is worse** (1.551): it wins small when the answer is `d`, but loses big the 3 times it isn't.
- **It can't reach 0:** that would need a 100% bet on the right answer every time, and after `a` the answer varies.

## Step 5: One nudge: which way does each cell of row `a` move?

### 5a. The direction (the gradient), for each cell

`loss.backward()` works it out. For this table there's a simple rule, and it gives exactly the same numbers as PyTorch:

**direction = (probability now − target share) × (questions about `a` ÷ all questions)**

The second part is 6 ÷ 30 = 0.2 here: row `a` is used by 6 of the 30 questions.

| Next letter | Probability now (step 3) | Target share (step 2) | Direction = (probability − target) × 0.2 | Meaning |
|---|---|---|---|---|
| a | 0.2990 | 0 | (0.2990 − 0) × 0.2 = **+0.0598** | too high → push logit **down** |
| b | 0.1927 | 2 ÷ 6 = 0.3333 | (0.1927 − 0.3333) × 0.2 = **−0.0281** | too low → push **up** |
| c | 0.1072 | 1 ÷ 6 = 0.1667 | (0.1072 − 0.1667) × 0.2 = **−0.0119** | too low → push **up** |
| d | 0.0053 | 3 ÷ 6 = 0.5000 | (0.0053 − 0.5000) × 0.2 = **−0.0989** | far too low → push **up** (hardest) |
| e | 0.0858 | 0 | (0.0858 − 0) × 0.2 = **+0.0172** | too high → down |
| f | 0.0127 | 0 | (0.0127 − 0) × 0.2 = **+0.0025** | a little too high → down |
| g | 0.0417 | 0 | (0.0417 − 0) × 0.2 = **+0.0083** | too high → down |
| h | 0.0087 | 0 | (0.0087 − 0) × 0.2 = **+0.0017** | a little too high → down |
| i | 0.0205 | 0 | (0.0205 − 0) × 0.2 = **+0.0041** | too high → down |
| j | 0.2264 | 0 | (0.2264 − 0) × 0.2 = **+0.0453** | too high → down |

- **Plus** = this logit makes the loss go up, so move it **down**. **Minus** = move it **up**.
- The bigger the gap between "probability now" and "target", the bigger the direction number.
- Letters that never come after `a` (target 0) are all pushed down; `b`, `c`, `d` are pushed up.

### 5b. The step (`optimizer.step()`)

Step 3 uses the AdamW optimizer with nudge size 0.01. On its *first* nudge, AdamW moves every cell by the nudge size (0.01) against its direction, whatever the size of the direction. (It also shrinks every logit a tiny bit, by 0.01 × 0.01 × logit: that's the "W", weight decay.)

| Next letter | Logit before | Direction | Move | Logit after | Probability before | Probability after |
|---|---|---|---|---|---|---|
| a | 1.9269 | +0.0598 | −0.0100 − 0.0001 × 1.9269 = −0.0102 | 1.9167 | 29.90% | 29.72% |
| b | 1.4873 | −0.0281 | +0.0100 − 0.0001 × 1.4873 = +0.0099 | 1.4971 | 19.27% | 19.53% |
| c | 0.9007 | −0.0119 | +0.0100 − 0.0001 × 0.9007 = +0.0099 | 0.9106 | 10.72% | 10.87% |
| d | −2.1055 | −0.0989 | +0.0100 − 0.0001 × (−2.1055) = +0.0102 | −2.0953 | 0.53% | 0.54% |
| e | 0.6784 | +0.0172 | −0.0100 − 0.0001 × 0.6784 = −0.0101 | 0.6684 | 8.58% | 8.53% |
| f | −1.2345 | +0.0025 | −0.0100 − 0.0001 × (−1.2345) = −0.0099 | −1.2444 | 1.27% | 1.26% |
| g | −0.0431 | +0.0083 | −0.0100 − 0.0001 × (−0.0431) = −0.0100 | −0.0531 | 4.17% | 4.15% |
| h | −1.6047 | +0.0017 | −0.0100 − 0.0001 × (−1.6047) = −0.0098 | −1.6145 | 0.87% | 0.87% |
| i | −0.7521 | +0.0041 | −0.0100 − 0.0001 × (−0.7521) = −0.0099 | −0.7621 | 2.05% | 2.04% |
| j | 1.6487 | +0.0453 | −0.0100 − 0.0001 × 1.6487 = −0.0102 | 1.6386 | 22.64% | 22.50% |

### One move, explained: cell (a, d), +0.0100 − 0.0001 × (−2.1055) = +0.0102

Two parts added together:

1. **The nudge, +0.0100.** The direction is −0.0989 (minus = push up). On its first step, AdamW divides the direction by its own size, −0.0989 ÷ 0.0989 = −1, so only the sign is left. Move = −(nudge size 0.01) × (−1) = +0.0100. (On later steps Adam divides by an average of past directions, so moves are no longer exactly 0.01.)
2. **Weight decay, −0.0001 × logit.** AdamW also pulls every logit a tiny bit toward 0 each step (the "W" in AdamW), so logits don't grow too large. Amount = nudge size × decay × logit = 0.01 × 0.01 × logit = 0.0001 × logit (decay 0.01 is PyTorch's default for AdamW). For `d`: −0.0001 × (−2.1055) = +0.00021. Pulling a *negative* logit toward 0 moves it up.

Together: 0.0100 + 0.00021 = 0.01021 ≈ +0.0102, so the logit goes −2.1055 + 0.0102 = −2.0953. For cell (a, a), with positive logit 1.9269 and direction + (push down): −0.0100 − 0.0001 × 1.9269 = −0.0100 − 0.00019 = −0.0102, so 1.9269 → 1.9167.

### The complete AdamW step, cell (a, a)

(PyTorch's real settings: `lr` 0.01, `weight_decay` 0.01, β1 0.9, β2 0.999, `eps` 0.00000001; logit w = 1.926915, direction g = +0.059806). AdamW keeps two memories per cell, both starting at 0: **m**, a running average of the directions, and **v**, a running average of the directions squared (their usual size). Step number t = 1:

| # | What | Formula | Calculation | Result |
|---|---|---|---|---|
| 1 | weight decay | w − lr × wd × w | 1.926915 − 0.01 × 0.01 × 1.926915 = 1.926915 − 0.000193 | 1.926722 |
| 2 | direction memory | m = β1 × m + (1 − β1) × g | 0.9 × 0 + 0.1 × 0.059806 | 0.0059806 |
| 3 | size memory | v = β2 × v + (1 − β2) × g² | 0.999 × 0 + 0.001 × 0.059806² = 0.001 × 0.0035767 | 0.0000035767 |
| 4 | fix "started at 0" | m̂ = m ÷ (1 − β1ᵗ), v̂ = v ÷ (1 − β2ᵗ) | 0.0059806 ÷ 0.1; 0.0000035767 ÷ 0.001 | m̂ 0.059806, v̂ 0.0035767 |
| 5 | direction ÷ its usual size | m̂ ÷ (√v̂ + eps) | √0.0035767 = 0.059806 → 0.059806 ÷ (0.059806 + 0.00000001) | 0.99999983 ≈ 1 |
| 6 | the nudge | w − lr × (step 5) | 1.926722 − 0.01 × 0.99999983 | **1.916722** (PyTorch: 1.916722) |

On step 1, √v̂ = √(g²) = g, so step 5 is g ÷ g = ±1: only the sign of the direction is left, which is why every first move is exactly the nudge size (0.01), plus the tiny weight decay. From the second step on, m and v remember earlier rounds, so the ratio is no longer exactly ±1, and Adam starts moving some cells more than others.

(The probabilities after: softmax again on the new logits, as in step 3. The new row total is 22.8773, so for example `d` = e^−2.0953 ÷ 22.8773 = 0.1230 ÷ 22.8773 = 0.54%.)

### 5c. The result

All 10 rows were nudged the same way at the same time, and the loss over all 30 questions went from **3.125 → 3.1096**. A tiny step in the right direction: `d` 0.53% → 0.54%, `a` 29.90% → 29.72%. Training repeats this thousands of times.

## Step 6: Many nudges

The same nudge as step 5, repeated: every round uses all 30 questions, works out the loss and the directions, and lets AdamW move every cell. Real numbers, row `a`, target d 50% / b 33.3% / c 16.7%:

| Round | Loss (30 questions) | d | b | c | a | j | other 5 | Logit (a, d) |
|---|---|---|---|---|---|---|---|---|
| 0 | 3.1250 | 0.5% | 19.3% | 10.7% | 29.9% | 22.6% | 16.9% | −2.1055 |
| 1 | 3.1096 | 0.5% | 19.5% | 10.9% | 29.7% | 22.5% | 16.8% | −2.0953 |
| 10 | 2.9742 | 0.6% | 22.0% | 12.3% | 28.0% | 21.2% | 15.9% | −2.0035 |
| 50 | 2.4519 | 1.0% | 32.6% | 17.3% | 21.1% | 16.0% | 12.1% | −1.5968 |
| 100 | 1.9792 | 2.2% | 37.6% | 18.3% | 17.9% | 13.6% | 10.3% | −1.0941 |
| 200 | 1.4434 | 10.8% | 35.9% | 17.6% | 15.2% | 11.6% | 8.8% | −0.1465 |
| 300 | 1.2189 | 27.9% | 33.2% | 16.6% | 9.5% | 7.2% | 5.6% | +0.5771 |
| 500 | 1.1006 | 42.7% | 32.8% | 16.5% | 3.4% | 2.6% | 2.0% | +1.2842 |
| 1,000 | 1.0540 | 48.0% | 33.2% | 16.6% | 0.9% | 0.7% | 0.6% | +1.9428 |
| 2,000 | 1.0404 | 49.3% | 33.3% | 16.6% | 0.3% | 0.2% | 0.2% | +2.4946 |
| 5,000 | 1.0348 | **49.9%** | **33.3%** | **16.7%** | 0.1% | 0.0% | 0.0% | +3.3281 |

**The best possible loss for all 30 questions** is 1.033: every row betting the text's own shares, as in the betting game, done for all 10 rows. After 5,000 rounds it's at 1.0348: almost there.

### What happened, in order
- **`b` and `c` reach their targets first** (by round 50–100): they started fairly high, so they only had to move a little.
- **`d` is the slowest**: it started at −2.1055, far below the others, so it needed hundreds of rounds of +0.01 nudges. It's only 2.2% at round 100, and then shoots up between rounds 200 and 500 (10.8% → 42.7%), once its logit overtakes the others.
- **`a`, `j` and the other 5 sink to 0%**, because they never come after `a` in the text.
- **The moves get smaller near the end** (see below), so the last 1% takes thousands of rounds.

### AdamW's memory, cell (a, d), real numbers

| | Round 1 | Round 2 | Round 1,000 |
|---|---|---|---|
| Logit w before | −2.105521 | −2.095311 | +1.941983 |
| Direction g (this round) | −0.098940 | −0.098924 | −0.004016 |
| m = 0.9 × m_old + 0.1 × g | 0.9 × 0 + 0.1 × (−0.098940) = −0.009894 | 0.9 × (−0.009894) + 0.1 × (−0.098924) = −0.018797 | ≈ −0.004079 |
| v = 0.999 × v_old + 0.001 × g² | 0.999 × 0 + 0.001 × 0.098940² = 0.00000979 | 0.999 × 0.00000979 + 0.001 × 0.098924² = 0.00001957 | ≈ 0.00098879 |
| m̂ = m ÷ (1 − 0.9ᵗ) | −0.009894 ÷ 0.1 = −0.098940 | −0.018797 ÷ 0.19 = −0.098932 | −0.004079 ÷ 1.000 = −0.004079 |
| v̂ = v ÷ (1 − 0.999ᵗ) | 0.00000979 ÷ 0.001 = 0.00978904 | 0.00001957 ÷ 0.001999 = 0.00978754 | 0.00098879 ÷ 0.632305 = 0.00156379 |
| ratio = m̂ ÷ √v̂ | −0.098940 ÷ 0.098940 = **−1.0000** | −0.098932 ÷ 0.098932 = **−1.0000** | −0.004079 ÷ 0.039545 = **−0.1031** |
| nudge = −0.01 × ratio | +0.010000 | +0.010000 | +0.001031 |
| weight decay = −0.0001 × w | +0.000211 | +0.000210 | −0.000194 |
| **move** | **+0.010211** | **+0.010210** | 0.001031 − 0.000194 = **+0.000837** |

- **Rounds 1 and 2: ratio −1, so the move is the full 0.01.** The direction is the same every round (about −0.099), so its average (m̂) and its usual size (√v̂) are the same number.
- **Round 1,000: ratio −0.10, so the move is only about 0.001.** Now the direction is small (−0.004, row `a` is almost right), but v still remembers the big directions of earlier rounds (√v̂ = 0.0395). Small direction ÷ big usual size = small ratio, so small moves. That's Adam slowing down by itself as it gets close.
- **Weight decay changed sign:** at round 1,000 the logit is positive (+1.94), so pulling it toward 0 now means pulling it *down* (−0.000194), against the nudge.

### Where row `a`'s logits ended up

After 5,000 rounds: a −3.503, b 2.925, c 2.232, d 3.328, e −4.578, f −6.254, g −5.206, h −6.582, i −5.828, j −3.741. Softmax of these gives d 49.9%, b 33.3%, c 16.7%, everything else ≈ 0%: the text's own shares (50 / 33.3 / 16.7). Nobody wrote these logits in: 5,000 nudges, each "probability − target", found them.

## Step 7: The whole grid after training, compared with counting

Row `a` isn't special: every row learns its own "what comes next" from the questions that start with its letter.

### 7a. Counted: how often each pair appears in the text

Each cell = how many of the 30 questions have this "after → next" pair. `·` = never. The last column = how many questions start with that letter.

| after ↓ / next → | a | b | c | d | e | f | g | h | i | j | questions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **a** | · | 2 | 1 | 3 | · | · | · | · | · | · | 6 |
| **b** | 1 | 1 | · | · | 2 | 1 | · | · | · | · | 5 |
| **c** | 1 | · | · | · | 1 | · | · | · | · | · | 2 |
| **d** | · | · | 1 | · | 1 | · | · | 1 | · | 1 | 4 |
| **e** | 2 | 1 | · | 1 | · | · | 1 | · | · | · | 5 |
| **f** | 1 | · | · | · | · | · | · | · | · | · | 1 |
| **g** | · | · | · | · | · | · | 1 | 1 | · | · | 2 |
| **h** | · | · | · | · | 1 | · | · | 1 | 1 | · | 3 |
| **i** | · | · | · | · | · | · | 1 | · | · | · | 1 |
| **j** | 1 | · | · | · | · | · | · | · | · | · | 1 |

Total: 6 + 5 + 2 + 4 + 5 + 1 + 2 + 3 + 1 + 1 = 30 questions.

### 7b. The target: count ÷ questions in that row

| after ↓ / next → | a | b | c | d | e | f | g | h | i | j |
|---|---|---|---|---|---|---|---|---|---|---|
| **a** | · | 2÷6 = 33% | 1÷6 = 17% | 3÷6 = 50% | · | · | · | · | · | · |
| **b** | 1÷5 = 20% | 1÷5 = 20% | · | · | 2÷5 = 40% | 1÷5 = 20% | · | · | · | · |
| **c** | 1÷2 = 50% | · | · | · | 1÷2 = 50% | · | · | · | · | · |
| **d** | · | · | 1÷4 = 25% | · | 1÷4 = 25% | · | · | 1÷4 = 25% | · | 1÷4 = 25% |
| **e** | 2÷5 = 40% | 1÷5 = 20% | · | 1÷5 = 20% | · | · | 1÷5 = 20% | · | · | · |
| **f** | 1÷1 = 100% | · | · | · | · | · | · | · | · | · |
| **g** | · | · | · | · | · | · | 1÷2 = 50% | 1÷2 = 50% | · | · |
| **h** | · | · | · | · | 1÷3 = 33% | · | · | 1÷3 = 33% | 1÷3 = 33% | · |
| **i** | · | · | · | · | · | · | 1÷1 = 100% | · | · | · |
| **j** | 1÷1 = 100% | · | · | · | · | · | · | · | · | · |

### 7c. Learned: the probabilities after 5,000 rounds (softmax of each trained row)

| after ↓ / next → | a | b | c | d | e | f | g | h | i | j |
|---|---|---|---|---|---|---|---|---|---|---|
| **a** | 0.1% | 33.3% | 16.7% | 49.9% | 0% | 0% | 0% | 0% | 0% | 0% |
| **b** | 20.0% | 20.0% | 0% | 0% | 39.9% | 20.0% | 0.1% | 0% | 0% | 0% |
| **c** | 49.9% | 0% | 0% | 0% | 50.0% | 0% | 0% | 0% | 0% | 0% |
| **d** | 0% | 0% | 25.0% | 0% | 25.0% | 0.1% | 0% | 25.0% | 0% | 25.0% |
| **e** | 39.9% | 20.0% | 0% | 20.0% | 0% | 0.1% | 20.0% | 0% | 0% | 0% |
| **f** | 99.8% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| **g** | 0% | 0% | 0% | 0% | 0% | 0% | 50.0% | 49.9% | 0% | 0% |
| **h** | 0% | 0% | 0% | 0% | 33.3% | 0% | 0% | 33.3% | 33.3% | 0% |
| **i** | 0% | 0% | 0% | 0% | 0% | 0% | 99.9% | 0% | 0% | 0% |
| **j** | 99.8% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |

**7b and 7c are (almost) the same table.** Training, starting from random numbers and only ever doing "probability − target" nudges, found exactly what counting gives. Loss after 5,000 rounds: 1.0348; best possible: 1.033.

### Why train, if counting gives the same answer?

For a bigram, counting is enough, and it's faster. But counting only works when the model looks at **one** letter back: you can't count every possible 64-letter context, almost none of them ever repeats. Training works for any model: the attention and tiny GPT models of Steps 4–5 learn exactly the same way (logits → softmax → loss → nudge), just with far more numbers to nudge. That's why Step 3 trains the table instead of counting it.

## From 10 × 10 to the real Step 3

| | This example | `step3_bigram.py` |
|---|---|---|
| Letters (rows = columns) | 10 (`a`–`j`) | 75 (every character in *Alice*) |
| Cells | 10 × 10 = 100 | 75 × 75 = 5,625 |
| Text | 31 letters | 130,139 characters (training part) |
| Questions per round | all 30 | 32 chunks × 8 = 256, picked at random |
| Rounds | 5,000 | 10,000 |
| Loss: start → end | 3.125 → 1.035 | 4.656 → 2.41 |
| Code | `nn.Embedding(10, 10)`, `F.cross_entropy`, `AdamW(lr=0.01)` | the same |

**Next:** [two tables at 10 × 10](Embedding-10x10.md): the same 10 letters and text, with a vector for each letter and an output layer of 10 rows instead of one grid.
