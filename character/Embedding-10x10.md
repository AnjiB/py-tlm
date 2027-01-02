# Two tables at 10 × 10: vectors (embeddings) and the output layer, every step, every calculation

> A supplement to [the character model guide](README.md), between Step 3 and Step 4. Read [the bigram at 10 × 10](Bigram-10x10.md) first: this document uses the same 10 letters, the same text and the same training, and changes only the table. Every term is in the [Glossary](../GLOSSARY.md).

The bigram has **one table**: row = the letter you read, and the row *is* the answer, 10 logits (scores) for the next letter. Here the same job is done by **two smaller tables**:

```
bigram:      letter → its row of the 10 × 10 grid → 10 logits                     100 numbers

two tables:  letter → table 1: its vector of 3 numbers  (10 × 3, the token embedding)
                    → table 2: the output layer, 10 rows, turns 3 numbers into 10 logits (10 × 3 + 10 bonuses)   70 numbers
```

Why bother, if the bigram already works? Because a **vector is a description**, and descriptions can be **mixed** with the descriptions of the letters before it; a row of logits can't. That mixing is Step 4 (attention). This document shows the two tables on their own, so that every number fits on screen.

Everything below is a **real number** from PyTorch: `torch.manual_seed(42)`, `nn.Embedding(10, 3)` (table 1), `nn.Linear(3, 10)` (table 2), `F.cross_entropy`, `torch.optim.AdamW(lr=0.01)`, all 30 questions every round, as in the bigram example.

| Step | What happens | Result |
|---|---|---|
| 1 | Table 1: every letter gets a vector of 3 random numbers | a description, meaning nothing yet |
| 2 | Table 2: the output layer, 10 rows, each with 3 weights and 1 bonus | random too |
| 3 | The piece `bead`: 3 questions, each vector → 10 logits → softmax | `e` after `b` gets 1.36% (it should get much more) |
| 4 | The loss: for `bead`, and for all 30 questions | 3.4041 for `bead`; 2.9264 for all 30 (best possible: 1.0335) |
| 5 | One nudge by hand (one question), then the real one: **both** tables move | `e` 1.36% → 3.27%; all 30 questions: loss 2.9264 → 2.8836 |
| 6 | 5,000 nudges, and `bead` again | row `a`: d 50.0%, b 33.3%, c 16.7%; loss 1.0336; `bead` 3.4041 → 0.8420 |
| 7 | The whole grid vs. plain counting | the same numbers, from 70 instead of 100 |
| 8 | What the vectors learned | letters that behave alike get similar vectors |
| 9 | What it still can't do | the same `a` always gives the same guess |
| Next 1 | Seats (position embedding): `bead` vs `deab` | `b` in seat 1 ≠ `b` in seat 4 |
| Next 2 | One head, part 1 (the same idea in words first: [attention in words](Attention-in-words.md)): borrowing = mixing the earlier vectors | `bea` and `bja` give `a` different vectors |
| Next 3 | One head, part 2: question (query) × label (key) → softmax → shares; QKV, KV cache, table sizes | `e` gets 71.7%; 4,128 weights per block |
| Next 4 | One head, part 3: the whole head on `bead` and `deab`, every number | the same `a` gets [0.5320, −0.2603] vs [0.5129, −0.3952] |

The text and its 30 questions are the same as in [the bigram example, step 2](Bigram-10x10.md#step-2-the-text-and-its-questions-and-answers): `badcabfacebeadjabbedhighheadegg`. After `a`, the text has `d` 3 times, `b` 2 times and `c` once, so the target for row `a` is **d 50%, b 33.3%, c 16.7%**.

## Step 1: Table 1, a vector for every letter (10 × 3)

- 10 letters, and each gets a **vector**: a list of **3 numbers** (3 is our choice, called **D**; the real model uses 32).
- Random at first (`torch.randn`), adjusted by training, like the bigram's cells.
- **The difference:** a bigram row has one number *per next letter*, so it is an answer. These 3 numbers aren't about any next letter; they are a description of the letter itself. Nobody decides what each number means: training finds useful ones.

| Letter | Number 1 | Number 2 | Number 3 |
|---|---:|---:|---:|
| **a** | 1.9269 | 1.4873 | 0.9007 |
| **b** | −2.1055 | 0.6784 | −1.2345 |
| **c** | −0.0431 | −1.6047 | −0.7521 |
| **d** | 1.6487 | −0.3925 | −1.4036 |
| **e** | −0.7279 | −0.5594 | −2.3169 |
| **f** | −0.2168 | −1.3847 | −0.8712 |
| **g** | −0.2234 | 1.7174 | 0.3189 |
| **h** | −0.4245 | −0.8286 | 0.3309 |
| **i** | −1.5576 | 0.9956 | −0.8798 |
| **j** | −0.6011 | −1.2742 | 2.1228 |

(Same seed as the bigram, so `a`'s vector is the first 3 numbers of the bigram's row `a`: 1.93, 1.49, 0.90. Here they are just 3 numbers of description, not logits for `a`, `b`, `c`.)

**Looking up** is all table 1 does: reading `a` gives `[1.9269, 1.4873, 0.9007]`. The same letter always gives the same vector.

## Step 2: Table 2, the output layer (10 × 3 + 10)

The output layer has one **row** per possible next letter. Each row has **3 weights** (one per number of the vector) and **1 bonus**. Its job: look at a vector and give a logit for *its* letter.

```
logit = number 1 × weight 1 + number 2 × weight 2 + number 3 × weight 3 + bonus
```

| Output row for next letter | Weight 1 | Weight 2 | Weight 3 | Bonus |
|---|---:|---:|---:|---:|
| **a** | 0.3333 | 0.1033 | 0.2932 | −0.3884 |
| **b** | −0.3519 | −0.5715 | −0.2231 | 0.2339 |
| **c** | −0.4428 | 0.4737 | 0.1663 | 0.2067 |
| **d** | 0.2391 | 0.1826 | −0.0100 | 0.4797 |
| **e** | 0.4518 | −0.4102 | 0.0364 | −0.2982 |
| **f** | −0.3941 | 0.1780 | −0.1988 | −0.3936 |
| **g** | 0.1769 | −0.1203 | 0.4788 | 0.3063 |
| **h** | −0.3422 | −0.3443 | −0.3444 | −0.2334 |
| **i** | 0.5193 | 0.1924 | 0.5556 | 0.3504 |
| **j** | −0.4765 | −0.5727 | −0.4517 | −0.1370 |

- **The weights** say which numbers of the vector this row cares about, and in which direction (a positive weight: "a high number here means my letter is likely").
- **The bonus** is a head start that doesn't depend on the vector: in training, letters that come next often get a higher one.
- (`nn.Linear(3, 10)` starts its numbers smaller than `nn.Embedding`, between −0.58 and 0.58. That's why these look smaller than table 1.)

**How many numbers?**

| | Bigram | Two tables |
|---|---|---:|
| Table 1 | 10 × 10 = 100 | 10 × 3 = 30 |
| Table 2 | none | 10 × 3 + 10 = 40 |
| **Total** | **100** | **70** |

## Step 3: A piece of text, `bead`: from vectors to probabilities

From the text, take the piece **`bead`** (in `…ce**bead**jab…`). Like any piece of text, it gives one question per letter, "what comes next?":

| # | Read | Should come next |
|---|---|---|
| 1 | `b` | `e` |
| 2 | `e` | `a` |
| 3 | `a` | `d` |

### 3a. Question 1: read `b`, should come `e`

**Look up** `b` in table 1: **[−2.1055, 0.6784, −1.2345]**

**Every output row scores this vector.** Output row `e` (the right answer):

```
   n1 × w1             n2 × w2              n3 × w3             bonus
(−2.1055 × 0.4518) + (0.6784 × −0.4102) + (−1.2345 × 0.0364) + (−0.2982)
=    −0.9514       +      −0.2783       +      −0.0449       +  −0.2982   =  −1.5727
```

The other 9 output rows do the same with their own weights: **10 logits**, one per next letter (all 10 worked out in [5.0](#50-the-probabilities-where-00165-01556--come-from)).

**Softmax, exactly as in the bigram:** e^logit for each of the 10, then ÷ their total, gives each letter's probability (chance):

```
e^−1.5727 = 0.2075          total of all 10 = 15.2240
probability of e = 0.2075 ÷ 15.2240 = 0.0136 (1.36%)
```

**Loss** = −log(0.0136) = **4.2956**: very surprised. Its top guess is `c` (23.05%), which is wrong.

### 3b. Questions 2 and 3, the same way

| Read | Vector (table 1) | Output row of the right answer (w1, w2, w3, bonus) | n1×w1 + n2×w2 + n3×w3 + bonus = logit | Probability | Loss |
|---|---|---|---|---:|---:|
| `b` → **e** | −2.1055, 0.6784, −1.2345 | e: 0.4518, −0.4102, 0.0364, −0.2982 | −0.9514 − 0.2783 − 0.0449 − 0.2982 = **−1.5727** | 1.36% | 4.2956 |
| `e` → **a** | −0.7279, −0.5594, −2.3169 | a: 0.3333, 0.1033, 0.2932, −0.3884 | −0.2426 − 0.0578 − 0.6793 − 0.3884 = **−1.3681** | 1.56% | 4.1597 |
| `a` → **d** | 1.9269, 1.4873, 0.9007 | d: 0.2391, 0.1826, −0.0100, 0.4797 | 0.4608 + 0.2716 − 0.0090 + 0.4797 = **1.2031** | 17.26% | 1.7570 |

Loss for `bead` = (4.2956 + 4.1597 + 1.7570) ÷ 3 = **3.4041**

### 3c. Question 3 in full: all 10 output rows score `a`

Reading `a`: table 1 gives its vector `[1.9269, 1.4873, 0.9007]`. Every output row scores it. Output row `d`, worked out:

```
1.9269 × 0.2391  +  1.4873 × 0.1826  +  0.9007 × (−0.0100)  +  0.4797
=   0.4608       +      0.2716       +      (−0.0090)       +  0.4797   =  1.2031
```

All 10 output rows, the same way:

| Output row | number 1 × weight 1 | number 2 × weight 2 | number 3 × weight 3 | Sum | + bonus | = **Logit** |
|---|---:|---:|---:|---:|---:|---:|
| a | 0.6422 | 0.1536 | 0.2641 | 1.0599 | −0.3884 | **0.6716** |
| b | −0.6781 | −0.8500 | −0.2009 | −1.7290 | 0.2339 | **−1.4952** |
| c | −0.8533 | 0.7046 | 0.1498 | 0.0011 | 0.2067 | **0.2078** |
| d | 0.4608 | 0.2716 | −0.0090 | 0.7233 | 0.4797 | **1.2031** |
| e | 0.8707 | −0.6101 | 0.0327 | 0.2933 | −0.2982 | **−0.0049** |
| f | −0.7593 | 0.2648 | −0.1791 | −0.6736 | −0.3936 | **−1.0672** |
| g | 0.3409 | −0.1789 | 0.4313 | 0.5933 | 0.3063 | **0.8996** |
| h | −0.6594 | −0.5121 | −0.3102 | −1.4817 | −0.2334 | **−1.7150** |
| i | 1.0006 | 0.2862 | 0.5004 | 1.7872 | 0.3504 | **2.1376** |
| j | −0.9181 | −0.8517 | −0.4069 | −2.1767 | −0.1370 | **−2.3137** |

**From here on, it is exactly the bigram.** These 10 logits play the part of the bigram's row `a`, and softmax turns them into probabilities the same way ([bigram, step 3](Bigram-10x10.md#step-3-softmax-on-row-a-10-random-logits--10-probabilities)):

| Next letter | Logit | e^logit | ÷ 19.2985 = probability | Target |
|---|---:|---:|---:|---:|
| a | 0.6716 | 1.9573 | 10.1% | 0% |
| b | −1.4952 | 0.2242 | 1.2% | 33.3% |
| c | 0.2078 | 1.2310 | 6.4% | 16.7% |
| d | 1.2031 | 3.3303 | **17.3%** | **50%** |
| e | −0.0049 | 0.9951 | 5.2% | 0% |
| f | −1.0672 | 0.3440 | 1.8% | 0% |
| g | 0.8996 | 2.4587 | 12.7% | 0% |
| h | −1.7150 | 0.1800 | 0.9% | 0% |
| i | 2.1376 | 8.4790 | **43.9%** | 0% |
| j | −2.3137 | 0.0989 | 0.5% | 0% |

Total = 1.9573 + 0.2242 + 1.2310 + 3.3303 + 0.9951 + 0.3440 + 2.4587 + 0.1800 + 8.4790 + 0.0989 = **19.2985**.

Random, so wrong: it bets 43.9% on `i`, which never follows `a`. Training has to fix that.

**The bigram stored row `a`'s 10 logits directly. Here they are computed** from 3 numbers of `a` and the output layer. Every letter's vector is scored by the **same 10 output rows**.

## Step 4: The loss

The same as the bigram: for each question, −log(probability of the right answer), then the average. For `bead` that was 3.4041 (3b); training uses all 30 questions of the text. For the 6 "after `a`" questions, the probabilities are from the table above (3 × `d` at 17.3%, 2 × `b` at 1.2%, 1 × `c` at 6.4%). The other 24 questions use their own letters' vectors.

| | Bigram (10 × 10) | Two tables (10 × 3 + output layer) |
|---|---:|---:|
| Loss at the start (random) | 3.1250 | **2.9264** |
| Best possible (betting the text's own shares) | 1.0335 | 1.0335 |

The best possible is the same: it depends only on the text, not on the model.

## Step 5: One nudge by hand, on one question

Steps 3–4 go **forward**: letter → vector → logits → probabilities → loss. A nudge goes **back**: from the probabilities to every number of both tables. To keep every number checkable, this step uses **one question** (read `b`, the right answer is `e`) and a **plain step of 0.1**. Real training does the same with all 30 questions and AdamW; that comes after, in 5.7.

The whole round fits in five lines; they are summed up at the end of this step, in [one round, in short](#one-round-in-short).

(Inputs are rounded to 4 decimals, so a last digit can be off by 1.)

### 5.0 The probabilities: where 0.0165, 0.1556, … come from

`b`'s vector (from table 1): **[−2.1055, 0.6784, −1.2345]**

**(a) Every output row scores it:** logit = n1 × w1 + n2 × w2 + n3 × w3 + bonus.

| Output row | n1 × w1 | n2 × w2 | n3 × w3 | + bonus | = logit |
|---|---|---|---|---:|---:|
| a | −2.1055 × 0.3333 = −0.7017 | 0.6784 × 0.1033 = +0.0701 | −1.2345 × 0.2932 = −0.3620 | −0.3884 | **−1.3820** |
| b | −2.1055 × −0.3519 = +0.7409 | 0.6784 × −0.5715 = −0.3877 | −1.2345 × −0.2231 = +0.2754 | +0.2339 | **0.8624** |
| c | −2.1055 × −0.4428 = +0.9324 | 0.6784 × 0.4737 = +0.3214 | −1.2345 × 0.1663 = −0.2053 | +0.2067 | **1.2552** |
| d | −2.1055 × 0.2391 = −0.5035 | 0.6784 × 0.1826 = +0.1239 | −1.2345 × −0.0100 = +0.0124 | +0.4797 | **0.1125** |
| **e** | −2.1055 × 0.4518 = −0.9514 | 0.6784 × −0.4102 = −0.2783 | −1.2345 × 0.0364 = −0.0449 | −0.2982 | **−1.5727** |
| f | −2.1055 × −0.3941 = +0.8297 | 0.6784 × 0.1780 = +0.1208 | −1.2345 × −0.1988 = +0.2455 | −0.3936 | **0.8024** |
| g | −2.1055 × 0.1769 = −0.3725 | 0.6784 × −0.1203 = −0.0816 | −1.2345 × 0.4788 = −0.5912 | +0.3063 | **−0.7389** |
| h | −2.1055 × −0.3422 = +0.7205 | 0.6784 × −0.3443 = −0.2336 | −1.2345 × −0.3444 = +0.4251 | −0.2334 | **0.6787** |
| i | −2.1055 × 0.5193 = −1.0934 | 0.6784 × 0.1924 = +0.1305 | −1.2345 × 0.5556 = −0.6859 | +0.3504 | **−1.2983** |
| j | −2.1055 × −0.4765 = +1.0032 | 0.6784 × −0.5727 = −0.3885 | −1.2345 × −0.4517 = +0.5576 | −0.1370 | **1.0354** |

For example, the `e` row: −0.9514 + (−0.2783) + (−0.0449) + (−0.2982) = −1.5727.

**(b) Softmax: make each logit positive (e^logit), then divide by the total.**

| Output row | Logit | e^logit | probability = e^logit ÷ 15.2240 |
|---|---:|---:|---|
| a | −1.3820 | 0.2511 | 0.2511 ÷ 15.2240 = **0.0165** |
| b | 0.8624 | 2.3689 | 2.3689 ÷ 15.2240 = **0.1556** |
| c | 1.2552 | 3.5087 | 3.5087 ÷ 15.2240 = **0.2305** |
| d | 0.1125 | 1.1191 | 1.1191 ÷ 15.2240 = **0.0735** |
| **e** | −1.5727 | 0.2075 | 0.2075 ÷ 15.2240 = **0.0136** |
| f | 0.8024 | 2.2308 | 2.2308 ÷ 15.2240 = **0.1465** |
| g | −0.7389 | 0.4776 | 0.4776 ÷ 15.2240 = **0.0314** |
| h | 0.6787 | 1.9712 | 1.9712 ÷ 15.2240 = **0.1295** |
| i | −1.2983 | 0.2730 | 0.2730 ÷ 15.2240 = **0.0179** |
| j | 1.0354 | 2.8161 | 2.8161 ÷ 15.2240 = **0.1850** |

```
total = 0.2511 + 2.3689 + 3.5087 + 1.1191 + 0.2075 + 2.2308 + 0.4776 + 1.9712 + 0.2730 + 2.8161 = 15.2240
loss  = −log(probability of e) = −log(0.0136) = 4.2956
```

### 5.1 The factor for each output row: factor = 0.1 × (target − probability)

The target is 1 for the right answer (`e`) and 0 for every other letter; the probabilities are from 5.0.

| Output row | Target | Probability | factor = 0.1 × (target − probability) |
|---|---:|---:|---|
| a | 0 | 0.0165 | 0.1 × (0 − 0.0165) = **−0.00165** |
| b | 0 | 0.1556 | 0.1 × (0 − 0.1556) = **−0.01556** |
| c | 0 | 0.2305 | 0.1 × (0 − 0.2305) = **−0.02305** |
| d | 0 | 0.0735 | 0.1 × (0 − 0.0735) = **−0.00735** |
| **e** | **1** | 0.0136 | 0.1 × (1 − 0.0136) = **+0.09864** |
| f | 0 | 0.1465 | 0.1 × (0 − 0.1465) = **−0.01465** |
| g | 0 | 0.0314 | 0.1 × (0 − 0.0314) = **−0.00314** |
| h | 0 | 0.1295 | 0.1 × (0 − 0.1295) = **−0.01295** |
| i | 0 | 0.0179 | 0.1 × (0 − 0.0179) = **−0.00179** |
| j | 0 | 0.1850 | 0.1 × (0 − 0.1850) = **−0.01850** |

- **Positive** (only `e`): its logit should go **up**.
- **Negative** (all the others): their logits should go **down**, most of all `c`, the highest wrong probability.

### 5.2 Output row `e` moves (table 2)

Every number in both tables moves with the same two lines:

```
move = factor × partner      (partner = the number it is multiplied with in the logit; for the bonus, 1)
new  = old + move
```

For an output-row weight, the partner is the number of `b`'s vector it multiplies:

```
w1:     move = 0.09864 × (−2.1055) = −0.2077      new = 0.4518 + (−0.2077)  = 0.2441
w2:     move = 0.09864 × 0.6784    = +0.0669      new = −0.4102 + 0.0669    = −0.3433
w3:     move = 0.09864 × (−1.2345) = −0.1218      new = 0.0364 + (−0.1218)  = −0.0854
bonus:  move = 0.09864 × 1         = +0.0986      new = −0.2982 + 0.0986    = −0.1996
```

**Why the partner decides the direction:** in n1 × w1 = −2.1055 × w1, the partner n1 is negative, so making w1 *smaller* makes the product (and the logit) *bigger*. w1 goes down. n2 is positive, so w2 goes up. The bigger the partner, the more that weight matters, and the bigger its move.

### 5.3 Output row `c` moves, the same rule

```
w1:     move = −0.02305 × (−2.1055) = +0.0485     new = −0.4428 + 0.0485    = −0.3943
w2:     move = −0.02305 × 0.6784    = −0.0156     new = 0.4737 + (−0.0156)  = 0.4581
w3:     move = −0.02305 × (−1.2345) = +0.0285     new = 0.1663 + 0.0285     = 0.1948
bonus:  move = −0.02305 × 1         = −0.0230     new = 0.2067 + (−0.0230)  = 0.1837
```

The factor is negative, so every move is the opposite of `e`'s: output row `c` now likes `b`'s vector *less*.

### 5.4 All 10 output rows

Each move = factor × (−2.1055, 0.6784, −1.2345, 1); new = old + move.

| Output row | factor | Old w1, w2, w3, bonus | Move | New w1, w2, w3, bonus |
|---|---:|---|---|---|
| a | −0.00165 | 0.3333, 0.1033, 0.2932, −0.3884 | +0.0035, −0.0011, +0.0020, −0.0016 | 0.3368, 0.1022, 0.2952, −0.3900 |
| b | −0.01556 | −0.3519, −0.5715, −0.2231, 0.2339 | +0.0328, −0.0106, +0.0192, −0.0156 | −0.3191, −0.5821, −0.2039, 0.2183 |
| c | −0.02305 | −0.4428, 0.4737, 0.1663, 0.2067 | +0.0485, −0.0156, +0.0285, −0.0230 | −0.3943, 0.4581, 0.1947, 0.1837 |
| d | −0.00735 | 0.2391, 0.1826, −0.0100, 0.4797 | +0.0155, −0.0050, +0.0091, −0.0074 | 0.2546, 0.1776, −0.0010, 0.4724 |
| **e** | **+0.09864** | 0.4518, −0.4102, 0.0364, −0.2982 | −0.2077, +0.0669, −0.1218, +0.0986 | **0.2442, −0.3433, −0.0854, −0.1995** |
| f | −0.01465 | −0.3941, 0.1780, −0.1988, −0.3936 | +0.0309, −0.0099, +0.0181, −0.0147 | −0.3632, 0.1681, −0.1807, −0.4082 |
| g | −0.00314 | 0.1769, −0.1203, 0.4788, 0.3063 | +0.0066, −0.0021, +0.0039, −0.0031 | 0.1835, −0.1224, 0.4827, 0.3032 |
| h | −0.01295 | −0.3422, −0.3443, −0.3444, −0.2334 | +0.0273, −0.0088, +0.0160, −0.0129 | −0.3149, −0.3531, −0.3284, −0.2463 |
| i | −0.00179 | 0.5193, 0.1924, 0.5556, 0.3504 | +0.0038, −0.0012, +0.0022, −0.0018 | 0.5231, 0.1912, 0.5578, 0.3486 |
| j | −0.01850 | −0.4765, −0.5727, −0.4517, −0.1370 | +0.0389, −0.0125, +0.0228, −0.0185 | −0.4375, −0.5852, −0.4289, −0.1555 |

### 5.5 `b`'s vector moves (table 1)

For a vector number, the partner is the **output-row weight** it multiplies. All 10 output rows used `b`'s vector, so all 10 push it, and the pushes add up:

```
push = factor × that output row's weight         move = sum of the 10 pushes         new = old + move
```

**n1** (partners: each output row's w1)
```
a:  −0.00165 × 0.3333    = −0.00055
b:  −0.01556 × (−0.3519) = +0.00548
c:  −0.02305 × (−0.4428) = +0.01021
d:  −0.00735 × 0.2391    = −0.00176
e:  +0.09864 × 0.4518    = +0.04457
f:  −0.01465 × (−0.3941) = +0.00577
g:  −0.00314 × 0.1769    = −0.00056
h:  −0.01295 × (−0.3422) = +0.00443
i:  −0.00179 × 0.5193    = −0.00093
j:  −0.01850 × (−0.4765) = +0.00881
                     sum = +0.07548          new n1 = −2.1055 + 0.0755 = −2.0300
```

**n2** (partners: each output row's w2)
```
a:  −0.00165 × 0.1033    = −0.00017
b:  −0.01556 × (−0.5715) = +0.00889
c:  −0.02305 × 0.4737    = −0.01092
d:  −0.00735 × 0.1826    = −0.00134
e:  +0.09864 × (−0.4102) = −0.04046
f:  −0.01465 × 0.1780    = −0.00261
g:  −0.00314 × (−0.1203) = +0.00038
h:  −0.01295 × (−0.3443) = +0.00446
i:  −0.00179 × 0.1924    = −0.00034
j:  −0.01850 × (−0.5727) = +0.01059
                     sum = −0.03153          new n2 = 0.6784 + (−0.0315) = 0.6469
```

**n3** (partners: each output row's w3)
```
a:  −0.00165 × 0.2932    = −0.00048
b:  −0.01556 × (−0.2231) = +0.00347
c:  −0.02305 × 0.1663    = −0.00383
d:  −0.00735 × (−0.0100) = +0.00007
e:  +0.09864 × 0.0364    = +0.00359
f:  −0.01465 × (−0.1988) = +0.00291
g:  −0.00314 × 0.4788    = −0.00150
h:  −0.01295 × (−0.3444) = +0.00446
i:  −0.00179 × 0.5556    = −0.00099
j:  −0.01850 × (−0.4517) = +0.00836
                     sum = +0.01604          new n3 = −1.2345 + 0.0160 = −1.2185
```

The right output row (`e`) pulls the vector **toward** its weights; the wrong output rows push it **away** from theirs, the hardest those with the highest probabilities (`c`, `j`). Only `b`'s vector moves: the other 9 letters weren't read in this question.

### 5.6 Check: logits, probabilities and loss with the new numbers

This is just step 1 of the next round. New `b` vector: **[−2.0300, 0.6469, −1.2185]**

**Logit of `e`:** (−2.0300 × 0.2442) + (0.6469 × −0.3433) + (−1.2185 × −0.0854) + (−0.1995) = −0.4957 − 0.2221 + 0.1041 − 0.1995 = **−0.8132**

**Logit of `c`:** (−2.0300 × −0.3943) + (0.6469 × 0.4581) + (−1.2185 × 0.1947) + 0.1837 = 0.8004 + 0.2963 − 0.2372 + 0.1837 = **1.0432**

The other 8 output rows the same way, then softmax:

| Output row | New logit | e^logit | probability = e^logit ÷ 13.5551 | Before the nudge |
|---|---:|---:|---|---:|
| a | −1.3673 | 0.2548 | 0.2548 ÷ 13.5551 = 0.0188 | 0.0165 |
| b | 0.7380 | 2.0918 | 2.0918 ÷ 13.5551 = 0.1543 | 0.1556 |
| c | 1.0432 | 2.8383 | 2.8383 ÷ 13.5551 = 0.2094 | 0.2305 |
| d | 0.0716 | 1.0742 | 1.0742 ÷ 13.5551 = 0.0792 | 0.0735 |
| **e** | **−0.8132** | **0.4435** | 0.4435 ÷ 13.5551 = **0.0327** | **0.0136** |
| f | 0.6581 | 1.9310 | 1.9310 ÷ 13.5551 = 0.1425 | 0.1465 |
| g | −0.7367 | 0.4787 | 0.4787 ÷ 13.5551 = 0.0353 | 0.0314 |
| h | 0.5647 | 1.7589 | 1.7589 ÷ 13.5551 = 0.1298 | 0.1295 |
| i | −1.2692 | 0.2811 | 0.2811 ÷ 13.5551 = 0.0207 | 0.0179 |
| j | 0.8767 | 2.4029 | 2.4029 ÷ 13.5551 = 0.1773 | 0.1850 |

```
total = 0.2548 + 2.0918 + 2.8383 + 1.0742 + 0.4435 + 1.9310 + 0.4787 + 1.7589 + 0.2811 + 2.4029 = 13.5551
loss  = −log(0.0327) = 3.4199          (was 4.2956)
```

`e` went from 1.36% to 3.27%, `c` (the worst wrong guess) from 23.05% to 20.94%, and the loss from 4.2956 to 3.4199. Both tables helped: the vector moved toward output row `e`, and output row `e` moved toward the vector. A few wrong letters rose slightly (`a`, `d`, `g`, `i`): the probabilities still add up to 100%, and they were pushed down only a little, so they took a bit of what `c` and `j` lost. Later nudges keep correcting that.

### One round, in short

```
1. logit:    vector × output-row weights + bonus, for all 10 output rows
2. probability:   softmax (e^logit ÷ total)
3. factor:   0.1 × (target − probability), one per output row
4. nudge:    output-row weight  += factor × vector number
             vector number += Σ factor × output-row weight
5. repeat from 1 with the new numbers (the next round)
```

| | Bigram | Two tables |
|---|---|---|
| What moves | the 10 cells of the row that was read | all 10 output rows, and the vector of the letter that was read |
| The rule | cell += factor | output-row weight += factor × vector number; vector number += Σ factor × output-row weight |

### 5.7 The real nudge: all 30 questions, and AdamW

Real training changes two things, and keeps the rule:

- **All 30 questions at once.** Each question computes its moves as above; they are added up and divided by 30. An output row gets pushes from every question; a vector only from the questions that start with its letter (`a`'s vector from the 6 "after `a`" questions).
- **AdamW instead of a fixed 0.1.** PyTorch computes the *direction*, which is the same number with the opposite sign (probability − target instead of target − probability, without the 0.1). AdamW then moves each number by about 0.01 per round against its direction.


In the bigram, a question only nudged **its own row**. Here every question nudges **all 10 output rows** and **its own letter's vector**.

#### The direction for `a`'s vector, number 1, over the 6 "after `a`" questions

For one question, the push on `a`'s vector is the same rule as before, probability − target, but now passed back through each output row's weight:

```
direction = Σ over the 10 output rows of (probability − target) × that output row's weight
```

For the 6 "after `a`" questions together, (probability − target) × 6 = 6 × probability − how often that letter came next. Then the loss is averaged over 30 questions, so ÷ 30. Number 1 of `a`'s vector:

| Output row | 6 × probability | − count | = | × weight 1 | = |
|---|---:|---:|---:|---:|---:|
| a | 0.6084 | 0 | 0.6084 | 0.3333 | 0.2028 |
| b | 0.0696 | 2 | −1.9304 | −0.3519 | 0.6793 |
| c | 0.3828 | 1 | −0.6172 | −0.4428 | 0.2733 |
| d | 1.0356 | 3 | −1.9644 | 0.2391 | −0.4697 |
| e | 0.3096 | 0 | 0.3096 | 0.4518 | 0.1399 |
| f | 0.1068 | 0 | 0.1068 | −0.3941 | −0.0421 |
| g | 0.7644 | 0 | 0.7644 | 0.1769 | 0.1352 |
| h | 0.0558 | 0 | 0.0558 | −0.3422 | −0.0191 |
| i | 2.6364 | 0 | 2.6364 | 0.5193 | 1.3691 |
| j | 0.0306 | 0 | 0.0306 | −0.4765 | −0.0146 |
| | | | | **Sum** | **2.2541** |

2.2541 ÷ 30 = **0.0751**: the direction PyTorch reports for number 1 of `a`'s vector. Positive, so the step makes the number **smaller**. The biggest push comes from output row `i` (1.3691): `i` got 43.9% and should get 0%, and output row `i` likes a high number 1 (weight 0.5193), so lowering number 1 lowers `i`'s logit.

All three numbers of `a`'s vector: directions **0.0751, 0.0262, 0.0771**. Output row `d`'s 3 weights: **−0.1066, −0.0892, −0.0626** (negative, so they go **up**: `d` is under-scored).

#### The step (AdamW), the same as the bigram's

The very first AdamW step moves every number by about the nudge size, 0.01, against its direction, plus the small weight-decay pull toward 0 (0.01 × 0.01 = 0.0001 × the number; see [bigram, 5b](Bigram-10x10.md#5b-the-step-optimizerstep)):

```
a's vector, number 1:   1.9269 − 0.0100 − 0.0001 × 1.9269  = 1.9167
output row d, weight 1:      0.2391 + 0.0100 − 0.0001 × 0.2391  = 0.2491
```

| | Before | After one step |
|---|---|---|
| `a`'s vector | 1.9269, 1.4873, 0.9007 | 1.9167, 1.4771, 0.8906 |
| Output row `d`'s weights | 0.2391, 0.1826, −0.0100 | 0.2491, 0.1926, −0.0000 |
| Loss (30 questions) | 2.9264 | **2.8836** |

## Step 6: Many nudges

| Round | Loss (30 questions) | d | b | c | a | j |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2.9264 | 17.3% | 1.2% | 6.4% | 10.1% | 0.5% |
| 1 | 2.8836 | 18.6% | 1.2% | 6.5% | 10.0% | 0.6% |
| 10 | 2.5599 | 29.8% | 2.3% | 7.7% | 8.4% | 1.0% |
| 50 | 1.8981 | 44.7% | 12.4% | 9.2% | 3.5% | 2.1% |
| 100 | 1.5632 | 49.3% | 23.0% | 10.9% | 0.7% | 1.0% |
| 200 | 1.2609 | 49.9% | 28.5% | 15.2% | 0.0% | 0.3% |
| 500 | 1.0486 | 50.1% | 32.6% | 16.4% | 0.0% | 0.0% |
| 1,000 | 1.0365 | 50.0% | 33.2% | 16.6% | 0.0% | 0.0% |
| 5,000 | **1.0336** | **50.0%** | **33.3%** | **16.7%** | 0.0% | 0.0% |

Row `a` reaches its target: d 50%, b 33.3%, c 16.7%. The loss, 1.0336, is the best possible (1.0335). Next to the bigram:

| Round | Bigram loss | Two tables loss |
|---:|---:|---:|
| 100 | 1.9792 | 1.5632 |
| 1,000 | 1.0540 | 1.0365 |
| 5,000 | 1.0348 | 1.0336 |

In this run the two tables got there a little sooner. (One likely reason: the output layer is shared, so every question trains it.)

### The `bead` questions after 5,000 rounds

The vectors and the output layer have all changed. Question 3 worked out again with the trained numbers:

```
a's vector (trained):  [3.3355, 1.8765, −2.0338]
output row d (trained):     weights [0.3808, 1.6661, −1.8280], bonus −0.0337

3.3355 × 0.3808 + 1.8765 × 1.6661 + (−2.0338) × (−1.8280) + (−0.0337)
=   1.2701      +    3.1264       +       3.7179           −  0.0337   =  8.0807

e^8.0807 = 3,231.6          total of all 10 = 6,463.1          probability of d = 3,231.6 ÷ 6,463.1 = 50.0%
```

| Question | Probability at the start | Probability after training | Text's own share | Loss: start → trained |
|---|---:|---:|---:|---:|
| `b` → e | 1.36% | **40.0%** | 2 of 5 = 40% | 4.2956 → 0.9164 |
| `e` → a | 1.56% | **40.0%** | 2 of 5 = 40% | 4.1597 → 0.9164 |
| `a` → d | 17.26% | **50.0%** | 3 of 6 = 50% | 1.7570 → 0.6932 |

Loss for `bead`: 3.4041 → (0.9164 + 0.9164 + 0.6932) ÷ 3 = **0.8420**

Why not 100%? After `b`, the text has `e` only 2 times in 5 (also `a`, `b`, `f`). The two tables learned exactly the text's shares, as counting does: the most a "last letter only" model can do.

## Step 7: The whole grid, from two tables

The two tables never store a grid, but you can **compute** one: every letter's vector, scored by the 10 output rows, then softmax. After 5,000 rounds:

| after ↓ / next → | a | b | c | d | e | f | g | h | i | j |
|---|---|---|---|---|---|---|---|---|---|---|
| **a** | 0% | 33.3% | 16.7% | 50.0% | 0% | 0% | 0% | 0% | 0% | 0% |
| **b** | 20.0% | 20.0% | 0% | 0% | 40.0% | 20.0% | 0% | 0% | 0% | 0% |
| **c** | 50.0% | 0% | 0% | 0% | 50.0% | 0% | 0% | 0% | 0% | 0% |
| **d** | 0% | 0% | 25.0% | 0% | 25.0% | 0% | 0% | 25.0% | 0% | 25.0% |
| **e** | 40.0% | 20.0% | 0% | 20.0% | 0% | 0% | 20.0% | 0% | 0% | 0% |
| **f** | 100% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| **g** | 0% | 0% | 0% | 0% | 0% | 0% | 50.0% | 50.0% | 0% | 0% |
| **h** | 0% | 0% | 0% | 0% | 33.3% | 0% | 0% | 33.3% | 33.3% | 0% |
| **i** | 0% | 0% | 0% | 0% | 0% | 0% | 100% | 0% | 0% | 0% |
| **j** | 100% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |

This is the **same table as counting** ([bigram, 7b](Bigram-10x10.md#7b-the-target-count--questions-in-that-row)), from **70 numbers instead of 100**.

### How small can the vector be?

Fewer numbers per vector means fewer numbers in total, but at some point they can't describe all 10 letters well enough. Real runs, 5,000 rounds each:

| Vector size D | Numbers (10 × D + 10 × D + 10) | Loss after 5,000 rounds |
|---:|---:|---:|
| 1 | 30 | 1.5334 |
| 2 | 50 | 1.1730 |
| **3** | **70** | **1.0336** |
| 4 | 90 | 1.0335 |
| 5 | 110 | 1.0335 |
| 10 | 210 | 1.0335 |

With 1 or 2 numbers, the descriptions are too squeezed and the loss stays above the best. From 3 numbers on, it reaches the best. Picking D is a trade-off: big enough to describe, small enough to be cheap. The real model uses 32 for 86 characters.

## Step 8: What the vectors learned

The trained vectors:

| Letter | Number 1 | Number 2 | Number 3 | What comes after it in the text |
|---|---:|---:|---:|---|
| a | 3.34 | 1.88 | −2.03 | d, b, c |
| b | −2.10 | −1.53 | −0.69 | e, a, b, f |
| c | −1.04 | −4.28 | −3.46 | a, e |
| d | 4.58 | −3.35 | 1.83 | c, e, h, j |
| e | −1.71 | 2.15 | −3.21 | a, b, d, g |
| **f** | **−2.15** | **−1.91** | **−4.30** | **a (always)** |
| g | 0.36 | 4.73 | 3.64 | g, h |
| h | −0.56 | −2.75 | 4.23 | e, h, i |
| i | −3.44 | 3.39 | 0.14 | g (always) |
| **j** | **−2.71** | **−1.73** | **−3.82** | **a (always)** |

**`f` and `j` ended up close together**: both are always followed by `a`, so they need the same description. Their distance (straight-line, over the 3 numbers):

| | Start (random) | After training |
|---|---:|---:|
| `f` and `j` (both → `a`) | 3.021 | **0.758** |
| `f` and `i` (`i` → `g`) | 2.732 | 7.028 |

Nobody told the model that `f` and `j` behave alike: they moved together because training needed the same guess from both. **A bigram row can't do this**: rows `f` and `j` are separate cells that learn on their own. With vectors, letters that behave alike can get alike descriptions, so what is learned for one can help the other.

## Step 9: What it still can't do

The two tables are **still a bigram**: they read only the **last letter**. Reading `a` always gives the same vector, so always the same guess, d 50% / b 33.3% / c 16.7%. But look at the 6 `a`s in the text with the letter **before** them:

| Piece of text | Letter before `a` | Next letter |
|---|---|---|
| **b**ad | b | d |
| **c**ab | c | b |
| **f**ac | f | c |
| **e**ad | e | d |
| **j**ab | j | b |
| **e**ad | e | d |

With the letter before, every one is predictable in this text: after `ea` always `d`, after `ja` and `ca` always `b`. The two tables give all six the same 50 / 33.3 / 16.7.

**This is where vectors pay off.** A vector can be **changed before the output layer sees it**: mix into `a`'s 3 numbers some of the 3 numbers of the letter before it, and `ea` and `ja` reach the output layer as different vectors, so they get different logits. A bigram row can't be mixed like that: it is already the answer. In `bead`, the `e` before `a` doesn't matter to the two tables at all; yet in this text, `ea` is always followed by `d`.

```
bigram:      a → row a → logits                                            (the row is the answer: can't mix)
two tables:  a → vector of a → output layer → logits                       (same result, but now mixable)
attention:   a → vector of a + some of e's vector → output layer → logits  (sees the letter before)
```

The mixing is **attention**, [Step 4](README.md#step-4-attention-the-ideas-one-small-step-at-a-time) of the guide, and it changes only the middle:

```
letter → table 1: its vector → [ attention: mix in the vectors of the letters before it ] → table 2: output layer → logits
```

## Next idea 1: Seats (position embedding)

The two tables read one letter. To look back (attention, next), the model first has to know **where** each letter sits.

### The problem: `bead` and `deab`

```
seat:    1   2   3   4              seat:    1   2   3   4
letter:  b   e   a   d              letter:  d   e   a   b
```

The same 4 letters, in a different order. Table 1 gives `b` **the same vector** in both, whether it sits in seat 1 or in seat 4:

```
b → [−2.1055, 0.6784, −1.2345]      (from table 1, in bead and in deab alike)
```

So from the letter vectors alone, the model can't tell `bead` from `deab`. But order matters: "the letter just before me" only means something if the model knows who sits where.

### The fix: a second lookup table, one row per seat

Exactly like table 1, but each row belongs to a **seat** instead of a letter. With 4 seats and 3 numbers each:

| Seat | Its vector |
|---|---|
| 1 | [0.1, −0.3, 0.2] |
| 2 | [−0.4, 0.5, 0.1] |
| 3 | [0.3, 0.0, −0.6] |
| 4 | [0.2, 0.4, 0.3] |

(These seat numbers are **made up**, to keep the arithmetic easy; the letter vectors are the real ones from Step 1. In the model, the seat vectors start random and are adjusted by training, like every other table.)

### Add the two vectors, number by number

```
b in seat 1 (bead) = [−2.1055, 0.6784, −1.2345] + [0.1, −0.3, 0.2]
                   = [−2.1055 + 0.1,  0.6784 − 0.3,  −1.2345 + 0.2]
                   = [−2.0055, 0.3784, −1.0345]

b in seat 4 (deab) = [−2.1055, 0.6784, −1.2345] + [0.2, 0.4, 0.3]
                   = [−2.1055 + 0.2,  0.6784 + 0.4,  −1.2345 + 0.3]
                   = [−1.9055, 1.0784, −0.9345]
```

Now **`b` in seat 1 and `b` in seat 4 are different vectors**: the vector carries both "I am `b`" and "I sit in seat 1". It is still **3 numbers**, so everything after it works as before.

All of `bead`:

| Seat | Letter | Letter vector (table 1) | + seat vector | = vector the model uses |
|---|---|---|---|---|
| 1 | b | −2.1055, 0.6784, −1.2345 | 0.1, −0.3, 0.2 | −2.0055, 0.3784, −1.0345 |
| 2 | e | −0.7279, −0.5594, −2.3169 | −0.4, 0.5, 0.1 | −1.1279, −0.0594, −2.2169 |
| 3 | a | 1.9269, 1.4873, 0.9007 | 0.3, 0.0, −0.6 | 2.2269, 1.4873, 0.3007 |
| 4 | d | 1.6487, −0.3925, −1.4036 | 0.2, 0.4, 0.3 | 1.8487, 0.0075, −1.1036 |

### Are the seat numbers weights?

**Yes. They are learned weights, but nothing is multiplied.** The seat table is looked up and added, like table 1 is looked up. Both start random and both are nudged by training: when the loss says "this logit should go up", the push travels back through the addition to **both** the letter's vector and the seat's vector, because both made up the sum.

| Table | Learned numbers (real model) | How it is used |
|---|---:|---|
| Table 1 (letters) | 86 × 32 = 2,752 | look up a row |
| Seat table | 64 × 32 = 2,048 | look up a row, then **add** it |
| Output layer | 86 × 32 + 86 = 2,838 | **multiply** and add (n1 × w1 + …) |

### How many numbers?

One row per seat, one column per vector number:

```
this example:     4 seats  × 3 numbers  =     12
the real model:  64 seats  × 32 numbers = 2,048
```

Every vector in the real model has 32 numbers. Why 64 seats? See below.

### Why 64 seats? 64 is the context length

**The context length is the most characters the model reads at once.** Each character it reads sits in a seat, so 64 characters need 64 seats, and each seat needs its own vector:

```
context 64  →  64 seats  →  seat table: 64 rows × 32 numbers = 2,048
```

What the model sees when it has to guess the `s` of *was*, in the real text:

```
context  8:  "Alice wa"
context 32:  "oking again.\n\nThis time Alice wa"
context 64:  "okah into its mouth and began smoking again.\n\nThis time Alice wa"
```

Anything further back than 64 characters is invisible: there is no seat 65.

**Why 64, and not 8 or 1,000?** A choice, tested in [Step 4.7d](README.md#47d-a-longer-context-look-further-back): the same model, only the context changed.

| Context | Seat table | Validation loss | Better by | Training time |
|---:|---|---:|---:|---:|
| 8 | 8 × 32 = 256 | 1.940 | – | 49 s |
| 16 | 16 × 32 = 512 | 1.819 | 0.12 | 59 s |
| 32 | 32 × 32 = 1,024 | 1.706 | 0.11 | 68 s |
| 64 | 64 × 32 = 2,048 | **1.675** | 0.03 | 100 s |

- Looking further back **helps**: 1.940 → 1.675.
- Each doubling **helps less**: 0.12, then 0.11, then only 0.03.
- And it **costs more**: twice the seats is twice the characters per chunk; training time went from 49 s to 100 s.

So we stopped at 64: most of the gain, at a cost that is fine on a laptop (128 wasn't tested). Not a perfectly fair race, though: with context 64 every round has 32 chunks × 64 = 2,048 questions, against 256 with context 8, so part of the gain comes from seeing more examples.

For comparison, GPT-2 reads 1,024 tokens at once, and large models hundreds of thousands: the same idea, more seats. The [BPE model](../bpe/README.md) also has 64 seats, but for 64 **pieces**; a piece is about 2.5 characters, so its 64 seats cover about 160 characters.

```
table 1:      which letter?  → vector      (86 × 32 = 2,752)
seat table:   which seat?    → vector      (64 × 32 = 2,048)
the model uses:  letter vector + seat vector
```

## Next idea 2: One head, part 1: borrowing = mixing vectors

> The same idea in words first, with easy made-up numbers ("the cat sat on the mat and it ___"): [attention in words](Attention-in-words.md).

### The problem, in one sentence

The output layer looks at **one vector**, the one in the last seat. If that vector only says "I'm `a`", the output layer can't know what came before. So some of the earlier letters have to be **put into that one vector**. That is all "borrowing" means.

### First, with 1 number per letter

Pretend every vector has only 1 number: `b` = −2, `e` = −1, `a` = +2. We are at `a` (seat 3), having read `bea`. Make a **mix**: take a share of each and add them up. Say 10% of `b`, 70% of `e`, 20% of `a`:

```
0.1 × (−2)  +  0.7 × (−1)  +  0.2 × (+2)  =  −0.2 − 0.7 + 0.4  =  −0.5
```

Now read `bja` instead, with `j` = +3:

```
0.1 × (−2)  +  0.7 × (+3)  +  0.2 × (+2)  =  −0.2 + 2.1 + 0.4  =  +2.3
```

| Read | `a` on its own | After mixing |
|---|---:|---:|
| `bea` | +2 | **−0.5** |
| `bja` | +2 | **+2.3** |

`a` is the same in both, but the mix is different, because the letter before it was different. So the output layer, looking at the mix, can tell `bea` from `bja`.

### Now with 3 numbers per letter

The same thing, **once for each number**: number 1 with number 1, number 2 with number 2, number 3 with number 3. The vectors are letter + seat, from idea 1:

| Seat | Letter | Vector | Share (made up for now) |
|---|---|---|---:|
| 1 | b | [−2.0055, 0.3784, −1.0345] | 10% |
| 2 | e | [−1.1279, −0.0594, −2.2169] | 70% |
| 3 | a | [2.2269, 1.4873, 0.3007] | 20% |

```
number 1:  0.1 × −2.0055  +  0.7 × −1.1279  +  0.2 × 2.2269  =  −0.2006 − 0.7895 + 0.4454  =  −0.5447
number 2:  0.1 × 0.3784   +  0.7 × −0.0594  +  0.2 × 1.4873  =   0.0378 − 0.0416 + 0.2975  =   0.2937
number 3:  0.1 × −1.0345  +  0.7 × −2.2169  +  0.2 × 0.3007  =  −0.1035 − 1.5518 + 0.0601  =  −1.5952
```

For `bja`, `j` sits in seat 2: `j` + seat 2 = [−0.6011, −1.2742, 2.1228] + [−0.4, 0.5, 0.1] = [−1.0011, −0.7742, 2.2228]. The same shares:

```
number 1:  0.1 × −2.0055  +  0.7 × −1.0011  +  0.2 × 2.2269  =  −0.2006 − 0.7008 + 0.4454  =  −0.4560
number 2:  0.1 × 0.3784   +  0.7 × −0.7742  +  0.2 × 1.4873  =   0.0378 − 0.5419 + 0.2975  =  −0.2066
number 3:  0.1 × −1.0345  +  0.7 × 2.2228   +  0.2 × 0.3007  =  −0.1035 + 1.5560 + 0.0601  =   1.5126
```

| Read | `a`'s own vector | After borrowing |
|---|---|---|
| `bea` | [2.2269, 1.4873, 0.3007] | **[−0.5447, 0.2937, −1.5952]** |
| `bja` | [2.2269, 1.4873, 0.3007] | **[−0.4560, −0.2066, 1.5126]** |

### Two rules

1. **Only look back.** At seat 3, `a` may mix seats 1, 2 and 3, never seat 4: that is `d`, the answer it has to guess.
2. **The shares add up to 100%**, so the mix is a kind of average and stays about the size of the vectors that went in.

```
borrowing:  new vector = share × vector of seat 1 + share × vector of seat 2 + …   (only seats up to its own)
```

### From the bigram to attention, in three points

1. **The bigram sees only the last letter.** After `beginnin` it sees only `n`; after `n` a space is the most common, so it guesses a space instead of `g`. To do better, the model has to **look back** at the letters before.
2. **When it looks back, it needs to know where each letter sits.** In `bea` and `eba`, `a` sees the same two letters, `b` and `e`; but in `bea` the letter just before `a` is `e`, and in `eba` it is `b`. Without seats, `a` sees "a `b` and an `e`" in both and can't tell which is just before it. The seat vectors (idea 1) make `e` in seat 2 different from `e` in seat 1, so a head can learn "the seat right before me matters most".
3. **Borrowing builds a new vector that mixes the earlier vectors**, with a share for each (its own seat and the ones before, never ahead), adding up to 100%. The output layer gets that mix, which now carries information about the letters before: `bea` and `bja` reach the output layer as different vectors and can get different guesses.

Still open: **how the head picks the shares** (why 70% for `e`). That is part 2.

## Next idea 2: One head, part 2: how the head picks the shares

In part 1 the shares (10% `b`, 70% `e`, 20% `a`) were made up. A head works them out in 3 steps, and two of them are already familiar.

### Step 1: every seat makes a label (key): "what I contain"

Every seat the current one may look at (`b`, `e`, and `a` itself) gets a small vector called its **label** (key): a name tag. With 2 numbers each (**made up** for now):

```
label (key) of b, seat 1 = [0.2, −0.5]
label (key) of e, seat 2 = [1.0,  0.8]
label (key) of a, seat 3 = [0.3,  0.2]
```

### Step 2: the current seat makes a question (query): "what am I looking for?"

`a` in seat 3 is the one guessing, so it makes a **question** (query), also 2 numbers:

```
question (query) of a = [1.0, 1.0]
```

### Step 3: match the question with every label, then softmax

**Match** = multiply number by number, then add: the same calculation as an output row's logit (n1 × w1 + n2 × w2), without a bonus.

```
match with b:  1.0 × 0.2  +  1.0 × (−0.5)  =  0.2 − 0.5  =  −0.3
match with e:  1.0 × 1.0  +  1.0 × 0.8     =  1.0 + 0.8  =   1.8
match with a:  1.0 × 0.3  +  1.0 × 0.2     =  0.3 + 0.2  =   0.5
```

A high match means "this label is what I'm looking for". **Softmax**, as for the output layer, turns the matches into shares that add up to 100%:

| Seat | Match | e^match | share = e^match ÷ 8.4391 |
|---|---:|---:|---|
| b | −0.3 | 0.7408 | 0.7408 ÷ 8.4391 = **8.8%** |
| e | 1.8 | 6.0496 | 6.0496 ÷ 8.4391 = **71.7%** |
| a | 0.5 | 1.6487 | 1.6487 ÷ 8.4391 = **19.5%** |

```
total = 0.7408 + 6.0496 + 1.6487 = 8.4391
```

8.8%, 71.7%, 19.5%: close to the 10 / 70 / 20 of part 1. `e` gets the most because its label matches `a`'s question best. Then part 1 takes over: mix with these shares.

### Who makes what

The question comes from the **current** seat only; there is a label for **every** seat it may look at:

```
current seat (a, seat 3):    makes a QUESTION (query)   "what am I looking for?"
every seat it may look at:   makes a LABEL (key)        "what do I contain?"
   (b in seat 1, e in seat 2, and a itself in seat 3)

share for each seat  =  softmax of ( question of a  matched with  label of that seat )
```

| | Who makes it | Made from | Used for |
|---|---|---|---|
| question (query) | the current seat only | its vector (letter + seat) | matched with every label |
| label (key) | every seat it may look at | each one's vector | match with the question → the share |
| message (value) | every seat it may look at | each one's vector | mixed with the shares → the result |

The question and the label decide **how much** to take from each seat; the message is **what** is taken. (In part 1 the vectors themselves were mixed, to keep it simple. In the model each seat first turns its vector into a **message** (value), and the messages are mixed.)

**In one sentence:** a head looks back and decides how much to borrow from each earlier token. The current token turns its vector (letter + seat) into a question (query); every token it may look at, itself included, turns its vector into a label (key). The question is matched with each label, softmax turns the matches into shares, and the head mixes the tokens' messages (values) with those shares.

Every seat does this as the "current" seat in turn: `e` in seat 2 asks its own question against `b` and `e`, `d` in seat 4 against all four. That is how the model guesses at every seat at once.

### The standard names: QKV

| Our word | Standard name | Letter |
|---|---|---|
| question | **query** | Q |
| label | **key** | K |
| message | **value** | V |

"QKV" means these three small tables and the vectors they make. In code: `q`, `k`, `v`, or `W_q`, `W_k`, `W_v`; ours are named `question`, `label`, `message` in [`common/model.py`](../common/model.py).

### The KV cache: a speed trick built on K and V

Not part of training: a trick for **writing** text one letter at a time.

```
writing "bead":
step 1: read b       → make b's key (K) and value (V)
step 2: read b e     → make e's K and V;  b's are the same as in step 1
step 3: read b e a   → make a's K and V;  b's and e's are the same as before
```

An earlier letter's key and value **never change** when new letters arrive, because a seat only looks back. So instead of recomputing them at every step, they are **kept** in memory and only the new letter's are computed. That memory is the **KV cache**.

- **Q isn't cached:** only the newest letter asks a question, once.
- **The win:** each new letter costs one new K and V, not all of them again.
- **The cost:** memory: every block and every head stores a K and a V for every letter so far.

[vLLM](../vllm/README.md) keeps a KV cache when it serves our model; its main idea, PagedAttention, is a way to manage that memory. With 64 seats it is tiny; for big models with long texts, it is often what fills the GPU.

### What has weights, and how many

The shares and the mixing have **no table**: they are worked out fresh for every piece of text. The weights are in the **three small tables** that make the question (query), the label (key) and the message (value), and in one table after the heads. Each of the three works like the output layer (n1 × w1 + n2 × w2 + …), with no bonus, from the vector size (32) to the head size (8):

```
one table:   8 outputs × 32 inputs = 256 weights   (no bonus)
one head:    3 tables × 256       = 768
4 heads:     4 × 768              = 3,072
```

**Why 8?** The vector has 32 numbers and there are 4 heads: 32 ÷ 4 = 8 each. The 4 heads' results (4 × 8 = 32 numbers) are put side by side, back to 32.

**The projection** (32 × 32 + 32 = **1,056**) blends the 4 heads' results into one vector of 32, which is added onto the seat's own vector.

```
borrowing part of one block = 3,072 (4 heads) + 1,056 (projection) = 4,128
```

In this small example (vectors of 3, question and label of 2), each table would be 2 × 3 = 6 weights.

| | Learned weights? |
|---|---|
| question (query), label (key), message (value) tables | **yes**: 256 each, per head |
| the match (question × label), softmax, shares | **no**: worked out each time |
| the mix (shares × messages) | **no**: worked out each time |
| projection | **yes**: 1,056 |

Of the 12,608 weights in one block, the borrowing part is **4,128**; the rest is the thinking layer (8,352) and the two layer norms (128).

## Next idea 2: One head, part 3: the whole head on `bead` and `deab`, every number

The letter vectors are the real ones from table 1. The seat vectors and the head's three small tables are **made up** with easy numbers; in the real model they all start random and training adjusts them.

### Step 0: the vectors (letter + seat)

| `bead` | Seat | Vector | | `deab` | Seat | Vector |
|---|---|---|---|---|---|---|
| b | 1 | [−2.0055, 0.3784, −1.0345] | | d | 1 | [1.7487, −0.6925, −1.2036] |
| e | 2 | [−1.1279, −0.0594, −2.2169] | | e | 2 | [−1.1279, −0.0594, −2.2169] |
| a | 3 | [2.2269, 1.4873, 0.3007] | | a | 3 | [2.2269, 1.4873, 0.3007] |
| d | 4 | [1.8487, 0.0075, −1.1036] | | b | 4 | [−1.9055, 1.0784, −0.9345] |

(Letter vector + seat vector, from [idea 1](#next-idea-1-seats-position-embedding). `e` and `a` sit in the same seats in both words, so their vectors are the same; seats 1 and 4 differ.)

### Step 1: how one vector becomes a question, a label and a message

Each of the three tables is **the output layer again, only smaller**: 2 rows, each with 3 weights (one per vector number) and no bonus. Each row makes one number, so a table turns **3 numbers in → 2 numbers out**.

**Question (query) table:**

| | weight for n1 | weight for n2 | weight for n3 |
|---|---:|---:|---:|
| row 1 → question number 1 | 0.5 | 0.2 | −0.1 |
| row 2 → question number 2 | 0.1 | 0.4 | 0.3 |

`a`'s vector is [2.2269, 1.4873, 0.3007]:

```
question 1:  2.2269 × 0.5 + 1.4873 × 0.2 + 0.3007 × (−0.1)  =  1.1135 + 0.2975 − 0.0301  =  1.3808
question 2:  2.2269 × 0.1 + 1.4873 × 0.4 + 0.3007 × 0.3     =  0.2227 + 0.5949 + 0.0902  =  0.9078
```

**`a`'s question (query) = [1.3808, 0.9078]**

**Label (key) table** and **message (value) table**: the same, with other weights:

| Label (key) table | weight for n1 | weight for n2 | weight for n3 |
|---|---:|---:|---:|
| label number 1 | 0.3 | −0.2 | 0.4 |
| label number 2 | −0.1 | 0.5 | 0.2 |

| Message (value) table | weight for n1 | weight for n2 | weight for n3 |
|---|---:|---:|---:|
| message number 1 | 0.2 | 0.1 | 0.3 |
| message number 2 | −0.3 | 0.2 | 0.1 |

```
label 1:    2.2269 × 0.3    + 1.4873 × (−0.2) + 0.3007 × 0.4  =  0.6681 − 0.2975 + 0.1203  =  0.4909
label 2:    2.2269 × (−0.1) + 1.4873 × 0.5    + 0.3007 × 0.2  = −0.2227 + 0.7437 + 0.0601  =  0.5811
message 1:  2.2269 × 0.2    + 1.4873 × 0.1    + 0.3007 × 0.3  =  0.4454 + 0.1487 + 0.0902  =  0.6843
message 2:  2.2269 × (−0.3) + 1.4873 × 0.2    + 0.3007 × 0.1  = −0.6681 + 0.2975 + 0.0301  = −0.3405
```

| From `a`'s vector [2.2269, 1.4873, 0.3007] | Through | Result |
|---|---|---|
| question (query) | question table | [1.3808, 0.9078] |
| label (key) | label table | [0.4909, 0.5811] |
| message (value) | message table | [0.6843, −0.3405] |

**Why three tables?** Three different views of the same letter: what it looks for, what it is, what it hands over. Different weights give different numbers from the same vector, so each table can learn its own job.

**Are these weights random at first?** Yes, like every table in the model. PyTorch picks each weight evenly between −1/√(inputs) and +1/√(inputs): −0.577 to 0.577 with 3 inputs (the made-up numbers above are in that range, picked by hand to keep the arithmetic easy), −0.177 to 0.177 with the real model's 32. Training nudges them with the same rule as the output layer (factor × partner): the push travels back from the loss through the mix into the message table, and through the shares into the question and label tables.

**One table per head, shared by every letter and seat.** `a`, `b`, `e` and `d` all go through the same 6 weights; they get different questions only because their vectors differ (as all letters share the same output layer).

### Step 2: in `bead`, `a` (seat 3) asks its question

`a`'s question (query) = **[1.3808, 0.9078]** (step 1).

### Step 3: every seat it may look at makes a label (key)

`a` is in seat 3: it may look at seats 1, 2 and 3 (`b`, `e`, itself), never seat 4 (`d`, the answer).

```
b (seat 1):  label 1 = 0.3 × −2.0055 + (−0.2) × 0.3784 + 0.4 × −1.0345    = −0.6017 − 0.0757 − 0.4138 = −1.0911
             label 2 = −0.1 × −2.0055 + 0.5 × 0.3784   + 0.2 × −1.0345    =  0.2006 + 0.1892 − 0.2069 =  0.1829
e (seat 2):  label 1 = 0.3 × −1.1279 + (−0.2) × −0.0594 + 0.4 × −2.2169   = −0.3384 + 0.0119 − 0.8868 = −1.2132
             label 2 = −0.1 × −1.1279 + 0.5 × −0.0594  + 0.2 × −2.2169   =  0.1128 − 0.0297 − 0.4434 = −0.3603
a (seat 3):  label   = [0.4909, 0.5811]   (step 1)
```

### Step 4: match the question with each label, then softmax

Match = question 1 × label 1 + question 2 × label 2:

```
with b:  1.3808 × −1.0911 + 0.9078 × 0.1829   = −1.5066 + 0.1660 = −1.3406
with e:  1.3808 × −1.2132 + 0.9078 × −0.3603  = −1.6752 − 0.3271 = −2.0023
with a:  1.3808 × 0.4909  + 0.9078 × 0.5811   =  0.6778 + 0.5275 =  1.2054
```

| Seat | Match | e^match | share = e^match ÷ 3.7348 |
|---|---:|---:|---|
| b | −1.3406 | 0.2617 | **7.0%** |
| e | −2.0023 | 0.1350 | **3.6%** |
| a | 1.2054 | 3.3381 | **89.4%** |

```
total = 0.2617 + 0.1350 + 3.3381 = 3.7348
```

With these made-up tables, `a` mostly listens to **itself**. That's expected: tables this random don't know yet what is useful. Training changes them so that `a`'s question matches the label of whatever helps the guess, for example the letter just before.

### Step 5: every seat makes a message (value); mix them with the shares

```
b:  message 1 = 0.2 × −2.0055 + 0.1 × 0.3784 + 0.3 × −1.0345    = −0.4011 + 0.0378 − 0.3104 = −0.6736
    message 2 = −0.3 × −2.0055 + 0.2 × 0.3784 + 0.1 × −1.0345   =  0.6017 + 0.0757 − 0.1035 =  0.5739
e:  message 1 = 0.2 × −1.1279 + 0.1 × −0.0594 + 0.3 × −2.2169   = −0.2256 − 0.0059 − 0.6651 = −0.8966
    message 2 = −0.3 × −1.1279 + 0.2 × −0.0594 + 0.1 × −2.2169  =  0.3384 − 0.0119 − 0.2217 =  0.1048
a:  message   = [0.6843, −0.3405]   (step 1)
```

Mix = share × message, for each number:

```
number 1:  0.0701 × −0.6736 + 0.0361 × −0.8966 + 0.8938 × 0.6843  = −0.0472 − 0.0324 + 0.6116 =  0.5320
number 2:  0.0701 × 0.5739  + 0.0361 × 0.1048  + 0.8938 × −0.3405 =  0.0402 + 0.0038 − 0.3043 = −0.2603
```

**The head's result for `a` in `bead`: [0.5320, −0.2603]**

### Step 6: the same for `a` in `deab`

`a` is still in seat 3 with the same vector, so it makes the **same question** [1.3808, 0.9078]; seat 2 is still `e`. Only seat 1 changed: **`d`** instead of `b`.

```
d (seat 1): vector [1.7487, −0.6925, −1.2036]
   label   = [0.1817, −0.7618]
   message = [−0.0806, −0.7835]
match with d:  1.3808 × 0.1817 + 0.9078 × −0.7618 = 0.2509 − 0.6916 = −0.4407
```

| Seat | `bead`: letter, match, share | `deab`: letter, match, share |
|---|---|---|
| 1 | b, −1.3406, 7.0% | **d, −0.4407, 15.6%** |
| 2 | e, −2.0023, 3.6% | e, −2.0023, 3.3% |
| 3 | a, 1.2054, 89.4% | a, 1.2054, 81.1% |

```
deab mix, number 1:  0.1563 × −0.0806 + 0.0328 × −0.8966 + 0.8109 × 0.6843  = −0.0126 − 0.0294 + 0.5549 =  0.5129
deab mix, number 2:  0.1563 × −0.7835 + 0.0328 × 0.1048  + 0.8109 × −0.3405 = −0.1225 + 0.0034 − 0.2761 = −0.3952
```

| | `a`'s own vector | Head's result |
|---|---|---|
| `a` in **b**e**a**d | [2.2269, 1.4873, 0.3007] | **[0.5320, −0.2603]** |
| `a` in **d**e**a**b | [2.2269, 1.4873, 0.3007] | **[0.5129, −0.3952]** |

The same letter in the same seat, but **a different result**, because a different letter sits before it. Even with random tables, the head passes on "what came before"; training makes it pass on the useful part.

### What happens to the result

These 2 numbers are one head's report. With several heads, their reports are put side by side, and the projection table turns them back into the vector size (3 here, 32 in the real model). That is **added** onto `a`'s own vector, which goes on to the output layer (in the real model, to the thinking layer first).

### The whole head, in one picture

```
each seat:     vector = letter + seat
current seat:  question (query) = question table × its vector
every seat it may look at (itself and earlier):
               label (key)      = label table × its vector
               message (value)  = message table × its vector
shares  = softmax( question · each label )
result  = Σ share × message
```

Two simplifications: these tables give 2 numbers (the real ones give 8), and the real model also divides each match by √8 before softmax, to keep the matches from getting too big.

## From 10 × 10 to the real model

| | This example | The real character model (Step 5 on both books) |
|---|---|---|
| Letters (vocabulary) | 10 | 86 |
| Vector size D | 3 | 32 |
| Table 1, the token embedding | 10 × 3 = 30 | 86 × 32 = 2,752 |
| Table 2, the output layer | 10 × 3 + 10 = 40 | 86 × 32 + 86 = 2,838 |
| The middle (position embeddings, 4 blocks of attention and thinking, layer norms) | none | 52,544 |
| **Total** | **70** | **58,134** |
| Reads back | 1 letter | 64 characters |
| Code | `nn.Embedding(10, 3)`, `nn.Linear(3, 10)`, `F.cross_entropy`, `AdamW(lr=0.01)` | the same, plus the middle |

The BPE model has the same middle and the same D; only the two tables grow, to 586 rows: 586 × 32 = 18,752 and 586 × 32 + 586 = 19,338, for 90,634 in total.
