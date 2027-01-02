# Attention in words: what does "it" mean?

> A plain-words introduction to attention, before the numbers of [two tables at 10 × 10](Embedding-10x10.md#next-idea-2-one-head-part-1-borrowing--mixing-vectors) and [the character model guide, Step 4](README.md). It uses **words** instead of letters, and **made-up numbers** chosen to be easy to read. The real model's numbers have no names like "animal"; they are learned. Every term is in the [Glossary](../GLOSSARY.md).

The sentence:

```
the cat sat on the mat and it ___
```

The next word should be **purred**, not **ripped**, because "it" is the cat. To know that, the model has to **look back** from "it" to "cat". That looking back is **attention**.

| Step | What happens | Result |
|---|---|---|
| 1 | Seats: every word gets a position embedding | the two "the"s are told apart; "the word before me" becomes possible |
| 2 | Borrowing: "it" mixes the vectors of earlier words, with shares that add up to 100% | purred 50% → 94.3% (made-up shares) |
| 3 | Shares from question (query) · label (key), then softmax | cat gets 90.07% |
| 4 | The whole head: mix the messages (values) with those shares | purred **99.9%** |
| 5 | Why a message, and not the word vector itself? | the message passes only what helps |
| 6 | Several heads: purred, purrs, ripped or rips? Head 1 finds "who?" (cat), head 2 "when?" (sat) | purred 25% → 49.97% (one head) → **99.85%** (two heads) |
| 7 | The thinking layer: detectors like "animal AND past" combine the clues | purred **99.99%** |
| 8 | Dropout: in training, switch off a random 10% of the in-between numbers | the gap between training and validation loss 0.40 → 0.12 |
| 9 | One nudge by hand: the answer "purred", passed backwards, moves the question table | cat 12.5% → 44.75%; purred 73.1% → 97.9% |

## Names used here

| Name | What it is |
|---|---|
| **Output layer** | the last table: one row per word (or character) in the vocabulary, each with its own weights; often called **`lm_head`** (in code: `nn.Linear(D, vocab)`) |
| **Logit** (score) | what one row of the output layer gives for the final vector: its weights × the vector's numbers, added up |
| **Probability** (chance) | a logit after softmax; all of them add up to 100% |

## The setup

Each word has a vector of 2 numbers, **[animal, thing]**:

| Seat | Word | Vector [animal, thing] |
|---:|---|---|
| 1 | the | [0, 0] |
| 2 | cat | [1, 0] |
| 3 | sat | [0, 0] |
| 4 | on | [0, 0] |
| 5 | the | [0, 0] |
| 6 | mat | [0, 1] |
| 7 | and | [0, 0] |
| 8 | it | [0, 0] (in Step 4: [1, 1]) |

The output layer, one row per possible next word:

- **purred** row: weights [2, −2] (likes "animal")
- **ripped** row: weights [−2, 2] (likes "thing")

"it" alone, [0, 0]:

```
purred:   2 × 0 + (−2) × 0 = 0      e^0 = 1
ripped:  −2 × 0 +   2  × 0 = 0      e^0 = 1
purred = 1 ÷ (1 + 1) = 50%
```

"it" alone carries no meaning, so the guess is 50/50. That is the bigram's problem: it sees only the last word.

## Step 1: Seats (position embedding)

Before anything else, every word's vector gets a **position embedding** added: one learned vector per seat, from a second table (64 rows in TinyGPT, one per seat of the context).

```
vector in the seat = token embedding (which word) + position embedding (which seat)
```

This tells order ("dog bites man" is not "man bites dog"), tells the two "the"s apart, and makes "the word right before me" possible. It is added **once**, before the first block. The seat vector is the same whatever word sits there: seat 2's position embedding says "I am seat 2", never "I am cat". Which word it is lives in the token embedding. (Worked out with numbers: [Next idea 1 of two tables at 10 × 10](Embedding-10x10.md#next-idea-1-seats-position-embedding).)

In the steps below the seat vectors are left out, so the numbers stay small.

## Step 2: Looking back = borrowing from earlier words

The output layer looks at **one vector**, the one in the last seat. So "it" builds a **new vector**: a **mix** of the earlier words' vectors. Say "it" takes these shares (made up for now; Step 3 shows where they come from):

| Word | Share |
|---|---:|
| cat | 80% |
| mat | 10% |
| it | 10% |
| all the others | 0% |
| **Total** | **100%** |

Mix each number of the vector on its own. The animal number is the **1st** number of each vector (cat [**1**, 0], mat [**0**, 1], it [**0**, 0]); the thing number is the **2nd**:

```
animal:  0.8 × 1 (cat)  +  0.1 × 0 (mat)  +  0.1 × 0 (it)  =  0.8
thing:   0.8 × 0 (cat)  +  0.1 × 1 (mat)  +  0.1 × 0 (it)  =  0.1

"it" after borrowing = [0.8, 0.1]        ← now it looks mostly like "cat"
```

The output layer again:

```
purred:   2 × 0.8 + (−2) × 0.1 =  1.6 − 0.2 =  1.4     e^1.4  = 4.055
ripped:  −2 × 0.8 +   2  × 0.1 = −1.6 + 0.2 = −1.4     e^−1.4 = 0.247
total = 4.055 + 0.247 = 4.302
purred = 4.055 ÷ 4.302 = 94.3%
```

| | "it" vector | purred |
|---|---|---:|
| Alone | [0, 0] | 50% |
| After borrowing | [0.8, 0.1] | **94.3%** |

Two rules:

1. **Only look back.** "it" in seat 8 may borrow from seats 1 to 8, never from seat 9: that is the word it has to guess (the **mask**).
2. **The shares add up to 100%.**

```
new vector = share × word 1 + share × word 2 + …     (only the words up to and including itself)
```

## Step 3: How "it" picks the shares: question (query) and label (key)

- Every word shows a **label** (key): "this is what I am".
- The current word asks a **question** (query): "this is what I am looking for".
- **Match = question · label**: multiply number by number and add up, the same as an output row's logit.
- **Softmax** turns the matches into shares.

Both come from learned tables, shown in Step 4. Here, the question of "it" is **[4, 0]**, "I am looking for an animal", and the labels are cat [1, −1] ("animal, not a thing") and mat [−1, 1] ("a thing, not an animal"); every other word's label is [0, 0].

| Word | Label | Match = 4 × 1st + 0 × 2nd |
|---|---|---:|
| cat | [1, −1] | 4 × 1 + 0 × (−1) = **4** |
| mat | [−1, 1] | 4 × (−1) + 0 × 1 = **−4** |
| it | [0, 0] | **0** |
| the, sat, on, the, and | [0, 0] | **0** |

Softmax:

```
cat:   e^4  = 54.598
mat:   e^−4 =  0.018
6 others (the, sat, on, the, and, it):  e^0 = 1 each  →  6
total = 54.598 + 0.018 + 6 = 60.616

cat        = 54.598 ÷ 60.616 = 90.07%
mat        =  0.018 ÷ 60.616 =  0.03%
each other =      1 ÷ 60.616 =  1.65%
```

A good question gives cat the big share. Training is what makes the question good: every time the answer is "purred", the nudges move the tables so that "it" asks more for animals.

## Step 4: The whole head: question (query), label (key), message (value)

Every word makes **three things** from its own vector, each with its **own table**:

| Name | Who uses it | Job | Plain words |
|---|---|---|---|
| **Question (query)** | the current word ("it") | to search | "what am I looking for?" |
| **Label (key)** | every word it may look at | to be found | "this is what I am" |
| **Message (value)** | every word it may look at | to be handed over | "if you pick me, this is what I give you" |

**The label decides who gets picked; the message is what gets passed.** Like a library: the title on the spine is how you find the book, the pages inside are what you take home.

### How a table turns a vector into a new vector

A table is a few rows stacked. Each row works like a row of the output layer: it multiplies the vector by its own weights, adds up, and gives **one number**. Two rows give two numbers: the new vector.

```
row × vector = row's 1st weight × vector's 1st number  +  row's 2nd weight × vector's 2nd number
```

The three tables (made up; in the real model they start random and are filled by training):

| Table | Row 1 | Row 2 |
|---|---|---|
| Question (query) | [2, 2] | [0, 0] |
| Label (key) | [1, −1] | [−1, 1] |
| Message (value) | [2, 0] | [0, 1] |

One change to the setup: "it" is now **[1, 1]**, "could be an animal or a thing". A question made from [0, 0] would be [0, 0] (anything × 0 = 0). On its own, "it" is still 50/50: purred 2 × 1 + (−2) × 1 = 0, ripped −2 × 1 + 2 × 1 = 0.

### A. The question of "it" [1, 1]

```
row 1 [2, 2]:   2 × 1 + 2 × 1 = 4
row 2 [0, 0]:   0 × 1 + 0 × 1 = 0
question = [4, 0]          "I am looking for an animal"
```

### B. The label of every word

```
cat [1, 0]:  row 1 [1, −1]:    1 × 1 + (−1) × 0 =  1
             row 2 [−1, 1]:  (−1) × 1 +   1 × 0 = −1      label = [1, −1]

mat [0, 1]:  row 1 [1, −1]:    1 × 0 + (−1) × 1 = −1
             row 2 [−1, 1]:  (−1) × 0 +   1 × 1 =  1      label = [−1, 1]

it [1, 1]:   row 1 [1, −1]:    1 × 1 + (−1) × 1 =  0
             row 2 [−1, 1]:  (−1) × 1 +   1 × 1 =  0      label = [0, 0]

the, sat, on, the, and [0, 0]:  every row gives 0          label = [0, 0]
```

### C and D. Match and softmax

The same as Step 3: matches cat 4, mat −4, all others 0; shares **cat 90.07%**, mat 0.03%, each other 1.65%.

### E. The message of every word

```
cat [1, 0]:  row 1 [2, 0]:  2 × 1 + 0 × 0 = 2
             row 2 [0, 1]:  0 × 1 + 1 × 0 = 0      message = [2, 0]

mat [0, 1]:  row 1 [2, 0]:  2 × 0 + 0 × 1 = 0
             row 2 [0, 1]:  0 × 0 + 1 × 1 = 1      message = [0, 1]

it [1, 1]:   row 1 [2, 0]:  2 × 1 + 0 × 1 = 2
             row 2 [0, 1]:  0 × 1 + 1 × 1 = 1      message = [2, 1]

the, sat, on, the, and [0, 0]:                     message = [0, 0]
```

### F. Mix: share × message, added up

```
1st:  0.9007 × 2 (cat) + 0.0003 × 0 (mat) + 0.0165 × 2 (it) = 1.8014 + 0 + 0.0330 = 1.834
2nd:  0.9007 × 0 (cat) + 0.0003 × 1 (mat) + 0.0165 × 1 (it) = 0 + 0.0003 + 0.0165 = 0.017
(the other words' messages are [0, 0], so they add 0)

new "it" = [1.834, 0.017]
```

### G. The output layer

```
purred logit:   2 × 1.834 + (−2) × 0.017 =  3.635     e^3.635  = 37.91
ripped logit:  −2 × 1.834 +   2  × 0.017 = −3.635     e^−3.635 = 0.026
purred = 37.91 ÷ (37.91 + 0.026) = 99.9%
```

From **50% to 99.9%**.

For comparison, with an untrained question [0, 0] every match is 0, every word gets 1 ÷ 8 = 12.5%, and the mix is [(2 + 2) ÷ 8, (1 + 1) ÷ 8] = [0.5, 0.25]: purred logit 2 × 0.5 − 2 × 0.25 = 0.5, purred e^0.5 ÷ (e^0.5 + e^−0.5) = 1.6487 ÷ 2.2552 = 73.1%. The question is what makes the shares sharp.

### Who did what

| Step | What happens | Result |
|---|---|---|
| A | "it" asks: question table × "it" | [4, 0], "I want an animal" |
| B | every word labels itself: label table × word | cat [1, −1], mat [−1, 1] |
| C | question · each label | cat 4, mat −4, others 0 |
| D | softmax | cat 90.07% |
| E | every word prepares a message: message table × word | cat [2, 0] |
| F | 90% of cat's message + small bits of the others | "it" = [1.834, 0.017] |
| G | the output layer | **purred 99.9%** |

```
question · label  →  softmax  →  shares  →  shares × messages, added up  →  new vector
   (who to pick)                                (what to take)
```

Only the three tables have weights. The match, the softmax and the mix are plain arithmetic, with nothing to learn. The three tables are trained like everything else: the same questions and answers from the book, the same loss, the same nudges.

## Step 5: Why a message, and not the word vector itself?

### The shares alone are not enough

The shares are only percentages, one per seat:

```
seat:   1      2      3      4      5      6      7      8
share: 1.65%  90.07% 1.65%  1.65%  1.65%  0.03%  1.65%  1.65%
```

They say "take 90% from seat 2", not **what** is in seat 2. In "the **mat** sat on the **cat** and it", the big share goes to seat 6 instead. Percentages alone can't tell the output layer that both mean "cat". And the output layer needs a vector of fixed size (2 numbers here, 32 in TinyGPT), while the list of shares grows with the sentence (8 words, 8 shares; 64 words, 64 shares).

The seat doesn't say it either: seat 2's position embedding is the same in both sentences (made up, [0.1, 0.3]):

| Sentence | Word in seat 2 | Token embedding | + seat 2 | = vector in seat 2 |
|---|---|---|---|---|
| "the **cat** sat …" | cat | [1, 0] | [0.1, 0.3] | [1.1, 0.3] |
| "the **mat** sat …" | mat | [0, 1] | [0.1, 0.3] | [0.1, 1.3] |

The shares are *computed from* the content (the labels come from the vectors), but softmax squeezes everything into one percentage per seat, and "cat" is no longer in that number. So the head goes back to the seats and takes the content: share × message.

### Mixing the word vectors directly works, less well

With the same shares, mixing the raw vectors (cat [1, 0], mat [0, 1], it [1, 1]):

```
1st:  0.9007 × 1 (cat) + 0.0003 × 0 (mat) + 0.0165 × 1 (it) = 0.917
2nd:  0.9007 × 0 (cat) + 0.0003 × 1 (mat) + 0.0165 × 1 (it) = 0.017
purred logit = 2 × 0.917 − 2 × 0.017 = 1.801      e^1.801 = 6.055, e^−1.801 = 0.165
purred = 6.055 ÷ 6.220 = 97.3%
```

| What "it" takes with its shares | purred |
|---|---:|
| Nothing, the shares only | can't work |
| share × word vector | 97.3% |
| share × message | **99.9%** |

### Three reasons for a separate message table

1. **It passes on only what helps.** The word vector is token + seat. Cat in seat 2 is [1, 0] + [0.1, 0.3] = [1.1, 0.3]. The 0.3 is seat information: useful for *finding* cat, but passed on raw it lands in the "thing" number and pushes toward ripped: purred logit from cat's raw vector 2 × 1.1 + (−2) × 0.3 = 2.2 − 0.6 = 1.6 instead of 2.0. The message table can learn to turn the useful parts up and the rest down.
2. **The label and the message have different jobs.** The label must be good at being found; the message must be good at helping the output layer. Separate tables let training tune each on its own.
3. **Each head wants something different from the same word.** TinyGPT has 4 heads per block, all reading the same 32-number vectors. With raw vectors every head would hand over the same 32 numbers; with messages, each head has its own message table and passes only the 8 numbers it cares about. 4 heads × 8 = 32, the model's size again.

| | Word vector | Message |
|---|---|---|
| Made by | token + seat tables | the head's own message table |
| The same for every head? | yes | no, each head makes its own |
| Can drop parts that don't help? | no | yes, training learns what to pass |

**The word vector is everything about the word. The message is the part this head decided is worth passing on.**

## Step 6: Several heads: purred, purrs, ripped or rips?

### The problem: one head looks one way

Make the guess harder: now there are **4** possible next words.

| | past | now |
|---|---|---|
| **animal** | purred | purrs |
| **thing** | ripped | rips |

"it" needs **two clues**:

- **Who?** cat or mat → purr or rip. The clue is in **cat**.
- **When?** past or now → purred or purrs. The clue is in **sat** (past).

One head has **one question**, and its shares add up to 100%: if it gives 90% to cat, only 10% is left for sat. It can't look hard at both. **The fix: 2 heads**, each with its **own** question, label and message tables, so each looks for its own clue.

### The setup (made-up numbers)

Vectors now have 4 numbers, **[animal, thing, past, now]**:

| Word | Vector |
|---|---|
| cat | [1, 0, 0, 0] |
| sat | [0, 0, 1, 0] |
| mat | [0, 1, 0, 0] |
| it | [1, 1, 0, 0] |
| the, on, the, and | [0, 0, 0, 0] |

The output layer, one row per word:

| Word | Weights [animal, thing, past, now] |
|---|---|
| purred | [2, −2, 2, −2] |
| purrs | [2, −2, −2, 2] |
| ripped | [−2, 2, 2, −2] |
| rips | [−2, 2, −2, 2] |

"it" alone, [1, 1, 0, 0]: purred's logit is 2×1 − 2×1 + 0 + 0 = 0, and the same for all 4 words, so each gets **25%**.

### Head 1: "who?"

The same tables as Step 4, reading only the animal and thing numbers (each row gets two extra 0 weights for past and now). The same result: question [4, 0], cat gets **90.07%**, and head 1 brings back **[1.834, 0.017]** for "it".

### Head 2: "when?"

Its own tables read the past and now numbers:

| Table | Row 1 | Row 2 |
|---|---|---|
| Question | [2, 2, 0, 0] | [0, 0, 0, 0] |
| Label | [0, 0, 1, 1] ("am I a time word?") | [0, 0, 0, 0] |
| Message | [0, 0, 2, 0] (passes past) | [0, 0, 0, 2] (passes now) |

**A. The question of "it"** [1, 1, 0, 0]:

```
row 1:  2×1 + 2×1 + 0×0 + 0×0 = 4
row 2:  0
question = [4, 0]
```

**B. The labels:**

```
sat [0, 0, 1, 0]:  row 1:  0×0 + 0×0 + 1×1 + 1×0 = 1     label = [1, 0]
cat [1, 0, 0, 0]:  row 1:  0×1 + 0×0 + 1×0 + 1×0 = 0     label = [0, 0]
every other word:                                         label = [0, 0]
```

**C and D. Match and softmax:**

```
sat:  4×1 + 0×0 = 4      e^4 = 54.598
7 others:  match 0       e^0 = 1 each  →  7
total = 61.598

sat = 54.598 ÷ 61.598 = 88.64%        each other = 1.62%
```

**E and F. Messages and mix:**

```
sat's message:  row 1: 0×0 + 0×0 + 2×1 + 0×0 = 2,   row 2: 0      →  [2, 0]
every other word's message: [0, 0]

mix:  0.8864 × 2 = 1.773,  and 0      →  head 2 brings back [1.773, 0] for "it"
```

### Join the heads, then add

What each head brings back is only the **borrowed part** for "it", not yet its new vector:

```
head 1 for "it":  90.07% × cat's message [2, 0]  +  1.65% × it's message [2, 1]  + …  =  [1.834, 0.017]
head 2 for "it":  88.64% × sat's message [2, 0]  + …                                  =  [1.773, 0]

side by side:  [1.834, 0.017, 1.773, 0]      (2 heads × 2 numbers = 4 = the vector's size)
```

In the real model a learned table, the **projection** (32 × 32 in TinyGPT), blends the joined result first; here it passes through unchanged. Then the result is **added** to "it"'s own vector:

```
  it's own vector:        [1,     1,     0,     0]
+ borrowed (head 1, 2):   [1.834, 0.017, 1.773, 0]
= new "it":               [2.834, 1.017, 1.773, 0]
```

### The output layer

```
purred:   2×2.834 − 2×1.017 + 2×1.773 − 2×0  =  5.668 − 2.034 + 3.546  =   7.181    e^7.181  = 1313.8
purrs:    2×2.834 − 2×1.017 − 2×1.773 + 2×0  =  5.668 − 2.034 − 3.546  =   0.090    e^0.090  =    1.094
ripped:  −2×2.834 + 2×1.017 + 2×1.773 − 2×0  = −5.668 + 2.034 + 3.546  =  −0.090    e^−0.090 =    0.914
rips:    −2×2.834 + 2×1.017 − 2×1.773 + 2×0  = −5.668 + 2.034 − 3.546  =  −7.181    e^−7.181 =    0.001
total = 1315.8

purred = 1313.8 ÷ 1315.8 = 99.85%
```

### Result

| What "it" used | purred | purrs | ripped | rips |
|---|---:|---:|---:|---:|
| nothing | 25% | 25% | 25% | 25% |
| head 1 only (who?) | 49.97% | 49.97% | 0.03% | 0.03% |
| **head 1 + head 2** (who? + when?) | **99.85%** | 0.08% | 0.07% | 0.00% |

With head 1 alone the model knows it's **the cat**, but purred and purrs tie. Head 2 adds **"past"**, and that settles it.

- Each head has **its own 3 tables**, so it asks its own question and finds its own clue.
- The heads' results go **side by side**, the **projection** blends them, and the result is **added** to the vector.
- **Nobody assigns the jobs**; training finds them. In the real model, on `Alice wa`, one head looked at the `w` and another at the space ([the character model guide, Step 4.7a](README.md#47a-several-attentions-at-once-heads)).
- **Every word does this, not only "it".** Each seat asks its own question, because in training every seat guesses its own next word ("cat" guesses "sat", "sat" guesses "on" …). "cat" can only look back at "the" and itself.

TinyGPT has **4 heads** per block, each bringing back **8** numbers: 4 × 8 = 32.

## Step 7: The thinking layer: "animal AND past"

After attention (Step 6), "it" = **[2.834, 1.017, 1.773, 0]** in [animal, thing, past, now]. It has borrowed "animal" from cat and "past" from sat, but only as **two separate numbers side by side**. What decides the word is the **combination**: animal **and** past → purred; thing **and** past → ripped. The thinking layer adds **detectors** that fire only when both clues are there.

### One detector

A detector is a row of weights plus a bonus number, followed by a **switch (ReLU)**: negative → 0, positive stays.

**Detector 1, "animal AND past":** weights [1, 0, 1, 0], bonus −1. With clean 0/1 inputs:

| animal | past | 1×animal + 1×past − 1 | after ReLU |
|---:|---:|---|---:|
| 1 | 1 | 1 + 1 − 1 = 1 | **1** (fires) |
| 1 | 0 | 1 + 0 − 1 = 0 | 0 |
| 0 | 1 | 0 + 1 − 1 = 0 | 0 |
| 0 | 0 | 0 + 0 − 1 = −1 | 0 |

It fires **only when both** are there: the bonus −1 is the bar to clear, and ReLU cuts off everything below it.

### The three moves (made-up tables)

**0. Layer norm first** (as before every room):

```
[2.834, 1.017, 1.773, 0]  →  [1.377, −0.375, 0.354, −1.356]
```

**1. Spread out into 3 detectors** (TinyGPT has 128):

| Detector | Weights | Bonus | Calculation | After ReLU |
|---|---|---:|---|---:|
| 1: animal AND past | [1, 0, 1, 0] | −1 | 1.377 + 0.354 − 1 = **0.731** | **0.731** |
| 2: thing AND past | [0, 1, 1, 0] | −1 | −0.375 + 0.354 − 1 = −1.021 | 0 |
| 3: animal AND now | [1, 0, 0, 1] | −1 | 1.377 − 1.356 − 1 = −0.979 | 0 |

**2. Squeeze back to 4 numbers**, with a second table: one row per vector number, one weight per detector:

| Output number | Weights [d1, d2, d3] | Calculation |
|---|---|---|
| animal | [1, 0, 1] | 1×0.731 + 0×0 + 1×0 = **0.731** |
| thing | [0, 1, 0] | 0 |
| past | [1, 1, 0] | 1×0.731 + 1×0 + 0×0 = **0.731** |
| now | [0, 0, 1] | 0 |

**3. Add it to the vector** (adding back, as after attention):

```
  it after attention:   [2.834, 1.017, 1.773, 0]
+ thinking layer:       [0.731, 0,     0.731, 0]
= it after the block:   [3.565, 1.017, 2.504, 0]
```

### The output layer

```
purred:   2×3.565 − 2×1.017 + 2×2.504 − 2×0  =  7.130 − 2.034 + 5.008  =   10.103    e^10.103  = 24,425
purrs:    2×3.565 − 2×1.017 − 2×2.504 + 2×0  =  7.130 − 2.034 − 5.008  =    0.088    e^0.088   =      1.092
ripped:  −2×3.565 + 2×1.017 + 2×2.504 − 2×0  =                             −0.088    e^−0.088  =      0.916
rips:    −2×3.565 + 2×1.017 − 2×2.504 + 2×0  =                            −10.103    e^−10.103 ≈      0.000
total = 24,427.3
purred = 24,425 ÷ 24,427.3 = 99.99%
```

| What "it" used | purred |
|---|---:|
| nothing | 25% |
| attention, 1 head | 49.97% |
| attention, 2 heads | 99.85% |
| **+ thinking layer** | **99.99%** |

- **Attention collects** the clues (animal from cat, past from sat).
- **The thinking layer combines** them: detectors like "animal AND past"; ReLU makes the AND possible.
- It works on **each word on its own**, no looking back.

| Part | This example | TinyGPT |
|---|---|---|
| Spread out | 3 detectors × 4 + 3 bonus = 15 | 128 × 32 + 128 = 4,224 |
| Squeeze back | 4 × 3 + 4 bonus = 16 | 32 × 128 + 32 = 4,128 |
| **Thinking layer** | **31** | **8,352** |

In TinyGPT nobody designs the detectors: 128 of them start random, and training nudges them until they find useful combinations.

## Step 8: Dropout: switching off random numbers, in training only

A model can get **too good at the training text**: it remembers exact details of the book instead of patterns that work on new text. Real runs: without dropout, training loss 1.196 but validation loss 1.591, a **gap of 0.40**, and the validation loss was getting worse.

**The idea:** in every training round, switch off **10%** of the numbers at random (set them to 0), a different 10% each round. No single number can carry an answer alone, because it might be gone, so the model learns **backup routes**. Like a team where a random member is absent each day: everyone learns to cover.

**On the cat example** (25% instead of 10%, so it shows on 4 numbers): the thinking layer's result for "it" was [0.731, 0, 0.731, 0]. Say number 1 is switched off this round:

```
before:     [0.731, 0, 0.731, 0]
switched:   [0,     0, 0.731, 0]             ← "animal" from the thinking layer is gone this round
scale up:   ÷ (1 − 0.25) = × 1.333  →  [0, 0, 0.975, 0]   (the total stays about the same size on average)
```

This round the model must get "animal" from somewhere else, for example head 1's message from cat, so training makes both routes strong.

**Three things that are easy to get wrong:**

1. **Random single numbers, not a whole column.** Each number gets its own coin flip (10% chance). In one round "it" might lose number 3 while "cat" keeps its number 3:

   ```
   (made-up, ✗ = switched off this round)
           #1     #2     #3     #4
   cat     1.0    0.2    ✗      0.5
   sat     ✗      0.1    0.9    0.3
   it      2.8    ✗      1.7    0.0
   ```

2. **We only choose the rate (10%)**; PyTorch picks which numbers, every round. One TinyGPT round has 32 chunks × 64 seats × 32 numbers = 65,536 numbers at each dropout spot; about 6,554 of them are switched off, each by chance.
3. **In-between numbers, never weights.** The learned tables stay whole; what is zeroed is the numbers flowing through in that round (vectors, shares, results). Next round everything is back.

| Where in TinyGPT | What gets switched off |
|---|---|
| After token + position embedding | some of the starting vector's numbers |
| Attention shares (points) | some shares, so a head can't rely on one single word |
| After the projection | some of the heads' blended result |
| End of the thinking layer | some of the thinking layer's result |

**Only in training** (`model.train()`). Off when measuring the loss or writing (`model.eval()`), and we also switched it off for fine-tuning and RL (`dropout_off`), which need exact recall. **Weights: 0**: nothing to learn.

| Real runs | Training loss | Validation loss | Gap |
|---|---:|---:|---:|
| Without dropout (20,000 rounds) | 1.196 | 1.591 | 0.40 |
| With dropout 0.1 (20,000 rounds) | 1.422 | **1.546** (best) | **0.12** |

It learns more slowly (it needed 20,000 rounds), but generalises better.

## Step 9: How training nudges the attention tables: one nudge by hand

Start the one-head example of Step 4 with an **untrained question table** (all 0) and nudge **only that table** once. (Made-up tables; every number below also comes out of PyTorch's `loss.backward()`.)

**Before:** question of "it" = [0, 0], all matches 0, every word gets 12.5%, mix = [(2 + 2) ÷ 8, (1 + 1) ÷ 8] = [0.5, 0.25], logits purred 0.5 and ripped −0.5: **purred 73.1%**, loss −log(0.731) = **0.313**. "it" looks at every word equally.

**The nudge: pass the blame backwards, one link at a time.** The answer is "purred"; at each link ask "which way should this move to raise purred?"

**1. Output layer → the mixed vector.** The bigram's rule, target − probability:

```
purred: 1 − 0.731 = +0.269        ripped: 0 − 0.269 = −0.269
direction for the mix = 0.269 × [2, −2] + (−0.269) × [−2, 2] = [0.538, −0.538] + [0.538, −0.538] = [1.076, −1.076]
                                                                        → "more animal, less thing"
```

**2. The mix → each word's share:** how much does each message point that way?

```
cat [2, 0]:  2×1.076 + 0×(−1.076) =  2.151    helps a lot
mat [0, 1]:  0×1.076 + 1×(−1.076) = −1.076    hurts
it  [2, 1]:  2×1.076 + 1×(−1.076) =  1.076    helps a bit
the others [0, 0]:                   0
```

**3. Shares → matches.** Softmax: a word's match should rise if it helps **more than the average**:

```
average help = 0.125 × (2.151 − 1.076 + 1.076 + 0 × 5) = 0.269
cat:  0.125 × (2.151 − 0.269)  =  0.235     raise
mat:  0.125 × (−1.076 − 0.269) = −0.168     lower
it:   0.125 × (1.076 − 0.269)  =  0.101
each other: 0.125 × (0 − 0.269) = −0.034
```

**4. Matches → the question.** match = question · label, so the question moves toward the labels to raise:

```
0.235 × cat's label [1, −1] + (−0.168) × mat's label [−1, 1]   (the other labels are [0, 0])
= [0.235, −0.235] + [0.168, −0.168] = [0.403, −0.403]      → "look more for cat's label"
```

**5. Question → the question table.** question = table × "it" [1, 1], so each weight moves by its row's direction × the number of "it" it multiplies: row 1 [0.403, 0.403], row 2 [−0.403, −0.403].

**The nudge** (step size 1, made up so the change is easy to see): new = old + step × direction → row 1 **[0.403, 0.403]**, row 2 **[−0.403, −0.403]**.

**After: check it.**

```
question of "it":  row 1: 0.403 + 0.403 = 0.807    row 2: −0.807     →  [0.807, −0.807]
matches:           cat  0.807 + 0.807 = 1.614    mat  −1.614    others 0
softmax:           cat e^1.614 = 5.021   mat e^−1.614 = 0.199   6 others × 1 = 6   total 11.220
                   cat 44.75%   mat 1.78%   each other 8.91%
mix:               1st: 0.4475×2 (cat) + 0.0891×2 (it) = 1.073     2nd: 0.0178×1 (mat) + 0.0891×1 (it) = 0.107
purred logit = 2×1.073 − 2×0.107 = 1.933   →  purred 97.9%, loss 0.021
```

| | Before | After 1 nudge |
|---|---:|---:|
| cat's share | 12.5% | **44.75%** |
| mat's share | 12.5% | 1.78% |
| purred | 73.1% | **97.9%** |
| loss | 0.313 | 0.021 |

**Nobody told it "look at cat".** The answer "purred", passed backwards, moved the question toward cat's label.

**In a real round:** every table moves at once (question, label and message tables, the output layer, the embeddings, the thinking layer, the layer norms); the direction is averaged over every question in the batch (32 chunks × 64 seats) and the step is AdamW. Passing the blame backwards is **backpropagation**: `loss.backward()` does links 1–5 for all 58,134 weights, and `optimizer.step()` makes the nudge.

## Next

- The same head, with real PyTorch numbers on 10 letters: [two tables at 10 × 10, Next idea 2](Embedding-10x10.md#next-idea-2-one-head-part-1-borrowing--mixing-vectors).
- The real trained model on `Alice wa`: [the character model guide, Step 4](README.md).
