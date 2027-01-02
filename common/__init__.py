"""Code shared by the character model, the BPE model and the vLLM export.

    common.config   which books and Q&A files a run uses (configs/*.toml), and where its models go
    common.data     reading books, train/validation split, random batches
    common.model    the tiny GPT itself (heads, blocks, output layer), saving and loading it
    common.qa       the Question/Answer format, reading Q&A files, tidying a typed question

Nothing in here knows about characters or BPE: a tokenizer is passed in as an `encode` function.
"""
