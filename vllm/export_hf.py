"""Step 8: export the tiny GPT as a standard Hugging Face GPT-2 model, so vLLM can serve it.

Serving, see vllm/README.md.

    uv run --with safetensors --with numpy vllm/export_hf.py --config configs/luna-ctx128.toml
    uv run --with safetensors --with numpy --with "tokenizers==0.23.3" vllm/export_hf.py --config configs/luna-bpe.toml   # the version in the vLLM image

Writes hf_models/<run>/rl/ (step 7) and hf_models/<run>/finetuned/ (step 6), each with
config.json, model.safetensors, tokenizer.json, tokenizer_config.json, generation_config.json.
(A run without RL gets only finetuned/.)

vLLM knows GPT-2, but not our TinyGPT, and its CPU attention needs heads of at least 32 numbers
(ours have 8). So we rewrite the SAME model, exactly, in GPT-2's shape:

  1. Each head: 8 → 32 numbers, the extra 24 are zeros. Zeros add nothing to a dot product,
     so every match is the same. GPT-2 divides by √32 instead of √8, so the question
     weights are multiplied by √32 ÷ √8 = 2 to cancel it.
  2. GPT-2 needs vector size = heads × head size = 4 × 32 = 128, so vectors grow 32 → 128.
     The 96 extra numbers always hold the AVERAGE of the real 32. Then LayerNorm's average
     is unchanged and its spread is exactly ¼ of before (32 real of 128), which we undo
     (epsilon ÷ 4, scale ÷ 2). Every real number comes out exactly as before.
  3. Our output layer has a bias, GPT-2's output layer has none. After the final LayerNorm one
     extra number is a constant 1, and the output layer's bias becomes its weight: w · 1 = bias.
"""

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from common.bpe import BPE, CHUNK_RE
from common.config import HF_MODELS, ROOT, load_run, parser
from common.model import BLOCKS, HEADS, THINK, D, TinyGPT, load_checkpoint
from common.qa import find_names

HEAD = D // HEADS            # 8: our head size
GPT2_HEAD = 32               # the smallest head size vLLM's CPU attention supports
WIDE = HEADS * GPT2_HEAD     # 128: GPT-2's vector size
EPS = 1e-5                   # nn.LayerNorm's default epsilon
ONE = D                      # the extra number that is a constant 1 after the final LayerNorm

# The chat template: the same tidy-up as step6_chat.py's tidy(), step by step: straight ',
# names with their capitals back (fix_names), capital first letter, "?" at the end.
# Then the training format. Only the last user message is used: the model has no memory.
# Jinja has no "break" and a for loop forgets its own "set", so the namespace (ns) carries q.
def chat_template(names: list[str], answer_start: str = "Answer: ") -> str:
    """answer_start: "Answer: " for the character model; "Answer:" for BPE, whose first answer piece brings its own space."""
    return (
        "{%- set q = (messages | selectattr('role', 'equalto', 'user') | list | last)['content'] | trim -%}"
        "{%- set q = q | replace('’', \"'\") -%}"
        "{%- set ns = namespace(q=q, start=0) -%}"
        "{%- for name in " + json.dumps(names) + " -%}"
        "{%- set ns.start = 0 -%}"
        "{%- for _ in range(3) -%}"
        "{%- set i = ns.q.lower().find(name.lower(), ns.start) -%}"
        "{%- if i >= 0 -%}"
        "{%- set n = name | length -%}"
        "{%- set before = ns.q[i - 1:i] if i > 0 else ' ' -%}"
        "{%- set after = ns.q[i + n:i + n + 1] or ' ' -%}"
        "{%- if not before.isalpha() and not after.isalpha() -%}"
        "{%- set ns.q = ns.q[:i] ~ name ~ ns.q[i + n:] -%}"
        "{%- endif -%}"
        "{%- set ns.start = i + n -%}"
        "{%- else -%}{%- set ns.start = 1000000 -%}"
        "{%- endif -%}"
        "{%- endfor -%}"
        "{%- endfor -%}"
        "{%- set q = ns.q -%}"
        "{%- if q[-1:] in ['.', '!'] -%}{%- set q = q[:-1] -%}{%- endif -%}"
        "{%- if q[-1:] != '?' -%}{%- set q = q + '?' -%}{%- endif -%}"
        "Question: {{ q[:1] | upper }}{{ q[1:] }}\n" + answer_start
    )


def widen_rows(w: torch.Tensor) -> torch.Tensor:
    """(…, 32) → (…, 128): the 96 extra numbers = the average of the real 32."""
    return torch.cat([w, w.mean(-1, keepdim=True).expand(*w.shape[:-1], WIDE - D)], -1)


def widen_out(w: torch.Tensor, b: torch.Tensor):
    """A layer that ADDS 32 numbers to the vector: also add their average to the 96 extra ones.
    w: (32, n_in) torch layout, b: (32,) → (128, n_in), (128,)"""
    return widen_rows(w.T).T, widen_rows(b)


def layer_norm(ln: torch.nn.LayerNorm, final: bool = False):
    """Spread over 128 = ¼ of the spread over 32 (with epsilon ÷ 4), so (x − avg) ÷ spread
    is 2× bigger: halve the scale. The 96 extra outputs are (avg − avg) × scale + shift = shift."""
    weight = torch.zeros(WIDE)
    bias = torch.zeros(WIDE)
    weight[:D] = ln.weight / 2
    bias[:D] = ln.bias
    if final:
        bias[ONE] = 1.0            # the constant 1 that carries the output layer's bias
    return weight, bias


def convert(model: TinyGPT) -> dict[str, torch.Tensor]:
    """Our weights → GPT-2 weights. GPT-2 stores its layers as (inputs, outputs): the .T below."""
    sd = {
        "transformer.wte.weight": widen_rows(model.token_table.weight),
        "transformer.wpe.weight": widen_rows(model.position_table.weight),
    }
    scale = (GPT2_HEAD / HEAD) ** 0.5                       # √32 ÷ √8 = 2
    for n, block in enumerate(model.blocks):
        p = f"transformer.h.{n}."
        sd[p + "ln_1.weight"], sd[p + "ln_1.bias"] = layer_norm(block.rescale1)
        sd[p + "ln_2.weight"], sd[p + "ln_2.bias"] = layer_norm(block.rescale2)
        qkv = torch.zeros(3 * WIDE, WIDE)                   # torch layout: (outputs, inputs)
        for h, head in enumerate(block.heads):
            for part, (layer, mult) in enumerate([(head.question, scale), (head.label, 1.0), (head.message, 1.0)]):
                start = part * WIDE + h * GPT2_HEAD
                qkv[start : start + HEAD, :D] = layer.weight * mult
        sd[p + "attn.c_attn.weight"] = qkv.T
        sd[p + "attn.c_attn.bias"] = torch.zeros(3 * WIDE)
        proj = torch.zeros(D, WIDE)                          # read head h's 8 numbers from seat h·32
        for h in range(HEADS):
            proj[:, h * GPT2_HEAD : h * GPT2_HEAD + HEAD] = block.projection.weight[:, h * HEAD : (h + 1) * HEAD]
        w, b = widen_out(proj, block.projection.bias)
        sd[p + "attn.c_proj.weight"], sd[p + "attn.c_proj.bias"] = w.T, b
        spread, squeeze = block.thinking[0], block.thinking[2]
        fc = torch.zeros(THINK, WIDE)
        fc[:, :D] = spread.weight
        sd[p + "mlp.c_fc.weight"], sd[p + "mlp.c_fc.bias"] = fc.T, spread.bias.clone()
        w, b = widen_out(squeeze.weight, squeeze.bias)
        sd[p + "mlp.c_proj.weight"], sd[p + "mlp.c_proj.bias"] = w.T, b
    sd["transformer.ln_f.weight"], sd["transformer.ln_f.bias"] = layer_norm(model.rescale_final, final=True)
    head = torch.zeros(model.output_layer.weight.shape[0], WIDE)
    head[:, :D] = model.output_layer.weight
    head[:, ONE] = model.output_layer.bias                         # bias × 1
    sd["lm_head.weight"] = head
    return {k: v.detach().contiguous().float() for k, v in sd.items()}


def tokenizer_json(char_to_id: dict[str, int]) -> dict:
    """One character = one token, IDs exactly as our char_to_id. Decoding glues them back together."""
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [],
        "normalizer": None,
        "pre_tokenizer": {"type": "Split", "pattern": {"Regex": "[\\s\\S]"}, "behavior": "Isolated", "invert": False},
        "post_processor": None,
        "decoder": {"type": "Fuse"},
        "model": {"type": "WordLevel", "vocab": char_to_id, "unk_token": "?"},
    }


def bpe_tokenizer_json(chars: list[str], merges: list[tuple[str, str]]) -> dict:
    """Our BPE, as a Hugging Face BPE tokenizer: the same chunks (pre-tokenizer), the same pieces and IDs,
    the same merges in the same order. Merges are written as pairs, because pieces can contain spaces."""
    bpe = BPE(chars, merges)
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [],
        "normalizer": None,
        "pre_tokenizer": {"type": "Split", "pattern": {"Regex": CHUNK_RE.pattern}, "behavior": "Isolated", "invert": False},
        "post_processor": None,
        "decoder": {"type": "Fuse"},
        "model": {
            "type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
            "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False, "ignore_merges": False,
            "vocab": bpe.piece_to_id, "merges": [list(m) for m in bpe.merges],
        },
    }


def check_bpe_tokenizer(folder: Path, chars: list[str], merges: list[tuple[str, str]], files: list[Path]) -> None:
    """vLLM reads tokenizer.json with Hugging Face's tokenizers library: it must give exactly our IDs."""
    from tokenizers import Tokenizer

    hf, ours = Tokenizer.from_file(str(folder / "tokenizer.json")), BPE(chars, merges)
    for f in files:
        text = f.read_text(encoding="utf-8")
        a, b = hf.encode(text).ids, ours.encode(text)
        if a != b:
            first = next(i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y)
            raise SystemExit(f"tokenizer.json differs from ours in {f.name} at piece {first}")
        if hf.decode(a) != text:
            raise SystemExit(f"tokenizer.json does not decode {f.name} back to the same text")
        print(f"  tokenizer.json = ours on {f.name}: {len(a):,} pieces, same IDs, same text back")


def export(checkpoint: Path, folder: Path, names: list[str], check_files: list[Path]) -> None:
    model, saved = load_checkpoint(checkpoint)
    if "bpe" in saved:                                          # a bpe/ model
        tokenizer = bpe_tokenizer_json(saved["bpe"]["chars"], saved["bpe"]["merges"])
        vocab_size, answer_start = len(tokenizer["model"]["vocab"]), "Answer:"
    else:                                                       # a character/ model
        tokenizer = tokenizer_json(saved["char_to_id"])
        vocab_size, answer_start = len(saved["char_to_id"]), "Answer: "
    folder.mkdir(parents=True, exist_ok=True)
    save_file(convert(model), folder / "model.safetensors", metadata={"format": "pt"})
    config = {
        "architectures": ["GPT2LMHeadModel"],
        "model_type": "gpt2",
        "vocab_size": vocab_size,
        "n_positions": model.context_length,
        "n_embd": WIDE,
        "n_layer": BLOCKS,
        "n_head": HEADS,
        "n_inner": THINK,
        "activation_function": "relu",
        "layer_norm_epsilon": EPS / 4,
        "resid_pdrop": 0.0,
        "embd_pdrop": 0.0,
        "attn_pdrop": 0.0,
        "scale_attn_weights": True,
        "tie_word_embeddings": False,
        "bos_token_id": None,
        "eos_token_id": None,
        "torch_dtype": "float32",
    }
    (folder / "config.json").write_text(json.dumps(config, indent=2))
    (folder / "generation_config.json").write_text(json.dumps({"temperature": 1.0, "top_p": 1.0}, indent=2))
    (folder / "tokenizer.json").write_text(json.dumps(tokenizer, ensure_ascii=False, indent=1))
    tok_config = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "model_max_length": model.context_length,
        "clean_up_tokenization_spaces": False,
        "chat_template": chat_template(names, answer_start),
    }
    (folder / "tokenizer_config.json").write_text(json.dumps(tok_config, ensure_ascii=False, indent=2))
    print(f"{checkpoint.relative_to(ROOT)} → {folder.relative_to(ROOT)}/  (context {model.context_length})")
    if "bpe" in saved:
        check_bpe_tokenizer(folder, saved["bpe"]["chars"], saved["bpe"]["merges"], check_files)


def main() -> None:
    run = load_run(parser("Step 8: export the run's models as Hugging Face GPT-2, for vLLM.").parse_args().config)
    names = find_names([f for f in (run.qa_train, run.rl) if f])     # for the chat template's tidy-up
    stages = {"finetuned": run.finetuned, "rl": run.rl_model}
    for stage, checkpoint in stages.items():
        if checkpoint.exists():
            export(checkpoint, HF_MODELS / run.name / stage, names, [*run.books, *run.qa_files()])
        elif stage == "finetuned":
            raise SystemExit(f"{checkpoint} not found: run steps 5 and 6 first")


if __name__ == "__main__":
    main()
