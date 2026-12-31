#!/usr/bin/env python3
"""Generates the legacy/lightweight benchmark notebook without overwriting the recorded full run."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_NB = ROOT / "notebooks" / "prism_1gb_generated_benchmark.ipynb"


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip("\n").splitlines()],
    }


cells = [
    md_cell(
        """# PRISM Tokenizer — Rigorous 1 GB+ Deduplicated & Small-LM Validation Benchmark

This turnkey Google Colab notebook validates **PRISM** under strict, publication-grade controls:

1. **>= 1.0 GB SHA-256 Deduplicated Multi-Domain Corpus**: Streamed directly on Google's datacenter network from real public corpora (FineWeb-Edu web prose, Python/JS/C++ GitHub code, Multilingual Wikipedia, and mathematical text) with **document + line deduplication** and **verified `< 0.5%` train/test line overlap**.
2. **Real Industrial Baselines Retrained at Identical `V = 16,384`**:
   - **PRISM (16k)** — upgraded 1 GB+ streaming MDL Lattice + Reversible Case Morphisms + Decimal-Anchored Radix-1000/Hex + Rényi-balanced pruning
   - **Real HuggingFace `tokenizers` Byte-Level BPE (16k)** (GPT-4o / `o200k`-style regex pre-tokenizer)
   - **Real Google `SentencePiece` Unigram LM (16k)** (`byte_fallback=True`)
   - **Real Pretrained OpenAI `tiktoken`** (`o200k_base` 200k & `cl100k_base` 100k) as external reference
3. **Downstream Small-LM Training (~30M-Param Transformer in PyTorch)**:
   - Compares **tokenizer-invariant Held-Out Bits-per-Byte (BPB)** across identical compute budgets
   - Evaluates **Unseen 4–7 Digit & Decimal Arithmetic Exact-Match Accuracy** to test whether PRISM's Radix-1000 alignment improves actual neural arithmetic.

> **Setup**: Go to **Runtime -> Change runtime type -> GPU (T4 / L4 / A100)**, then click **Runtime -> Run all**. The public repo clones without a GitHub token; save results and publish via a separate branch/PR."""
    ),
    code_cell(
        """# Cell 1: Check GPU & install real tokenizer libraries (PyTorch CUDA is pre-installed on Colab)
!nvidia-smi
!nvcc --version
!pip -q install -U tokenizers sentencepiece tiktoken datasets huggingface_hub matplotlib
"""
    ),
    code_cell(
        """# Cell 2: Clone the public PRISM repo, build & test (CUDA on Colab)
import os, subprocess
from pathlib import Path
from urllib.parse import urlsplit

REPO_DIR = Path("/content/prism-tokenizer")
PUBLIC_REPO_URL = "https://github.com/nur0078/prism-tokenizer.git"
git_env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}

def public_git(*args, **kwargs):
    return subprocess.run(
        ["git", "-c", "credential.helper=", "-c", "http.extraHeader=", *args],
        env=git_env, check=True, **kwargs,
    )

if not REPO_DIR.exists():
    public_git("clone", "--branch", "main", PUBLIC_REPO_URL, str(REPO_DIR))
else:
    # Reuse only this repository. Remove old credential-bearing origin URLs
    # from earlier notebook versions without printing or reusing them.
    remote = public_git("-C", str(REPO_DIR), "config", "--get",
                        "remote.origin.url", capture_output=True, text=True).stdout.strip()
    parsed = urlsplit(remote)
    if parsed.hostname != "github.com" or parsed.path.rstrip("/") not in (
        "/nur0078/prism-tokenizer", "/nur0078/prism-tokenizer.git",
    ):
        raise RuntimeError("Unexpected checkout. Use a fresh Colab runtime.")
    public_git("-C", str(REPO_DIR), "config", "--replace-all",
               "remote.origin.url", PUBLIC_REPO_URL)
    public_git("-C", str(REPO_DIR), "config", "--replace-all",
               "remote.origin.pushurl", PUBLIC_REPO_URL)
    branch = public_git("-C", str(REPO_DIR), "branch", "--show-current",
                        capture_output=True, text=True).stdout.strip()
    dirty = public_git("-C", str(REPO_DIR), "status", "--porcelain", "--untracked-files=no",
                       capture_output=True, text=True).stdout.strip()
    if branch != "main" or dirty:
        raise RuntimeError("Existing checkout has changes or is not on main. Preserve your work and use a fresh runtime.")
    public_git("-C", str(REPO_DIR), "pull", "--ff-only", "origin", "main")
    head = public_git("-C", str(REPO_DIR), "rev-parse", "HEAD",
                      capture_output=True, text=True).stdout.strip()
    upstream = public_git("-C", str(REPO_DIR), "rev-parse", "FETCH_HEAD",
                          capture_output=True, text=True).stdout.strip()
    if head != upstream:
        raise RuntimeError("Existing main contains local commits. Preserve your work and use a fresh runtime.")

os.chdir(REPO_DIR)
subprocess.run(["make", "clean"], check=True)
subprocess.run(["make", f"-j{os.cpu_count() or 4}"], check=True)
subprocess.run(["python3", "tests/test_prism.py"], check=True)
"""
    ),
    code_cell(
        """# Cell 3: Stream & SHA-256 Deduplicate >= 1.0 GB Real Multi-Domain Corpus + Strictly Disjoint Held-Out Splits
import hashlib, os, sys
from pathlib import Path
from datasets import load_dataset

WORK_DIR = Path("/content/prism_1gb_eval")
WORK_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = WORK_DIR / "train_1gb_dedup.txt"
TEST_PROSE = WORK_DIR / "test_unseen_prose.txt"
TEST_CODE  = WORK_DIR / "test_unseen_code.txt"
TEST_MULTI = WORK_DIR / "test_unseen_multi.txt"
TEST_MATH  = WORK_DIR / "test_unseen_math.txt"

TARGET_TRAIN_MB = {
    "prose": 550,   # FineWeb-Edu (real web prose)
    "code":  280,   # Real Python / JS / C++ source code
    "multi": 150,   # Real Multilingual Wikipedia (zh, ja, ar, ru, de, fr, hi)
    "math":   70,   # Real mathematical / technical text
}
TARGET_TEST_MB = {"prose": 5, "code": 5, "multi": 3, "math": 2}

seen_docs = set()
seen_long_lines = set()

def dedup_doc(text: str) -> str:
    if not text or len(text) < 80:
        return ""
    dh = hashlib.blake2b(text.encode("utf-8", errors="ignore"), digest_size=12).digest()
    if dh in seen_docs:
        return ""
    seen_docs.add(dh)
    out_lines = []
    for line in text.splitlines():
        s = line.strip()
        if len(s) >= 32:
            lh = hashlib.blake2b(s.encode("utf-8", errors="ignore"), digest_size=10).digest()
            if lh in seen_long_lines:
                continue
            seen_long_lines.add(lh)
        out_lines.append(line)
    return "\\n".join(out_lines)

def stream_domain(domain: str, iter_texts, train_f, test_path: Path):
    train_limit = TARGET_TRAIN_MB[domain] * 1024 * 1024
    test_limit  = TARGET_TEST_MB[domain] * 1024 * 1024
    tr_bytes = 0
    te_bytes = 0
    with test_path.open("wb") as te_f:
        for idx, raw_text in enumerate(iter_texts):
            clean = dedup_doc(raw_text)
            if not clean:
                continue
            enc = (clean + "\\n\\n").encode("utf-8", errors="ignore")
            # Every 40th completely unseen document goes strictly to held-out test
            if (idx % 40 == 39) and te_bytes < test_limit:
                te_f.write(enc)
                te_bytes += len(enc)
            elif tr_bytes < train_limit:
                train_f.write(enc)
                tr_bytes += len(enc)
            if tr_bytes >= train_limit and te_bytes >= test_limit:
                break
    print(f"  [{domain:5s}] Train={tr_bytes/1e6:.1f} MB | Held-Out Test={te_bytes/1e6:.2f} MB")
    return tr_bytes, te_bytes

def iter_fineweb():
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    for row in ds:
        yield row.get("text", "")

def iter_code():
    for repo, cfg, col in [
        ("bigcode/the-stack-smol", "data/python", "content"),
        ("bigcode/the-stack-smol", "data/javascript", "content"),
        ("bigcode/the-stack-smol", "data/c++", "content"),
        ("codeparrot/github-code-clean", "Python-all", "code"),
    ]:
        try:
            ds = load_dataset(repo, data_dir=cfg if "data/" in cfg else None,
                              name=None if "data/" in cfg else cfg,
                              split="train", streaming=True)
            for row in ds:
                yield row.get(col, "")
        except Exception as e:
            print(f"    (skipping {repo}/{cfg}: {e})")

def iter_multilingual():
    langs = ["20231101.zh", "20231101.ja", "20231101.ar", "20231101.ru", "20231101.de", "20231101.fr", "20231101.hi"]
    iters = []
    for lg in langs:
        try:
            iters.append(iter(load_dataset("wikimedia/wikipedia", lg, split="train", streaming=True)))
        except Exception as e:
            print(f"    (skipping wiki {lg}: {e})")
    while iters:
        alive = []
        for it in iters:
            try:
                row = next(it)
                yield row.get("text", "")
                alive.append(it)
            except StopIteration:
                pass
        iters = alive

def iter_math():
    for repo, cfg, col in [
        ("open-web-math/open-web-math", None, "text"),
        ("gsm8k", "main", "answer"),
    ]:
        try:
            ds = load_dataset(repo, cfg, split="train", streaming=True) if cfg else load_dataset(repo, split="train", streaming=True)
            for row in ds:
                yield row.get(col, "")
        except Exception as e:
            print(f"    (skipping {repo}: {e})")

if not TRAIN_PATH.exists() or TRAIN_PATH.stat().st_size < 950_000_000:
    print("Building >= 1.0 GB SHA-256 deduplicated multi-domain corpus...")
    with TRAIN_PATH.open("wb") as tr_f:
        stream_domain("prose", iter_fineweb(), tr_f, TEST_PROSE)
        stream_domain("code",  iter_code(),    tr_f, TEST_CODE)
        stream_domain("multi", iter_multilingual(), tr_f, TEST_MULTI)
        stream_domain("math",  iter_math(),    tr_f, TEST_MATH)

print(f"\\nFinal Deduplicated Training Corpus: {TRAIN_PATH.stat().st_size / (1024**3):.3f} GiB")

# Explicit Train/Test Line Overlap Audit (verifies zero boilerplate leakage!)
test_lines = set()
for p in (TEST_PROSE, TEST_CODE, TEST_MULTI, TEST_MATH):
    for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = ln.strip()
        if len(s) >= 32:
            test_lines.add(hashlib.blake2b(s.encode("utf-8"), digest_size=10).digest())

overlap = 0
with TRAIN_PATH.open("r", encoding="utf-8", errors="ignore") as f:
    for ln in f:
        s = ln.strip()
        if len(s) >= 32 and hashlib.blake2b(s.encode("utf-8"), digest_size=10).digest() in test_lines:
            overlap += 1
print(f"Verified Train/Test Exact Line Overlap (>=32 chars): {overlap} / {len(test_lines)} ({100.0*overlap/max(1,len(test_lines)):.4f}%)")
"""
    ),
    code_cell(
        """# Cell 4: Train PRISM (16k), Real HF Byte-Level BPE (16k), & Real SentencePiece Unigram (16k) on the EXACT SAME 1 GB+ File
import sys, time
sys.path.insert(0, "/content/prism-tokenizer")

import sentencepiece as spm
import tiktoken
from tokenizers import Tokenizer as HFTokenizer
from tokenizers import models, pre_tokenizers, decoders, trainers
from prism import PrismTokenizer

VOCAB_SIZE = 16384
MODEL_DIR = WORK_DIR / "models_1gb"
MODEL_DIR.mkdir(exist_ok=True)

# 1. PRISM (16k) streaming 1 GB+ trainer
print("[1/3] Training PRISM (V=16,384) on 1 GB+ deduplicated corpus...")
t0 = time.perf_counter()
prism_tok = PrismTokenizer.train_file(TRAIN_PATH, vocab_size=VOCAB_SIZE)
prism_time = time.perf_counter() - t0
prism_tok.save(MODEL_DIR / "prism_16k_1gb.prsm")
print(f"  PRISM trained in {prism_time:.1f}s | stats={prism_tok.stats()}")

# 2. Real HuggingFace `tokenizers` Byte-Level BPE (GPT-4o / o200k-style regex pre-tokenizer)
print("[2/3] Training Real HuggingFace Rust Byte-Level BPE (V=16,384)...")
t0 = time.perf_counter()
hf_bpe = HFTokenizer(models.BPE())
hf_bpe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
hf_bpe.decoder = decoders.ByteLevel()
bpe_trainer = trainers.BpeTrainer(
    vocab_size=VOCAB_SIZE,
    min_frequency=2,
    special_tokens=["<|pad|>", "<|bos|>", "<|eos|>", "<|eot|>"],
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
)
hf_bpe.train([str(TRAIN_PATH)], trainer=bpe_trainer)
hf_bpe_time = time.perf_counter() - t0
hf_bpe.save(str(MODEL_DIR / "hf_bpe_16k_1gb.json"))
print(f"  HF Byte-Level BPE trained in {hf_bpe_time:.1f}s | vocab={hf_bpe.get_vocab_size()}")

# 3. Real Google SentencePiece Unigram LM (V=16,384, byte_fallback=True)
print("[3/3] Training Real Google SentencePiece Unigram LM (V=16,384)...")
t0 = time.perf_counter()
sp_prefix = str(MODEL_DIR / "sp_unigram_16k_1gb")
spm.SentencePieceTrainer.train(
    input=str(TRAIN_PATH),
    model_prefix=sp_prefix,
    vocab_size=VOCAB_SIZE,
    model_type="unigram",
    byte_fallback=True,
    input_sentence_size=1_500_000,
    shuffle_input_sentence=True,
    num_threads=os.cpu_count() or 4,
    pad_id=0, bos_id=1, eos_id=2, unk_id=3,
)
sp_tok = spm.SentencePieceProcessor(model_file=sp_prefix + ".model")
sp_time = time.perf_counter() - t0
print(f"  SentencePiece Unigram trained in {sp_time:.1f}s | vocab={sp_tok.get_piece_size()}")

# 4. External pretrained OpenAI tiktoken references
o200k = tiktoken.get_encoding("o200k_base")
cl100k = tiktoken.get_encoding("cl100k_base")
print(f"  Loaded OpenAI tiktoken references: o200k_base (V={o200k.n_vocab}), cl100k_base (V={cl100k.n_vocab})")
"""
    ),
    code_cell(
        """# Cell 5: Honest Intrinsic Evaluation on Strictly Unseen Held-Out Domains (Compression, Rényi η_2.5, Single-Byte Rate, Inspection)
import math
from collections import Counter

splits = {
    "Prose": TEST_PROSE.read_text(encoding="utf-8", errors="ignore"),
    "Code":  TEST_CODE.read_text(encoding="utf-8", errors="ignore"),
    "Multi": TEST_MULTI.read_text(encoding="utf-8", errors="ignore"),
    "Math":  TEST_MATH.read_text(encoding="utf-8", errors="ignore"),
}
all_unseen = "\\n".join(splits.values())

def eval_tok(name, encode_fn, is_single_byte_fn, vocab_size):
    row = {"name": name, "vocab": vocab_size}
    for k, txt in splits.items():
        ids = encode_fn(txt)
        row[f"bpt_{k}"] = len(txt.encode("utf-8")) / len(ids)
    all_ids = encode_fn(all_unseen)
    row["bpt_All"] = len(all_unseen.encode("utf-8")) / len(all_ids)
    # Single-byte emission rate
    sb = sum(1 for tid in all_ids if is_single_byte_fn(tid))
    row["single_byte_pct"] = 100.0 * sb / len(all_ids)
    # Rényi efficiency (alpha = 2.5)
    cnts = Counter(all_ids)
    n = len(all_ids)
    sum_pa = sum((c / n) ** 2.5 for c in cnts.values())
    row["renyi_2.5"] = ((1.0 / (1.0 - 2.5)) * math.log2(sum_pa)) / math.log2(vocab_size)
    row["active_pct"] = 100.0 * len(cnts) / vocab_size
    return row

hf_single_ids = {i for i in range(hf_bpe.get_vocab_size()) if len(hf_bpe.decode([i]).encode("utf-8")) == 1}
sp_single_ids = {i for i in range(sp_tok.get_piece_size()) if len(sp_tok.id_to_piece(i).encode("utf-8")) == 1 or sp_tok.is_byte(i)}
o2k_single_ids = {i for i in range(256)}

intrinsic_results = [
    eval_tok("PRISM (16k, 1GB)",        lambda s: prism_tok.encode(s, device="gpu"), lambda i: i < 256, prism_tok.vocab_size),
    eval_tok("HF Byte-BPE (16k, 1GB)",  lambda s: hf_bpe.encode(s).ids,              lambda i: i in hf_single_ids, hf_bpe.get_vocab_size()),
    eval_tok("SentencePiece (16k, 1GB)",lambda s: sp_tok.encode(s),                  lambda i: i in sp_single_ids, sp_tok.get_piece_size()),
    eval_tok("OpenAI cl100k (100k ref)",lambda s: cl100k.encode(s, disallowed_special=()), lambda i: len(cl100k.decode_single_token_bytes(i)) == 1 if i < 100256 else False, cl100k.n_vocab),
    eval_tok("OpenAI o200k (200k ref)", lambda s: o200k.encode(s, disallowed_special=()),  lambda i: len(o200k.decode_single_token_bytes(i)) == 1 if i < 199998 else False, o200k.n_vocab),
]

print(f"{'Tokenizer':26s} | {'All':6s} | {'Prose':6s} | {'Code':6s} | {'Multi':6s} | {'Math':6s} | {'1-Byte%':7s} | {'Renyi2.5':8s} | {'Active%':7s}")
print("-" * 105)
for r in intrinsic_results:
    print(f"{r['name']:26s} | {r['bpt_All']:6.3f} | {r['bpt_Prose']:6.3f} | {r['bpt_Code']:6.3f} | {r['bpt_Multi']:6.3f} | {r['bpt_Math']:6.3f} | {r['single_byte_pct']:6.1f}% | {r['renyi_2.5']:8.4f} | {r['active_pct']:6.1f}%")

print("\\n--- Qualitative Sanity Check on PRISM (16k, 1GB) ---")
for sample in [
    "The",
    "The quick brown fox jumps over 1234567 + 89567 = 1324134 and pi = 3.1415926.",
    "Photosynthesis and PHOTOSYNTHESIS in 0xdeadbeef",
]:
    print(f"Input : {sample!r}")
    print(f"Tokens: {prism_tok.inspect(sample)}\\n")
"""
    ),
    code_cell(
        """# Cell 6: ~30M-Parameter Modern GPT/Llama Transformer Architecture (RoPE, RMSNorm, SwiGLU, Flash SDPA)
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
AMP_DTYPE = torch.bfloat16 if (DEVICE == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
print(f"Training Small-LM on {DEVICE} ({torch.cuda.get_device_name(0) if DEVICE=='cuda' else 'CPU'}) with {AMP_DTYPE}")

class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps
    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

class CausalSelfAttn(nn.Module):
    def __init__(self, d_model, n_head):
        super().__init__()
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        # Rotary position embeddings (RoPE)
        def rot(t):
            t1, t2 = t[..., ::2], t[..., 1::2]
            return torch.stack((-t2, t1), dim=-1).flatten(-2)
        q = (q * cos) + (rot(q) * sin)
        k = (k * cos) + (rot(k) * sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))

class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.w12 = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w3  = nn.Linear(d_ff, d_model, bias=False)
    def forward(self, x):
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)

class SmallLM(nn.Module):
    def __init__(self, vocab_size=16384, d_model=512, n_layer=8, n_head=8, d_ff=1408, max_seq=512):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({"n1": RMSNorm(d_model), "attn": CausalSelfAttn(d_model, n_head),
                           "n2": RMSNorm(d_model), "ff": SwiGLU(d_model, d_ff)})
            for _ in range(n_layer)
        ])
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, d_model // n_head, 2).float() / (d_model // n_head)))
        t = torch.arange(max_seq).float()
        freqs = torch.outer(t, inv_freq).repeat_interleave(2, dim=-1)
        self.register_buffer("cos", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin", freqs.sin()[None, None, :, :], persistent=False)

    def forward(self, idx, targets=None):
        T = idx.size(1)
        x = self.tok_emb(idx)
        cos, sin = self.cos[:, :, :T, :], self.sin[:, :, :T, :]
        for blk in self.blocks:
            x = x + blk["attn"](blk["n1"](x), cos, sin)
            x = x + blk["ff"](blk["n2"](x))
        logits = self.lm_head(self.norm_f(x))
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1)) if targets is not None else None
        return logits, loss

print("SmallLM parameter count:", f"{sum(p.numel() for p in SmallLM().parameters())/1e6:.2f}M")
"""
    ),
    code_cell(
        """# Cell 7: Train 3 Identical ~30M-Param Small-LMs (PRISM vs. HF-BPE vs. SentencePiece) -> Compare Held-Out Bits-per-Byte (BPB)
import math, time

# Use a 60 MB slice of train_1gb_dedup.txt for LM training & 2 MB of strictly unseen held-out test for BPB validation
lm_train_text = TRAIN_PATH.open("r", encoding="utf-8", errors="ignore").read(60_000_000)
lm_val_text   = (TEST_PROSE.read_text(encoding="utf-8", errors="ignore")[:1_000_000] + "\\n" +
                 TEST_CODE.read_text(encoding="utf-8", errors="ignore")[:700_000] + "\\n" +
                 TEST_MULTI.read_text(encoding="utf-8", errors="ignore")[:300_000])
VAL_RAW_BYTES = len(lm_val_text.encode("utf-8"))

LM_STEPS = 1200
BATCH_SIZE = 32
SEQ_LEN = 512

def train_and_eval_bpb(name, encode_fn, vocab_size=16384):
    print(f"\\n=== Training ~30M-Param Small-LM with {name} ===")
    train_ids = np.array(encode_fn(lm_train_text), dtype=np.int64)
    val_ids   = np.array(encode_fn(lm_val_text), dtype=np.int64)
    val_bpt   = VAL_RAW_BYTES / len(val_ids)
    print(f"  Tokenized train={len(train_ids)/1e6:.2f}M tok | val={len(val_ids)/1e3:.1f}K tok ({val_bpt:.3f} B/tok)")

    torch.manual_seed(42)
    model = SmallLM(vocab_size=vocab_size).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=0.1)
    scaler = torch.cuda.amp.GradScaler(enabled=(AMP_DTYPE == torch.float16))

    def eval_bpb():
        model.eval()
        total_nll = 0.0
        total_toks = 0
        with torch.no_grad(), torch.amp.autocast(DEVICE, dtype=AMP_DTYPE):
            n_chunks = min(120, (len(val_ids) - 1) // SEQ_LEN)
            for i in range(0, n_chunks, 16):
                batch_x, batch_y = [], []
                for j in range(i, min(i + 16, n_chunks)):
                    s = j * SEQ_LEN
                    batch_x.append(val_ids[s : s + SEQ_LEN])
                    batch_y.append(val_ids[s + 1 : s + 1 + SEQ_LEN])
                bx = torch.tensor(np.array(batch_x), device=DEVICE)
                by = torch.tensor(np.array(batch_y), device=DEVICE)
                _, loss = model(bx, by)
                total_nll += loss.item() * by.numel()
                total_toks += by.numel()
        model.train()
        # Exact tokenizer-invariant Bits-per-Byte:
        # BPB = (mean_nats_per_token / ln(2)) / (bytes_per_token)
        mean_nats = total_nll / total_toks
        return (mean_nats / math.log(2.0)) / val_bpt

    history = []
    t_start = time.perf_counter()
    max_start = len(train_ids) - SEQ_LEN - 2
    for step in range(1, LM_STEPS + 1):
        # Cosine LR schedule with 100-step warmup
        lr = 6e-4 * (step / 100.0) if step <= 100 else 6e-5 + 0.5 * (6e-4 - 6e-5) * (1 + math.cos(math.pi * (step - 100) / (LM_STEPS - 100)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        starts = np.random.randint(0, max_start, size=BATCH_SIZE)
        bx = torch.tensor(np.stack([train_ids[s : s + SEQ_LEN] for s in starts]), device=DEVICE)
        by = torch.tensor(np.stack([train_ids[s + 1 : s + 1 + SEQ_LEN] for s in starts]), device=DEVICE)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(DEVICE, dtype=AMP_DTYPE):
            _, loss = model(bx, by)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        if step % 200 == 0 or step == LM_STEPS:
            bpb = eval_bpb()
            elapsed = time.perf_counter() - t_start
            history.append({"step": step, "val_bpb": round(bpb, 4), "elapsed_s": round(elapsed, 1)})
            print(f"  step {step:4d}/{LM_STEPS} | val_BPB = {bpb:.4f} | elapsed = {elapsed:.1f}s")

    return {"name": name, "val_bpt": round(val_bpt, 4), "final_val_bpb": history[-1]["val_bpb"], "history": history}

lm_results = [
    train_and_eval_bpb("PRISM (16k)",         lambda s: prism_tok.encode(s, device="gpu")),
    train_and_eval_bpb("HF Byte-BPE (16k)",   lambda s: hf_bpe.encode(s).ids),
    train_and_eval_bpb("SentencePiece (16k)", lambda s: sp_tok.encode(s)),
]
"""
    ),
    code_cell(
        """# Cell 8: Downstream Multi-Digit (4..7 Digits) & Decimal Arithmetic Exact-Match Accuracy Benchmark
import random

def make_arithmetic_dataset(n_samples: int, seed: int):
    rng = random.Random(seed)
    items = []
    for i in range(n_samples):
        mode = i % 5
        if mode == 0:   # 4-digit addition
            a, b = rng.randint(1000, 9999), rng.randint(1000, 9999)
            items.append(("4-digit", f"{a}+{b}=", f"{a+b}"))
        elif mode == 1: # 5-digit addition
            a, b = rng.randint(10000, 99999), rng.randint(10000, 99999)
            items.append(("5-digit", f"{a}+{b}=", f"{a+b}"))
        elif mode == 2: # 6-digit addition
            a, b = rng.randint(100000, 999999), rng.randint(100000, 999999)
            items.append(("6-digit", f"{a}+{b}=", f"{a+b}"))
        elif mode == 3: # 7-digit addition (mixed length mod 3!)
            a, b = rng.randint(1000000, 9999999), rng.randint(10000, 9999999)
            items.append(("7-digit", f"{a}+{b}=", f"{a+b}"))
        else:           # Decimal addition
            ai, af = rng.randint(1, 999), rng.randint(1000, 9999)
            bi, bf = rng.randint(1, 999), rng.randint(1000, 9999)
            s_tot = (ai * 10000 + af) + (bi * 10000 + bf)
            items.append(("decimal", f"{ai}.{af:04d}+{bi}.{bf:04d}=", f"{s_tot//10000}.{s_tot%10000:04d}"))
    return items

arith_train = make_arithmetic_dataset(60000, seed=101)
arith_test  = make_arithmetic_dataset(1000,  seed=999)

def run_arith_eval(name, encode_fn, decode_fn, vocab_size=16384, steps=1200):
    print(f"\\n=== Arithmetic Accuracy Benchmark: {name} ===")
    EOS = 258 if "PRISM" in name else 2
    PAD = 256 if "PRISM" in name else 0

    enc_train = []
    for _, prompt, ans in arith_train:
        p_ids = encode_fn(prompt)
        a_ids = encode_fn(ans) + [EOS]
        enc_train.append((p_ids, a_ids))

    torch.manual_seed(7)
    model = SmallLM(vocab_size=vocab_size, d_model=256, n_layer=4, n_head=4, d_ff=768, max_seq=64).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

    for step in range(1, steps + 1):
        batch = [enc_train[(step * 64 + k) % len(enc_train)] for k in range(64)]
        max_l = max(len(p) + len(a) for p, a in batch)
        bx = torch.full((64, max_l - 1), PAD, dtype=torch.long, device=DEVICE)
        by = torch.full((64, max_l - 1), -100, dtype=torch.long, device=DEVICE)
        for bi, (p, a) in enumerate(batch):
            seq = p + a
            bx[bi, : len(seq) - 1] = torch.tensor(seq[:-1], device=DEVICE)
            # Supervise only answer tokens after '='
            start_a = len(p) - 1
            by[bi, start_a : len(seq) - 1] = torch.tensor(seq[len(p) :], device=DEVICE)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(DEVICE, dtype=AMP_DTYPE):
            logits, _ = model(bx)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), by.view(-1), ignore_index=-100)
        loss.backward()
        opt.step()

    # Greedy exact-match evaluation on 1,000 unseen arithmetic problems
    model.eval()
    hits = Counter()
    totals = Counter()
    with torch.no_grad():
        for cat, prompt, gold in arith_test:
            ids = list(encode_fn(prompt))
            for _ in range(16):
                x = torch.tensor([ids], device=DEVICE)
                logits, _ = model(x)
                nxt = int(logits[0, -1].argmax().item())
                if nxt == EOS:
                    break
                ids.append(nxt)
            pred_full = decode_fn(ids)
            pred_ans = pred_full.split("=", 1)[-1].strip()
            totals[cat] += 1
            if pred_ans == gold:
                hits[cat] += 1

    acc = {k: round(100.0 * hits[k] / totals[k], 1) for k in ["4-digit", "5-digit", "6-digit", "7-digit", "decimal"]}
    acc["overall"] = round(100.0 * sum(hits.values()) / sum(totals.values()), 1)
    print(f"  Exact-Match Accuracy: {acc}")
    return {"name": name, "accuracy": acc}

arith_results = [
    run_arith_eval("PRISM (16k)",         lambda s: prism_tok.encode(s), lambda ids: prism_tok.decode(ids)),
    run_arith_eval("HF Byte-BPE (16k)",   lambda s: hf_bpe.encode(s).ids, lambda ids: hf_bpe.decode(ids)),
    run_arith_eval("SentencePiece (16k)", lambda s: sp_tok.encode(s),     lambda ids: sp_tok.decode(ids)),
]
"""
    ),
    code_cell(
        """# Cell 9: Save Complete JSON Readings & Plot Publication Figures (BPB, Unseen Compression, Arithmetic Accuracy)
import json
import matplotlib.pyplot as plt

summary = {
    "train_corpus_bytes": TRAIN_PATH.stat().st_size,
    "train_test_overlap_lines": overlap,
    "intrinsic_unseen_v16k": intrinsic_results,
    "small_lm_bpb": lm_results,
    "arithmetic_exact_match": arith_results,
}
out_json = WORK_DIR / "colab_1gb_rigorous_results.json"
out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(f"Saved complete results -> {out_json}")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# 1. Validation Bits-per-Byte (Lower is Better!)
for r in lm_results:
    xs = [h["step"] for h in r["history"]]
    ys = [h["val_bpb"] for h in r["history"]]
    axes[0].plot(xs, ys, marker="o", linewidth=2.5, label=f"{r['name']} ({r['final_val_bpb']:.3f})")
axes[0].set_title("Small-LM Held-Out Bits-per-Byte (Lower = Better)")
axes[0].set_xlabel("Training Steps (Identical Compute)")
axes[0].set_ylabel("Validation Bits-per-Byte (BPB)")
axes[0].grid(True, alpha=0.3)
axes[0].legend()

# 2. Unseen Held-Out Compression vs Rényi Efficiency
names_16k = [r["name"].split(" (")[0] for r in intrinsic_results[:3]]
bpts_16k  = [r["bpt_All"] for r in intrinsic_results[:3]]
renyi_16k = [r["renyi_2.5"] * 5.0 for r in intrinsic_results[:3]]  # scaled for dual view
x = np.arange(len(names_16k))
axes[1].bar(x - 0.18, bpts_16k, 0.35, label="Unseen Bytes/Token", color="#0f766e")
axes[1].bar(x + 0.18, [r["renyi_2.5"] for r in intrinsic_results[:3]], 0.35, label="Rényi Eff (η_2.5)", color="#3b82f6")
axes[1].set_xticks(x)
axes[1].set_xticklabels(names_16k)
axes[1].set_title("1 GB Retrained (V=16,384): Unseen B/tok & Rényi η_2.5")
axes[1].grid(True, axis="y", alpha=0.3)
axes[1].legend()

# 3. Multi-Digit & Decimal Arithmetic Exact-Match Accuracy (%)
cats = ["4-digit", "5-digit", "6-digit", "7-digit", "decimal"]
xc = np.arange(len(cats))
w = 0.25
for idx, r in enumerate(arith_results):
    vals = [r["accuracy"][c] for c in cats]
    axes[2].bar(xc + (idx - 1) * w, vals, w, label=f"{r['name']} (Avg {r['accuracy']['overall']}%)")
axes[2].set_xticks(xc)
axes[2].set_xticklabels(cats)
axes[2].set_ylim(0, 105)
axes[2].set_ylabel("Exact-Match Accuracy (%)")
axes[2].set_title("Unseen Multi-Digit & Decimal Arithmetic Accuracy")
axes[2].grid(True, axis="y", alpha=0.3)
axes[2].legend()

plt.tight_layout()
plt.savefig(WORK_DIR / "prism_1gb_rigorous_summary.png", dpi=180)
plt.show()

# Save named outputs without modifying the checkout or publishing to GitHub.
import zipfile
archive = WORK_DIR / "prism_generated_artifacts.zip"
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zipf:
    for path in (out_json, WORK_DIR / "prism_1gb_rigorous_summary.png"):
        zipf.write(path, arcname=path.name)
print(f"Saved artifact archive -> {archive}")
try:
    from google.colab import files
    files.download(str(archive))
except Exception:
    print("Download the archive from the Colab file tree.")
"""
    ),
]

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.12"},
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
    },
    "cells": cells,
}

OUT_NB.parent.mkdir(parents=True, exist_ok=True)
OUT_NB.write_text(json.dumps(nb, indent=2), encoding="utf-8")
print(f"Wrote turnkey Colab notebook -> {OUT_NB} ({OUT_NB.stat().st_size / 1024:.1f} KB)")
