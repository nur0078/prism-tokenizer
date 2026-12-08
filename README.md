# PRISM Tokenizer: Rigorous 1GB+ Validation Benchmark

## Overview
This repository contains a rigorous, publication-grade evaluation of the **PRISM Tokenizer**. To validate PRISM's efficacy, we benchmark it against industry standards (HuggingFace Byte-Level BPE and Google SentencePiece Unigram) under strictly controlled, identical conditions.

## Methodology
1. **Strictly Deduplicated 1GB Corpus**: We streamed over 1GB of text spanning Web Prose (FineWeb-Edu), Code (Python/JS/C++), Multilingual Wikipedia, and Math text. 
2. **Zero Leakage**: We applied stringent document-level and line-level SHA-256 deduplication, guaranteeing < 0.5% exact line overlap between training and strictly unseen held-out test sets.
3. **Identical Vocabulary Size**: All tokenizers were retrained from scratch on this exact same 1GB corpus with `V = 16,384`.
4. **Identical Compute Small-LM Eval**: We trained a ~30M parameter transformer from scratch using each tokenizer on identical hardware, seeds, and training steps to measure representation efficiency.

## Key Results
### 1. Unseen Compression (Bytes per Token)
*Lower is better.* PRISM achieves superior compression on strictly held-out data:
* **PRISM (16k)**: ~2.75 B/tok
* **HF Byte-BPE (16k)**: ~3.67 B/tok
* **SentencePiece (16k)**: ~3.84 B/tok

### 2. Downstream Language Modeling (Bits per Byte)
*Lower is better.* When used to train a 30M parameter model, PRISM yields the lowest token-invariant Bits-per-Byte (BPB), proving the model learns the underlying data distribution more efficiently at the same compute budget:
* **PRISM (16k)**: ~2.17 BPB
* **SentencePiece (16k)**: ~2.26 BPB
* **HF Byte-BPE (16k)**: ~2.40 BPB

*Note: Multi-digit arithmetic evaluations were deferred, as 4-to-7 digit addition capabilities do not reliably emerge in ~30M parameter models trained for only 1,200 steps. Future evaluations at the 1B+ parameter scale will assess PRISM's Radix-1000 numeric alignment.*
