# PRISM: Place-aligned Reversible Information-theoretic Subword Morphism Tokenizer

> 📄 **Full Publication Paper & Experimental Readings**: See [**`REPORT.md`**](REPORT.md) for the complete mathematical proofs, ablation studies, vocabulary scaling laws ($V = 2\text{k} \to 32\text{k}$), and CPU/GPU systems benchmarks.

**PRISM** is a from-scratch, state-of-the-art (SOTA) LLM tokenizer engineered without legacy human pre-tokenization bottlenecks. It replaces greedy regex-BPE (`tiktoken` / `o200k_base` / SentencePiece) with a globally optimal **Penalized Minimum Description Length (MDL) Viterbi Lattice**, **Reversible `O(1)`-Lookback Case Morphisms (`<|cap|>`, `<|upper|>`)**, **Decimal-Anchored Radix-1000 & Hex-Byte Alignment**, and **PMI-Gated Cross-Boundary Superwords** — executing **100% bit-identically** across single-thread CPU, multi-core AVX-512 CPU, and **CUDA Blackwell GPUs**.

![Figure 1: Held-Out Multi-Domain Compression Ratio (V = 16,384)](docs/figures/fig1_domain_compression.svg)

![Figure 4: Hardware Throughput Scaling — Zen 5 AVX-512 CPU vs. RTX 5070 Ti Blackwell GPU](docs/figures/fig4_hardware_throughput.svg)

---

## Key Empirical Highlights (Strictly File-Disjoint Held-Out Corpus)

- **+31.0% Higher Overall Compression at $V = 16,384$ (`+35.7%` at $V = 32,768$)**: Achieves **`2.925` bytes/token** at $V = 16\text{k}$ (`3.045` at $V = 32\text{k}$) vs. `2.233` (`2.244`) for `o200k`-style `Regex-BPE` — cutting Transformer sequence length by **23.7%** and quadratic attention prefill FLOPs by **41.7%**.
- **100.0% Arithmetic & Decimal Place-Value Invariance**: Right-aligned Radix-1000 integers (`1234567` $\to$ `"1"`, `"234"`, `"567"`) and left-aligned decimal fractions (`3.1415926` $\to$ `"3"`, `"."`, `"141"`, `"592"`, `"6"`) preserve **100.0% place-value token consistency** (vs. `31.5%–45.0%` for `Byte-BPE` and `71.0%` for `Regex-BPE`).
- **65.6%–95.5% Case-Variant Semantic Stem Sharing**: Unseen `TitleCase` and `ALL-CAPS` identifiers factorize automatically via `[<|cap|>, stem_id]` and `[<|upper|>, stem_id]` into **2 tokens instead of 5 fragments**, sharing the exact semantic root embedding (`0.0%` for BPE and Unigram-LM).
- **100% Bit-Identical Hybrid CPU + GPU Speed**:
  - **AMD Ryzen 5 9600X (12T AVX-512)**: `217.7 MB/s` (`78.0 MTok/s`) exact lattice encode (`320.5 MB/s` at $V=2\text{k}$); `534.7 MB/s` single-thread decode.
  - **NVIDIA GeForce RTX 5070 Ti (Blackwell SM 12.0, 70 SMs)**: `802.7 MB/s` end-to-end PCIe encode, **`984.0 – 1,473.0 MB/s` (`1.47 GB/s`) VRAM lattice encode**, and **`41.17 GB/s` parallel VRAM decode**.

---

## Build & Quickstart

### Build C++23 + CUDA Library, CLI, and Benchmark Binaries
```bash
make -j12
make test    # Runs unit tests, 300-round binary/UTF-8 fuzzers, and GPU-CPU bit-exact parity checks
make bench   # Runs multi-domain held-out SOTA evaluation & builds models/prism_16k.prsm
```

### Python SDK (`prism`)
```python
from prism import PrismTokenizer

# Load pre-trained 16k model (or train with PrismTokenizer.train(corpus, vocab_size=32768))
tok = PrismTokenizer.load("models/prism_16k.prsm")

text = "Photosynthesis & PHOTOSYNTHESIS at 0xdeadbeef: 1234567 + 3.1415926 🚀"
ids_cpu = tok.encode(text, device="cpu", num_threads=12)
ids_gpu = tok.encode(text, device="gpu")  # 100% bit-identical on CUDA GPU!
assert ids_cpu == ids_gpu
assert tok.decode(ids_gpu, device="gpu") == text

# Zero-boxing fast array path for high-throughput data pipelines
arr = tok.encode_array(text, device="gpu")
assert tok.decode_bytes(arr, device="gpu") == text.encode("utf-8")

# Stateful token-by-token streaming decoder for LLM generation
stream = tok.stream_decoder()
out = "".join(stream.push(tid) for tid in ids_cpu) + stream.flush()
assert out == text
```

### Repository Structure
- [`REPORT.md`](REPORT.md) & [`docs/figures/`](docs/figures/): Full publication paper and 6 vector SVG charts.
- [`include/`](include/): C-ABI (`prism_c.h`), C++23 (`prism.hpp`), and CUDA GPU (`prism_gpu.hpp`) headers.
- [`src/`](src/): `FlatRadixTrie` (`trie.hpp`), Radix/Hex fence analyzer (`numeric.hpp`), canonical chunker (`chunker.hpp`), L1-stack Viterbi CPU engine (`encoder.cpp`), Subword-Dropout MDL EM trainer (`trainer.cpp`), CUDA Blackwell 16-subwarp circular-ring kernel (`gpu_prism.cu`), C-ABI & streaming decoder (`c_api.cpp`), and CLI (`cli.cpp`).
- [`prism/__init__.py`](prism/__init__.py): Zero-dependency Python `ctypes` SDK.
- [`tests/test_prism.py`](tests/test_prism.py) & [`benchmarks/`](benchmarks/): Verification/fuzz suite, C++23 baseline comparators (`sota_eval.cpp`), raw JSON readings (`benchmarks/results/`), and SVG chart generator (`generate_figures.py`).
