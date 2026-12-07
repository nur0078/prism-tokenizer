# PRISM: Penalized Minimum-Description-Length Lattice Tokenization with Reversible Case Morphisms, Decimal-Anchored Radix Factorization, and Bit-Identical CUDA Blackwell Execution

**Technical Publication & Empirical Benchmark Report**  
*Hardware Testbed: AMD Ryzen 5 9600X (Zen 5 AVX-512, 12 Threads) + NVIDIA GeForce RTX 5070 Ti (Blackwell SM 12.0, 70 SMs, 16 GB GDDR7)*

---

## Abstract

Subword tokenization remains one of the most consequential yet structurally antiquated components of modern Large Language Models (LLMs). Dominant industrial tokenizers—such as Byte-Pair Encoding (`Byte-BPE`), regex-pretokenized BPE (`cl100k_base`, `o200k_base`, Llama-3), and unregularized Unigram Language Models (`SentencePiece`)—suffer from five fundamental pathologies: **(1)** greedy merge construction and greedy encoding trap 15–35% of vocabulary capacity in dead intermediate "bridge" tokens (producing under-trained glitch embeddings); **(2)** hard pre-tokenization regex walls block high-mutual-information multi-word and syntactic code idioms, causing compression to plateau above $V \ge 16\text{k}$; **(3)** triplicate surface case variants (`" transformer"`, `" Transformer"`, `" TRANSFORMER"`) consume up to 30% of embedding parameters while shattering unseen `TitleCase` or `SCREAMING_SNAKE_CASE` identifiers into 4–6 fragments disconnected from their semantic root; **(4)** left-to-right 3-digit slicing (`1234567` $\to$ `123`, `456`, `7`) scrambles base-10 place values whenever digit length varies $\bmod 3$; and **(5)** sequential priority-merge dependencies make BPE poorly suited for massively parallel GPU execution.

We present **PRISM** (**P**lace-aligned **R**eversible **I**nformation-theoretic **S**ubword **M**orphism Tokenizer), a first-principles LLM tokenization architecture that unifies **Penalized Minimum Description Length (MDL) Viterbi Lattice Decoding**, **Reversible `O(1)`-Lookback Case Morphism Operators (`<|cap|>`, `<|upper|>`)**, **Decimal-Anchored Radix-1000 & Hex-Byte Structural Fences**, and **Pointwise Mutual Information (PMI) Gated Cross-Boundary Superwords**. Across strictly file-disjoint held-out benchmarks spanning technical prose, Python 3.14 & C++15 source code, financial/hexadecimal ledgers, 9-script multilingual UTF-8, and case-perturbed out-of-distribution (OOD) texts, PRISM achieves **+31.0% higher overall compression at $V = 16,384$** (`2.925` vs. `2.233` bytes/token for `o200k`-style `Regex-BPE`) and **+35.7% at $V = 32,768$** (`3.045` vs. `2.244` bytes/token), **100.0% integer and decimal place-value invariance** (vs. `31.5%–71.0%` for BPE), and **65.6%–95.5% exact semantic root embedding sharing** across unseen case variants (`0.0%` for BPE and Unigram-LM). Using canonical deterministic chunking and a 16-subwarp circular-ring (`dp_ring[64]`) CUDA kernel, PRISM produces **100% bit-for-bit identical token IDs** across single-thread CPU, 12-thread AVX-512 CPU (`217.7`–`320.5 MB/s`), and an **NVIDIA RTX 5070 Ti GPU** (`802.7 MB/s` end-to-end PCIe encode, **`976.8`–`1,473.0 MB/s` VRAM lattice encode**, and **`41.17 GB/s` parallel VRAM decode**).

---

## 1. Introduction & Motivation

Every token emitted by an LLM tokenizer incurs quadratic self-attention prefill cost $\mathcal{O}(T^2)$, linear KV-cache memory footprint $\mathcal{O}(T)$, and linear autoregressive decoding latency $\mathcal{O}(T)$. Simultaneously, every entry in vocabulary $\mathcal{V}$ consumes $2 \cdot d_{\text{model}}$ parameters across the input embedding and output unembedding matrices. An optimal LLM tokenizer must therefore maximize **information density per emitted token** and **semantic utility per vocabulary row**, while preserving **algebraic and morphological structure** for downstream attention layers.

Legacy tokenizers fail these objectives due to historical design compromises:

1. **The Greedy Merge Trap & Dead Bridge Tokens**: BPE constructs $\mathcal{V}$ bottom-up by merging adjacent symbol pairs. To form `" photosynthesis"`, BPE must mint intermediate stepping-stone tokens (`" phot"`, `" photosyn"`). Once longer words absorb their occurrences, many intermediate tokens receive near-zero probability mass at inference time—wasting embedding rows and creating notorious untrained "glitch tokens."
2. **The Pre-Tokenization Regex Ceiling**: GPT-4 (`cl100k`/`o200k`) splits text via complex regular expressions (`'s|'t| ?\p{L}+|\p{N}{1,3}|...`) prior to BPE. Because merges can never cross pre-token boundaries, frequent multi-token constructs (`" of the"`, `" in the"`, `"std::"`, `"self."`, `"\n    "`, `" != "`) remain permanently fragmented regardless of how large $V$ grows. Conversely, naively removing pre-tokenization allows raw frequency merges to glue words across noisy sentence punctuation (`"the,"`, `"end).\n"`).
3. **The Case-Duplication Tax**: Standard vocabularies treat `" architecture"`, `" Architecture"`, and `" ARCHITECTURE"` as unrelated orthogonal IDs. Medium-frequency stems only earn a lowercase token; when capitalized at the start of a sentence or uppercased in a constant (`MAX_ARCHITECTURE_DEPTH`), they shatter into arbitrary subwords, severing embedding continuity.
4. **Positional Scrambling of Numbers**: Left-to-right `\p{N}{1,3}` regex chunking segments `1234567` into `["123", "456", "7"]` and `89567` into `["895", "67"]`. Even though both integers end in `567`, they share **zero** token IDs, forcing the Transformer to learn $\bmod 3$ length-dependent carry tables.

---

## 2. PRISM Architecture & Mathematical Formulation

```mermaid
flowchart LR
    A["Raw Byte Stream X (UTF-8 / Binary)"] --> B["Canonical Deterministic Chunker (~1 KB UTF-8 Safe)"]
    B --> C["Structural Fence Transducer: max_span[i] (Radix-1000, Decimal, 0x Hex)"]
    B --> D["O(1) Case-Morphism Index: lower_buf, next_upper[i], next_lower[i]"]
    C --> E["Penalized MDL Viterbi Lattice (FlatRadixTrie: 64K 2-Byte Jump + Tail Pool)"]
    D --> E
    E --> F["Bit-Identical Token IDs (CPU Zen 5 AVX-512 == CUDA Blackwell SM 12.0)"]
    F --> G["O(1)-Lookback Parallel / Streaming UTF-8 Decoder (41.2 GB/s GPU)"]
```

### 2.1 Penalized Minimum Description Length (MDL) Lattice Objective

Let $\mathcal{V}$ be a vocabulary containing all 256 raw byte primitives (`IDs 0..255`, where `bytes(b) = [b]`), 6 control tokens (`256..261`), 2 reversible case-morphism operators (`<|cap|> = 262`, `<|upper|> = 263`), and $V - 264$ learned multi-byte UTF-8 lexical, numeric, and superword tokens.

Each token $t \in \mathcal{V}$ is assigned a quantized fixed-point Q8 cost ($\frac{1}{256}$-bit resolution) incorporating both its negative log-likelihood and an explicit **per-token sequence emission penalty** $\lambda_{\text{tok}}$:

$$w(t) = \operatorname{clamp}\!\left(\operatorname{round}\!\left(-256 \log_2 P(t)\right) + \lambda_{\text{tok, Q8}},\; 256,\; 62000\right)$$

where $\lambda_{\text{tok, Q8}} = 960$ ($3.75\text{ bits/token}$). Given input byte sequence $X = x_0 x_1 \dots x_{N-1}$, PRISM solves the exact global shortest-path problem over valid lattice transitions $\mathcal{E}(X)$:

$$\mathbf{t}^* = \arg\min_{(t_1, \dots, t_K) \in \mathcal{E}(X)} \sum_{r=1}^{K} w(t_r) = \arg\min_{(t_1, \dots, t_K) \in \mathcal{E}(X)} \left[ -\sum_{r=1}^{K} \log_2 P(t_r) + \lambda_{\text{tok}} \cdot K \right]$$

By baking $\lambda_{\text{tok}}$ directly into $w(t)$, every candidate path of $K$ tokens (including 2-token morphism transitions) is automatically penalized by $\lambda_{\text{tok}} K$ with **zero extra arithmetic** in the inner dynamic programming loop.

### 2.2 Reversible `O(1)`-Lookback Case Morphisms & Zero-Loop Discovery Theorem

We define two stateless, single-token-lookahead morphism operators over byte strings $B \in \{0,\dots,255\}^+$:
- **`CAP(B)` (`<|cap|>`)**: Locate the first ASCII letter $b_k \in \texttt{A..Z} \cup \texttt{a..z}$ in $B$. If $b_k \in \texttt{a..z}$, flip bit 5 ($b_k \leftarrow b_k \ \& \ \neg\texttt{0x20}$); leave all other bytes unchanged. (Crucially, this works transparently on leading-space tokens: `CAP(" transformer") = " Transformer"`!)
- **`UPPER(B)` (`<|upper|>`)**: For every byte $b_k \in \texttt{a..z}$ in $B$, flip bit 5 ($b_k \leftarrow b_k \ \& \ \neg\texttt{0x20}$). (`UPPER(" transformer") = " TRANSFORMER"`!)

> [!IMPORTANT]
> **Theorem 1 (`O(1)` Single-Walk Morphism Discovery & Exact Roundtrip Guarantee).**  
> Let `lower_buf[p] = raw[p] | (is_upper(raw[p]) ? 0x20 : 0)`, and precompute `next_upper[i]` and `next_lower[i]` (nearest indices $\ge i$ of ASCII uppercase and lowercase bytes) in one backward pass. At position $i$ with span limit $A$:
> 1. If `next_upper[i] >= i + A` or `next_upper[i] >= next_lower[i]`, **neither** `<|cap|>` nor `<|upper|>` can match any prefix at $i$ (skipping ~92% of positions in 2 integer comparisons).
> 2. Otherwise, let $u_1 = \text{next\_upper}[i] - i$, $u_2 = \min(A, \text{next\_upper}[\text{next\_upper}[i] + 1] - i)$, and $l_1 = \min(A, \text{next\_lower}[i] - i)$. Walking `FlatRadixTrie` **once** on `lower_buf + i` up to $\max(u_2, l_1)$ yields:
>    - Exact `[<|cap|>, id]` edges for every match length $m \in [\max(3, u_1 + 1), u_2]$, satisfying $\text{CAP}(\text{bytes}(\text{id})) \equiv \text{raw}[i..i+m)$.
>    - Exact `[<|upper|>, id]` edges for every match length $m \in [\max(3, u_2 + 1), l_1]$, satisfying $\text{UPPER}(\text{bytes}(\text{id})) \equiv \text{raw}[i..i+m)$.
> 3. Because every 2-token morphism edge spans $m \ge 3$ bytes (compression $\ge 1.5\text{ B/tok}$), total output length strictly satisfies $K \le N$ for all $X \in \{0..255\}^N$.

**Embarrassingly Parallel Decoding**: Because the encoder only emits `<|cap|>` or `<|upper|>` immediately prior to a content token, the decoder rule for token index $r$ depends **only on `(ids[r], ids[r - 1])`**. Decoding $M$ tokens has circuit depth $\mathcal{O}(1)$ after parallel byte-length prefix sum!

### 2.3 Decimal-Anchored Radix-1000 & Hex-Byte Fence Transducer

Rather than mutating input bytes, PRISM enforces positional numeric invariance via an $\mathcal{O}(N)$ pre-lattice fence transducer `compute_numeric_max_span(raw, len, fence_buf, max_span)`:
- **Standalone Integers ($L$ digits)**: Fences placed at $a$, $b$, and internal offsets $(p - a) \equiv L \pmod 3$, grouping digits right-to-left into exact powers of $10^3$ (`1234567` $\to$ `1` | `234` | `567`).
- **Decimal Fractions (immediately after `<digit>.`)**: Fences placed left-to-right at $a + 3, a + 6, \dots$, aligning fractional digits to $10^{-3}, 10^{-6}, \dots$ (`3.1415926` $\to$ `3` | `.` | `141` | `592` | `6`).
- **Hexadecimal Literals (`0x` / `0X`)**: Fences placed around `0x` and right-aligned $\bmod 2$ (`0xdeadbeef` $\to$ `0x` | `de` | `ad` | `be` | `ef`).
- **Identifier Suffix Exemption**: Alphanumeric identifiers with $\le 3$ trailing digits (`uint32_t`, `int64`, `sha256`, `utf8`) remain unfenced.

Inside the Viterbi loop, `avail = min(len - i, max_token_bytes, max_span[i])` enforces all numeric and hexadecimal alignment invariants in **zero extra branches** while accelerating Trie termination.

### 2.4 Subword-Dropout Lattice EM, PMI Superwords & Exact $\Delta\text{MDL}$ Pruning

PRISM trains in four stages ([trainer.cpp](file:///home/biz/antigravity/src/trainer.cpp)):
1. **Structural Pre-Segmentation & Case-Stem Augmentation**: Extracts radix-aligned numbers, indentation atoms (`"\n    "`, `"        "`), code operators, spaceless CJK chunks ($\le 12$ bytes), and observed multi-byte UTF-8 characters, augmenting the candidate miner with lowercase-folded stems.
2. **PMI-Gated Cross-Boundary Superword Discovery**: Adjacent pre-chunks $(w_a, w_b)$ are admitted into the candidate pool if and only if:
   $$\operatorname{PMI}(w_a, w_b) = \log_2 \frac{c(w_a, w_b) \cdot N_{\text{stream}}}{c(w_a) \, c(w_b)} \ge \tau_{\text{pmi}} \quad (\tau_{\text{pmi}} = 3.5\text{ bits})$$
   ranking candidates by $c(w_a, w_b) \cdot \operatorname{PMI}(w_a, w_b)$ and filtering trailing sentence punctuation noise.
3. **Subword-Dropout Regularized Lattice EM**: Over 5 EM rounds from an oversampled pool ($1.65 \times V$), PRISM runs an unbiased Viterbi E-step to calibrate $w(t)$ alongside a regularized E-step (clamping `max_tok` to 6 bytes on 20% of chunks and 4 bytes on 10% of chunks) so reusable subwords and single multi-byte UTF-8 characters retain non-zero generalization mass.
4. **Exact Alternative-Path $\Delta\text{MDL}$ Pruning**: For every candidate $t$, PRISM computes $C_{\text{alt}}(B_t) = \text{min\_cost\_excluding}(B_t, t)$ over the active lattice (including `<|cap|>`/`<|upper|>` morphism alternatives!) and retains tokens maximizing:
   $$\Delta L(t) = \bigl(0.75\,c(t) + 0.25\,c_{\text{reg}}(t)\bigr) \cdot \max\bigl(0,\; C_{\text{alt}}(B_t) - w(t)\bigr)$$
   This single unified equation simultaneously prunes dead BPE bridge tokens **and** redundant capitalized duplicates whose lowercase stem is already covered by `<|cap|>` or `<|upper|>`.

---

## 3. Systems Engineering: C++23 Zen 5 AVX-512 & CUDA Blackwell SM 12.0

### 3.1 `FlatRadixTrie` Memory Layout
99% of Trie traversal overhead occurs at depths 1 and 2, while $>80\%$ of nodes below depth 3 are single-branch chains. `FlatRadixTrie` ([trie.hpp](file:///home/biz/antigravity/src/trie.hpp)) uses:
- `uint16_t cost_1[256]` (`512 B` in L1 cache) for direct $O(1)$ single-byte transitions.
- `uint32_t jump_2[65536]` (`256 KB` in L2 cache) mapping any 2-byte prefix `(b0 << 8) | b1` directly to its 16-byte aligned `Node` (or `0` for immediate 1-cycle early exit).
- **Unique-Tail Leaf Compression (`TAIL_FLAG`)**: Any subtree containing a single leaf token collapses its remaining bytes into `tail_pool_[]`, matching up to 16 bytes via unaligned 64-bit word loads instead of pointer chasing.

### 3.2 Bit-Identical CUDA Blackwell Kernel (`prism_viterbi_subwarp_kernel`)
To achieve **100% bit-for-bit parity** between CPU and GPU while saturating 70 Blackwell SMs on the RTX 5070 Ti ([gpu_prism.cu](file:///home/biz/antigravity/src/gpu_prism.cu)):
- **Canonical Deterministic Chunking** ([chunker.hpp](file:///home/biz/antigravity/src/chunker.hpp)): Splits arbitrarily large inputs at deterministic UTF-8-safe newline/space boundaries (`1,024–1,536 B`), bounding per-chunk state so CPU threads execute zero heap allocations in L1 stack memory and GPU blocks fit 16 chunks concurrently in Shared Memory.
- **16-SubWarp Cooperative Execution (`128` threads = `16` sub-warps of `8` lanes per block)**:
  - Because `max_token_bytes < 62`, forward DP never looks back further than 63 bytes; replacing `dp[1548]` (`6.2 KB`) with a **64-entry circular DP ring `dp_ring[64]` (`256 B`)** and folding ASCII lowercase on the fly inside `__ldg` reduces per-chunk Shared Memory to **`2,592 bytes`** (`41.5 KB` per 16-chunk block).
  - In each 8-byte wave, all 8 sub-lanes walk `FlatRadixTrie` in parallel from L2 cache, followed by ring relaxation into L2-resident 32-bit bit-packed backpointers (`prev_pos:11 | morph:2 | tok_id:19`), `cub::DeviceScan::ExclusiveSum` token offset scan, and 32-lane coalesced stream compaction.

---

## 4. Experimental Setup

All baselines were implemented in optimized `-std=c++23 -O3 -march=native` C++ ([sota_eval.cpp](file:///home/biz/antigravity/benchmarks/sota_eval.cpp)) sharing the exact same 264 reserved base slots (`0..255` raw bytes + 8 control/operator slots) for strictly equal embedding parameter budgets $V \in \{2048, 4096, 8192, 16384, 32768\}$:
1. **`Byte-BPE`**: Classic whitespace-delimited priority-queue greedy Byte-BPE.
2. **`Regex-BPE (o200k-style)`**: GPT-4o / Llama-3 structural pre-tokenization (contractions, ` ?\p{L}+`, left-to-right `\p{N}{1,3}` digit chunks, punctuation/whitespace runs) + exact rank-priority BPE merges.
3. **`Unigram-LM`**: SentencePiece-style Viterbi EM pruning without case morphisms, numeric radix fences, or cross-boundary superwords.
4. **`PRISM`**: Full Penalized-MDL Lattice + Case Morphisms + Radix-1000/Hex Alignment + PMI Superwords.

### Strictly Disjoint Train / Held-Out Test Corpus
Constructed via deterministic file-level 80/20 splits ([run_benchmarks.py](file:///home/biz/antigravity/benchmarks/run_benchmarks.py), [collect_report_data.py](file:///home/biz/antigravity/benchmarks/collect_report_data.py)):
- **Training Corpus**: `3,031,465 bytes` (`2.89 MB`).
- **Unseen Held-Out Test Suite** (`878,291 bytes` across 5 evaluation splits):
  - **Technical Prose** (`228.4 KB`): Held-out `/usr/share/doc` licenses & documentation.
  - **Source Code** (`408.6 KB`): Held-out Python 3.14 stdlib (`.py`) and GCC 15 C++ headers (`.h`).
  - **Math, Decimals & Hex Ledgers** (`152.3 KB`): Disjoint-seed multi-digit arithmetic equations, 6-decimal financial balances, signed percentages, and 64-bit `0x` memory pointers.
  - **Multilingual UTF-8** (`48.7 KB`): Unseen sentences across 9 scripts (Chinese, Japanese, Arabic, Russian, Korean, Hindi, German, French, Greek) + ZWJ Emojis.
  - **Case-Perturbed OOD** (`40.3 KB`): Unseen prose & code transformed into `Title Case`, `ALL-CAPS`, and mixed `CamelCase` / `SCREAMING_SNAKE_CASE`.

---

## 5. Empirical Results & Analysis

### 5.1 Multi-Domain Held-Out Compression ($V = 16,384$)

![Figure 1: Held-Out Multi-Domain Compression Ratio (V = 16,384)](docs/figures/fig1_domain_compression.svg)

| Architecture ($V = 16,384$) | Overall (B/tok) | Technical Prose | Source Code (Py/C++) | Math / Dec / Hex | Multilingual UTF-8 | Case-Perturbed OOD | Token Reduction vs. `Regex-BPE` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Byte-BPE** | 2.252 | 3.344 | 2.052 | **2.116** | 1.698 | 1.846 | +0.8% |
| **Regex-BPE (`o200k`-style)** | 2.233 | 3.066 | 2.434 | 1.499 | 1.706 | 1.946 | Baseline (0.0%) |
| **Unigram-LM (Base)** | 2.228 | 3.089 | 2.531 | 1.382 | **1.773** | 1.912 | -0.2% |
| **PRISM (Ours)** | **2.925** | **4.480** | **3.090** | 2.093 | 1.771 | **2.403** | **-23.7% tokens (+31.0% B/tok)** |

**Key Findings**:
- At identical vocabulary size $V = 16,384$, **PRISM increases overall information density by +31.0%** over `o200k`-style `Regex-BPE` (`2.925` vs. `2.233` B/tok), cutting Transformer sequence length by **23.7%** and quadratic prefill attention FLOPs by **41.7%** ($1 - 0.763^2$).
- While `Byte-BPE` achieves `2.116` B/tok on Math/Hex only by gluing arbitrary unaligned digit substrings (collapsing its Integer Place-Value Invariance to **45.0%**!), PRISM achieves **`2.093` B/tok (+39.6% over `Regex-BPE`'s `1.499`)** while maintaining **100.0% integer and decimal place-value invariance**.

---

### 5.2 Vocabulary Scaling Law ($V = 2,048 \to 32,768$)

![Figure 2: Vocabulary Scaling Law](docs/figures/fig2_vocab_scaling.svg)

| Vocab Budget $V$ | `Byte-BPE` (All B/tok) | `Regex-BPE` (All B/tok) | `Unigram-LM` (All B/tok) | **PRISM (All B/tok)** | PRISM Prose | PRISM Code | PRISM Case-OOD | PRISM Advantage vs. `Regex-BPE` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2,048** | 1.835 | 1.937 | 1.978 | **2.152** | 2.829 | 2.439 | 1.841 | **+11.1%** |
| **4,096** | 1.958 | 2.052 | 2.116 | **2.377** | 3.340 | 2.652 | 2.000 | **+15.8%** |
| **8,192** | 2.112 | 2.176 | 2.197 | **2.564** | 3.942 | 2.896 | 2.217 | **+17.8%** |
| **16,384** | 2.252 | 2.233 | 2.228 | **2.925** | 4.480 | 3.090 | 2.403 | **+31.0%** |
| **32,768** | 2.336 | 2.244 | 2.233 | **3.045** | **5.066** | **3.207** | **2.512** | **+35.7%** |

**Breaking the Pre-Tokenization Ceiling**: Notice how `Regex-BPE` and `Unigram-LM` virtually flatline between $V = 8,192$ (`2.176`) and $V = 32,768$ (`2.244`, only `+3.1%` gain for `4x` larger embedding tables!) because isolated word pre-tokens are already saturated. By contrast, PRISM reinvests freed case-duplicate and bridge slots into PMI-gated syntactic idioms and radix-1000 atoms, scaling smoothly to **`3.045` B/tok overall (`5.066` B/tok on Prose, `3.207` B/tok on Code)**.

---

### 5.3 Stepwise Component Ablation Study ($V = 16,384$)

![Figure 3: Stepwise Component Ablation Study](docs/figures/fig3_ablation_study.svg)

| Ablation Stage ($V = 16,384$) | Overall B/tok | Prose B/tok | Code B/tok | Math/Hex B/tok | Case-OOD B/tok | Rényi $\eta_{2.5}$ | Active Vocab % | Stem Share % | Int / Dec Align % | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A0**: Base Viterbi Lattice | 2.2284 | 3.0890 | 2.5305 | 1.3821 | 1.9117 | 0.4089 | 38.26% | 0.00% | 99.0 / 99.5% | 0.220 s |
| **A1**: + Radix-1000 & Hex Align | 2.4083 | 3.1238 | 2.5488 | **1.8244** | 1.9652 | 0.4069 | 38.68% | 0.00% | **100 / 100%** | 0.209 s |
| **A2**: + Case Morphisms (`<\|cap\|>`, `<\|upper\|>`) | 2.4265 | 3.2307 | 2.5186 | 1.8223 | **2.2230** | 0.4059 | 37.45% | **61.94%** | **100 / 100%** | 0.250 s |
| **A3**: + PMI Superwords (**Full PRISM**) | **2.9251** | **4.4801** | **3.0898** | **2.0928** | **2.4032** | **0.4253** | **45.62%** | **65.64%** | **100 / 100%** | 0.288 s |

Every architectural mechanism produces a clean, orthogonal jump on its target axis:
1. **`A0 -> A1` (+Radix-1000 & Hex Fences)**: Lifts Math/Hex compression by **+32.0%** (`1.382` $\to$ `1.824`) and locks Integer & Decimal Place-Value Invariance to **100.0%**.
2. **`A1 -> A2` (+Reversible Case Morphisms)**: Lifts Case-OOD compression by **+13.1%** (`1.965` $\to$ `2.223`) and jumps Case-Variant Semantic Stem Sharing from **`0.0%` to `61.9%–95.5%`**.
3. **`A2 -> A3` (+PMI Superwords)**: Lifts Prose by **+38.7%** (`3.231` $\to$ `4.480`), Code by **+22.7%** (`2.519` $\to$ `3.090`), Active Held-Out Vocabulary Utilization from **`37.5%` to `45.6%`** (vs. `33.4%` for `Regex-BPE`), and Rényi Efficiency $\eta_{2.5}$ to **`0.4253`**. Full 16k model training completes in **`0.288 seconds`** on `2.89 MB` (~`10.0 MB/s` training speed).

---

### 5.4 Structural Alignment & Active Vocabulary Utilization

![Figure 5: Arithmetic Invariance, Morphological Root Sharing & Active Vocabulary](docs/figures/fig5_structural_invariance.svg)

- **Arithmetic Place-Value Invariance**: Evaluated across 200 triplets `(" 482", "19482", " 7053482")` and 200 decimal pairs `("3.1429", "128.14275")`. `Byte-BPE` drops to **45.0%** at $V=16\text{k}$ and **31.5%** at $V=32\text{k}$ as arbitrary multi-digit merges proliferate; `Regex-BPE` scores **71.0%** due to left-to-right $\bmod 3$ phase shifts. **PRISM scores 100.0% across every vocabulary size.**
- **Semantic Root Embedding Continuity**: Across unseen `TitleCase` and `ALL-CAPS` probes of learned lowercase words, **PRISM preserves the exact root token ID on 95.5% ($V=2\text{k}$), 87.2% ($V=4\text{k}$), 73.9% ($V=8\text{k}$), and 65.6% ($V=16\text{k}$)** of variants (the remainder being words frequent enough to earn dedicated 1-token capitalized entries!), compared to **0.0%** for all baselines.

---

### 5.5 Hardware Throughput: Zen 5 AVX-512 CPU vs. RTX 5070 Ti Blackwell GPU

![Figure 4: Hardware Throughput Scaling](docs/figures/fig4_hardware_throughput.svg)

![Figure 6: RTX 5070 Ti Batch Saturation & Emitted Token Length Spectrum](docs/figures/fig6_gpu_payload_and_token_dist.svg)

#### Table A: AMD Ryzen 5 9600X (6C/12T) Multi-Core Scaling ($V = 16,384$, 16 MB Payload)

| CPU Threads | Encode Throughput (MB/s) | Token Rate (Million Tok/s) | Parallel Speedup |
| :---: | :---: | :---: | :---: |
| **1 Thread** | 39.64 MB/s | 14.21 MTok/s | 1.00x |
| **2 Threads** | 68.09 MB/s | 24.41 MTok/s | 1.72x |
| **4 Threads** | 127.11 MB/s | 45.57 MTok/s | 3.21x |
| **6 Threads** | 167.96 MB/s | 60.21 MTok/s | 4.24x |
| **8 Threads** | 205.76 MB/s | 73.76 MTok/s | 5.19x |
| **12 Threads (SMT)** | **217.66 MB/s** | **78.02 MTok/s** | **5.49x** |
| **CPU 1-Thread Decode** | **534.70 MB/s** | **191.65 MTok/s** | — |

#### Table B: NVIDIA GeForce RTX 5070 Ti (Blackwell SM 12.0, 70 SMs) Payload Scaling ($V = 16,384$)

| Payload Size | Emitted Tokens | End-to-End PCIe Encode (Host $\to$ GPU $\to$ Host) | VRAM Kernel Encode Latency | VRAM Lattice Encode Throughput | VRAM Parallel Decode Latency | VRAM Parallel Decode Throughput |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **64 KB** | 16,861 | 19.09 MB/s | 3.05 ms | 20.53 MB/s | 0.042 ms | 1,501.5 MB/s (1.50 GB/s) |
| **256 KB** | 63,467 | 73.50 MB/s | 3.08 ms | 81.18 MB/s | 0.091 ms | 2,744.3 MB/s (2.74 GB/s) |
| **1 MB** | 339,243 | 268.62 MB/s | 3.30 ms | 302.65 MB/s | 0.065 ms | 15,469.9 MB/s (15.47 GB/s) |
| **4 MB** | 1,405,318 | 605.78 MB/s | 5.48 ms | 729.72 MB/s | 0.097 ms | **41,171.9 MB/s (41.17 GB/s)** |
| **16 MB** | 5,727,280 | 774.15 MB/s | 17.37 ms | 920.95 MB/s | 0.414 ms | 38,685.2 MB/s (38.69 GB/s) |
| **32 MB** | 11,450,818 | **802.71 MB/s** | 32.52 ms | **983.96 MB/s** | 0.796 ms | **40,221.0 MB/s (40.22 GB/s)** |

*(At $V = 2,048$ and $V = 4,096$, smaller active Trie footprints in GPU L2 cache push RTX 5070 Ti VRAM Lattice Encode even higher to **`1,472.95 MB/s` (`1.47 GB/s`)** and **`1,303.03 MB/s` (`1.30 GB/s`)**, respectively.)*

---

### 5.6 Qualitative Tokenization Trace & Verification

Running `./bin/prism inspect models/prism_16k.prsm` on a mixed prose, case-variant, integer, decimal, and code expression illustrates all mechanisms acting in concert:

```text
Input: "The Architecture and ARCHITECTURE of Transformer and TRANSFORMER models: 1234567 + 89567 = 1324134, pi = 3.1415926"
Bytes: 114 -> 42 tokens (2.714 bytes/tok) | Roundtrip: EXACT

  [  3] id=10204  cost=21.42b  " Architecture"     <- Frequent TitleCase earned dedicated 1-token slot
  [  4] id=274    cost=12.20b  " and"
  [  5] id=263    cost=12.50b  <|upper|>           <- Rare ALL-CAPS routed via morphism to lowercase root!
  [  6] id=9364   cost=20.29b  " architecture"
  [  7] id=283    cost=12.62b  " of"
  [  8] id=262    cost=12.71b  <|cap|>             <- Both TitleCase & ALL-CAPS share exact root id=12862!
  [  9] id=12862  cost=22.35b  " transformer"
  [ 10] id=274    cost=12.20b  " and"
  [ 11] id=263    cost=12.50b  <|upper|>
  [ 12] id=12862  cost=22.35b  " transformer"
  ...
  [ 16] id=49     cost=10.21b  "1"                 <- Right-aligned Radix-1000 integer factorization:
  [ 17] id=3062   cost=18.05b  "234"               <-   1234567 -> "1" | "234" | "567" (id=2620)
  [ 18] id=2620   cost=18.05b  "567"               <-   89567   -> "8" | "9"   | "567" (id=2620)
  ...
  [ 37] id=51     cost=10.69b  "3"                 <- Decimal-anchored fractional factorization:
  [ 38] id=46     cost=8.93b   "."                 <-   3.1415926 -> "3" | "." | "141" | "592" | "6"
  [ 39] id=4160   cost=17.77b  "141"
  [ 40] id=2702   cost=17.98b  "592"
  [ 41] id=54     cost=11.01b  "6"
```

### 5.7 Correctness, Totality & Fuzz Verification
All 8 verification suites in [tests/test_prism.py](file:///home/biz/antigravity/tests/test_prism.py) pass in `0.31s`:
- **All 256 raw byte values (`0x00..0xFF`)** & **300 randomized binary / broken-UTF8 / adversarial case fuzz rounds**: 100% lossless (`decode(encode(blob)) == blob`) and strict $K \le N$.
- **Random Token-ID Stream Totality**: 100 random ID streams (including stacked `[<|cap|>, <|cap|>, <|upper|>]` and EOF trailing morphisms) decode deterministically and match bit-for-bit between CPU and CUDA GPU.
- **Stateful Streaming UTF-8 + Morphism Decoder (`PrismStreamDecoder`)**: Token-by-token generation across split multi-byte UTF-8 codepoints and pending morphisms never emits spurious `U+FFFD` replacement characters.
- **Multi-Megabyte GPU-CPU Bit-Exact Parity**: `encode_bytes(..., device="cpu", num_threads=12) == encode_bytes(..., device="gpu")` across mixed prose, code, numbers, emoji, and random binary payloads.

---

## 6. Reproducibility Commands

```bash
# 1. Build C++23 AVX-512 + CUDA Blackwell shared library, CLI, and evaluation binaries
make -j12

# 2. Run correctness, fuzzing, streaming, and GPU-CPU bit-parity test suite
make test

# 3. Reproduce full vocabulary scaling, ablation, and hardware throughput readings + SVG figures
python3 benchmarks/collect_report_data.py
python3 benchmarks/generate_figures.py
```
