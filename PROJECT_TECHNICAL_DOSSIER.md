# PRISM Tokenizer — Complete Technical Dossier & Raw Experimental Reference

> **Purpose of this Document**: Self-contained, exhaustive master technical specification, mathematical proofs, systems architecture breakdown, codebase map, and complete raw benchmark readings for **PRISM** (**P**lace-aligned **R**eversible **I**nformation-theoretic **S**ubword **M**orphism Tokenizer). Designed as a single-source reference for downstream report/paper/README generation agents.

---

## 1. Project Identity & Environment Metadata

- **Project Name**: **PRISM** (**P**lace-aligned **R**eversible **I**nformation-theoretic **S**ubword **M**orphism Tokenizer)
- **Naming Rationale**:
  1. *Optical Metaphor*: Like an optical prism refracting mixed white light into orthogonal spectral bands and recombining them losslessly, PRISM factors a raw byte stream into orthogonal syntactic case operators (`<|cap|>`, `<|upper|>`), semantic lowercase roots, and decimal-anchored $10^{3k}$ numerical bands, recombining them bit-for-bit losslessly on decode.
  2. *Literal Backronym*: **P**lace-aligned · **R**eversible · **I**nformation-theoretic · **S**ubword · **M**orphism.
- **Repository**: `https://github.com/nur0078/prism-tokenizer` (Private)
- **Local Workspace Root**: `/home/biz/antigravity`
- **Hardware Testbed**:
  - **CPU**: AMD Ryzen 5 9600X (6 Physical Cores / 12 Threads, Zen 5 Microarchitecture, `AVX2` + `AVX-512F/BW/VL/VBMI/VNNI/BF16`)
  - **GPU**: NVIDIA GeForce RTX 5070 Ti (Blackwell Architecture, Compute Capability `SM 12.0`, `70` Streaming Multiprocessors, `49,152` B Static Shared Memory/Block, `16,303 MiB` GDDR7 VRAM)
- **Toolchain**:
  - **C++ Compiler**: GCC `g++ 15.2.0` (`-std=c++23 -O3 -march=native -mtune=native -fPIC -pthread`)
  - **CUDA Compiler**: NVIDIA `nvcc 13.3` (`V13.3.73`, CUDA Driver `13.5`, `-std=c++20 -O3 -arch=native` targeting `sm_120`)
  - **Python Runtime**: Python `3.14.4` (zero external third-party dependencies; native `ctypes` C-ABI binding)

---

## 2. Five Structural Pathologies of Legacy LLM Tokenizers

Every emitted token in a Transformer incurs $\mathcal{O}(T^2)$ prefill self-attention FLOPs, $\mathcal{O}(T)$ KV-cache memory, and $\mathcal{O}(T)$ autoregressive decode steps, while every vocabulary entry costs $2 \cdot d_{\text{model}}$ embedding/unembedding parameters. Existing tokenizers (`Byte-BPE`, GPT-4 `cl100k_base`/`o200k_base` `Regex-BPE`, Llama-3, and `SentencePiece` Unigram LM) suffer from five core bottlenecks:

1. **The Greedy Merge Trap & Dead Bridge ("Glitch") Tokens**:
   - BPE builds vocabularies greedily bottom-up and encodes greedily by merge priority rank. Minting `" photosynthesis"` requires minting intermediate bridge tokens (`" phot"`, `" photosyn"`). Once longer tokens absorb those contexts, 15–35% of BPE vocabulary entries become dead/near-zero-frequency bridge tokens that waste embedding parameters and produce under-trained "glitch token" behaviors.
2. **The Pre-Tokenization Regex Ceiling**:
   - GPT-4 (`cl100k`/`o200k`) splits input text with hard regular expressions (`'s|'t| ?\p{L}+|\p{N}{1,3}|...`) before running BPE. Because merges can never cross regex split walls, ubiquitous multi-word and syntactic code idioms (`" of the"`, `" in the"`, `"std::"`, `"self."`, `"\n    "`, `" != "`, `"://"`) remain permanently multi-token regardless of how large $V$ scales (causing `Regex-BPE` compression to plateau at `~2.24` bytes/token between $V = 8\text{k}$ and $V = 32\text{k}$). Conversely, naively dropping regex pre-tokenization causes raw-frequency BPE to glue words across noisy punctuation (`"the,"`, `"value).\n"`).
3. **The Case-Duplication Embedding Tax & OOD Fragmentation**:
   - Standard vocabularies allocate completely separate orthogonal token IDs to `" architecture"`, `" Architecture"`, and `" ARCHITECTURE"`. Medium-frequency words only earn a lowercase slot; when capitalized at sentence starts, title headings, or `SCREAMING_SNAKE_CASE` constants, they shatter into 4–6 arbitrary subword fragments with **0% embedding sharing** with their lowercase root.
4. **Positional Place-Value Scrambling in Numbers**:
   - Left-to-right `\p{N}{1,3}` digit chunking splits `1234567` into `["123", "456", "7"]` and `89567` into `["895", "67"]`. Even though both integers end in `567`, they share **zero** token IDs because digit groupings shift phase whenever $\text{len}(\text{digits}) \bmod 3$ changes. Similarly, raw `Byte-BPE` merges arbitrary multi-digit strings (`"10000"`, `"202"`), collapsing integer place-value consistency to `31.5%` at $V = 32\text{k}$.
5. **Sequential Merge Dependencies on GPUs**:
   - Priority-rank BPE merge replay mutates linked lists sequentially per word, preventing massively parallel GPU execution and keeping tokenization CPU-bound in high-throughput training/inference pipelines.

---

## 3. Mathematical Formulation & Core Algorithms

### 3.1 Token ID Space & Reserved Vocabulary Layout

For any target vocabulary size $V \ge 264$:
- **`0 .. 255` (`256` tokens)**: Raw single-byte literals `0x00 .. 0xFF` (`id == raw_byte`). Guarantees 100% `<unk>`-free coverage of arbitrary UTF-8 and raw binary streams, and allows `id < 256` decoding in zero table lookups.
- **`256 .. 261` (`6` control tokens)**:
  - `256`: `<|pad|>` (`FLAG_SPECIAL`)
  - `257`: `<|bos|>` (`FLAG_SPECIAL`)
  - `258`: `<|eos|>` (`FLAG_SPECIAL`)
  - `259`: `<|eot|>` (`FLAG_SPECIAL`, end-of-turn)
  - `260`: `<|fim_pre|>` (`FLAG_SPECIAL`, fill-in-middle prefix)
  - `261`: `<|fim_suf|>` (`FLAG_SPECIAL`, fill-in-middle suffix)
- **`262 .. 263` (`2` reversible morphism operators)**:
  - `262`: `<|cap|>` (`FLAG_MORPHISM` — capitalizes first ASCII letter of immediately following token)
  - `263`: `<|upper|>` (`FLAG_MORPHISM` — uppercases all ASCII letters of immediately following token)
- **`264 .. V - 1` (`V - 264` learned multi-byte UTF-8 tokens)**:
  - Valid UTF-8 subwords, whole stems, radix numeric atoms (`FLAG_NUMERIC`: `00..99`, `000..999`), indentation/code operators, and PMI-gated cross-boundary superwords (`FLAG_SUPERWORD`), capped at `max_token_bytes <= 32`.

### 3.2 Penalized Minimum Description Length (MDL) Viterbi Lattice

Each token $t \in \mathcal{V}$ stores an unsigned 16-bit fixed-point Q8 cost ($\frac{1}{256}$-bit precision) combining empirical negative log-probability and an explicit **per-token sequence emission penalty** $\lambda_{\text{tok}} = 3.75\text{ bits}$ (`960` Q8 units):

$$w(t) = \operatorname{clamp}\!\left(\operatorname{round}\!\left(-256 \log_2 P(t)\right) + 960,\; 256,\; 62000\right)$$

Given an input byte chunk $X = x_0 x_1 \dots x_{N-1}$, the encoder solves the global shortest-path dynamic program $D[0] = 0$, $D[j] = \min_{(i \to j, \mathbf{e})} \bigl(D[i] + \operatorname{cost}(\mathbf{e})\bigr)$:

$$\mathbf{t}^* = \arg\min_{(t_1, \dots, t_K) \in \mathcal{E}(X)} \sum_{r=1}^{K} w(t_r) = \arg\min_{(t_1, \dots, t_K) \in \mathcal{E}(X)} \left[ -\sum_{r=1}^{K} \log_2 P(t_r) + 3.75 \cdot K \right]$$

- **Why $\lambda_{\text{tok}} = 3.75$ bits matters**: Without $\lambda_{\text{tok}}$, high-frequency single-byte fallback characters (like `' '`, `'e'`, `'t'`) have low $-\log_2 P(b)$ (~5–7 bits), occasionally causing pure unigram Viterbi to split a rare 5-byte word (`22` bits) into two fragments (`14 + 7 = 21` bits). Adding `960` Q8 directly into every token's stored `cost_q8` (including `<|cap|>` and `<|upper|>`) penalizes every extra emitted token by $+3.75$ bits with **zero extra instructions** in the CPU or GPU DP inner loop.
- **Deterministic Tie-Breaking**: Relaxation uses strict inequality (`cand < dp[nxt]`) while iterating $i = 0 \dots N-1$ and testing `(1) 1-byte literal`, `(2) direct Trie matches m = 2..A`, `(3) morphism Trie matches m = 3..A`. Earlier $i$ (longer tokens / fewer total tokens) and direct 1-token matches automatically win exact ties over 2-token morphisms identically on CPU and GPU.

### 3.3 Reversible `O(1)`-Lookback Case Morphisms & Zero-Loop Discovery Theorem

#### Decoder Semantics (Stateless `O(1)` Neighbor Lookback)
For an arbitrary token sequence `ids[0 .. M-1]`:
- Tokens `256..263` (including `<|cap|>` and `<|upper|>`) emit **0 bytes** themselves.
- Any content token `id = ids[r]` (`id < 256` or `id >= 264`) looks back **only 1 step** at `prev = (r > 0) ? ids[r - 1] : 0`:
  - `prev == 262 (<|cap|>)`: Copy `bytes(id)` and clear bit 5 (`c &= ~0x20`) on the **first ASCII letter** (`A..Z` or `a..z`) if it is lowercase `a..z`.
  - `prev == 263 (<|upper|>)`: Copy `bytes(id)` and clear bit 5 (`c &= ~0x20`) on **every ASCII lowercase byte** `a..z`.
  - Otherwise: Copy `bytes(id)` verbatim.
- **Totality & GPU Parallelism**: Every sequence `ids` $\in [0, V)^M$ (including random LLM samples with trailing `<|cap|>` at EOF or consecutive `[<|cap|>, <|upper|>]`) decodes deterministically with **zero invalid states** and **`O(1)` parallel circuit depth**.

#### Encoder Theorem: Zero-Loop `O(1)` Single-Walk Morphism Discovery
Precompute once per chunk ($N \le 1540$ bytes):
- `lower_buf[p] = raw[p] | ((uint8_t)(raw[p] - 'A') < 26 ? 0x20 : 0)` (auto-vectorizes to AVX-512).
- Backward index tables `next_upper[0..N]` and `next_lower[0..N]` recording the nearest position $\ge p$ containing an ASCII uppercase (`A..Z`) or lowercase (`a..z`) byte (sentinel `N`).

At byte position $i$ with maximum span $A = \min(N - i, L_{\max}, \text{max\_span}[i])$:
1. Read `nu1 = next_upper[i]` and `nl1 = next_lower[i]`.
2. **Fast Early Exit**: If `nu1 >= i + A` or `nu1 >= nl1`, then either no ASCII letter exists in `raw[i .. i+A)` or the first ASCII letter is already lowercase `a..z`. Thus **neither `<|cap|>` nor `<|upper|>` can validly match any prefix at $i$**. (~92% of byte positions exit in 2 integer comparisons with zero Trie walks!)
3. **Disjoint Interval Single-Walk**: When `nu1 < i + A && nu1 < nl1`, compute in $O(1)$:
   $$u_1 = \text{nu1} - i, \qquad u_2 = \min\bigl(A,\; \text{next\_upper}[\text{nu1} + 1] - i\bigr), \qquad l_1 = \min\bigl(A,\; \text{nl1} - i\bigr)$$
   Walk `FlatRadixTrie` **once** on `lower_buf + i` up to `morph_avail = max(u2, l1)`. For each matched lowercase token `tok_id` of byte length $m \ge 3$:
   - **If $u_1 < m \le u_2$**: `raw[i .. i+m)` contains **zero** ASCII letters before $u_1$, uppercase at $u_1$, and **zero** uppercase letters in $(u_1, m)$. Hence `CAP(lower_buf[i..i+m)) == raw[i..i+m)` bit-for-bit! Relax `dp[i + m]` with `dp[i] + w(<|cap|>) + w(tok_id)`.
   - **Else if $u_2 < m \le l_1$**: `raw[i .. i+m)` contains $\ge 2$ uppercase letters and **zero** lowercase letters. Hence `UPPER(lower_buf[i..i+m)) == raw[i..i+m)` bit-for-bit! Relax `dp[i + m]` with `dp[i] + w(<|upper|>) + w(tok_id)`.
- **Sequence Bound Proof ($K \le N$)**: Because 2-token morphisms are restricted to $m \ge 3$ bytes (minimum `1.50` bytes/token compression, preventing wasteful 2-token encodings of 1- or 2-byte strings) and 1-byte raw tokens always exist, everychunk of $N$ bytes emits at most $N$ tokens.

### 3.4 Decimal-Anchored Radix-1000 & Hex-Byte Structural Fence Transducer

Implemented as `__host__ __device__` `compute_numeric_max_span` in `src/numeric.hpp`:
1. **Hexadecimal Literals (`0x` / `0X`)**: When `0x` or `0X` is not preceded by `[A-Za-z0-9_]` and is followed by $L_h \ge 1$ hex digits `[0-9a-fA-F]`, mandatory split fences are placed before `0x`, right after `0x`, at the end of the hex run, and at right-aligned 2-nibble byte offsets `a + r, a + r + 2, ...` where `r = (L_h % 2 == 1) ? 1 : 2`.
   - Example: `0xdeadbeef` $\to$ `0x` | `de` | `ad` | `be` | `ef`; `0x123` $\to$ `0x` | `1` | `23`.
2. **Identifier Numeric Suffix Exemption**: Maximal decimal digit runs `raw[a..b)` of length $L \le 3$ immediately preceded by `[A-Za-z_]` (`uint32_t`, `int64`, `sha256`, `utf8`, `v2`) receive **no fences**, allowing code identifiers to merge into single tokens.
3. **Decimal Fractions (Left-Aligned $\bmod 3$ from `.`)**: Digit runs immediately following `<digit>.` receive fences at `a`, `b`, and `a + 3, a + 6, ...` ($10^{-1}..10^{-3}$, $10^{-4}..10^{-6}$).
   - Example: `3.1415926` $\to$ `3` | `.` | `141` | `592` | `6`.
4. **Standalone Integers (Right-Aligned $\bmod 3$ toward $10^0$)**: All other digit runs of length $L$ receive fences at `a` (preventing leading spaces `' '` from gluing asymmetrically to numbers!), `b`, and `a + r, a + r + 3, ...` where `r = (L % 3 == 0) ? 3 : (L % 3)`.
   - Example: `1234567` $\to$ `1` | `234` | `567`; `" 89567"` $\to$ `" "` | `89` | `567` (trailing token ID for `"567"` is 100% invariant!).
5. **Backward Conversion to `max_span[0..N)`**: A single backward pass sets `max_span[pos] = min(255, next_fence_after(pos) - pos)`. Clamping `avail = min(avail, max_span[i])` before Trie traversal enforces every fence in **zero inner-loop branches**.

### 3.5 Four-Stage MDL Trainer (`src/trainer.cpp`)

1. **Stratified Sampling & Structural Pre-Segmentation**:
   - Uses full corpus up to `8 MB` (or 8 stratified UTF-8-aligned slices across larger corpora).
   - Scans raw bytes and multi-byte UTF-8 codepoints (`2..4` bytes).
   - Pre-segments respecting `compute_numeric_max_span` fences, indentation runs (`\n` + spaces/tabs up to 16 B), multi-space runs, contractions (`'s`, `'t`, `'re`, `'ve`, `'ll`, `'m`, `'d`), code operator runs (`==`, `!=`, `->`, `::`, `://`), and words (capping spaceless multi-byte CJK runs at `12` bytes / 4 characters so whole sentences do not swallow base characters).
   - Augments the BPE mining pool with lowercase-folded stems of capitalized chunks so semantic roots are always discovered.
2. **Candidate Pool Induction ($1.65 \times V$)**:
   - **Multi-Byte UTF-8 Character Seeding**: Seeds frequent single Unicode codepoints (`2..4` UTF-8 bytes, e.g., CJK, Cyrillic, Arabic, Devanagari, Greek, Emoji) up to `target_learned / 3`.
   - **Structural & Radix Numeric Atom Seeding**: Seeds indentation/operator seeds (`"    "`, `"\n    "`, `"0x"`, `"://"`, `"->"`, `"std::"`, `"self."`), all 100 2-digit numbers `00..99` (for $V \ge 1024$), and all 1,000 3-digit numbers `000..999` (for $V \ge 6144$).
   - **PMI-Gated Cross-Boundary Superwords**: Evaluates bigrams $(w_a, w_b)$ with length $\le 24$ B that do not cross numeric fences or precede `\n`. Requires frequency $\ge \max(4, 2 f_{\min})$ and $\operatorname{PMI}(w_a, w_b) \ge 3.5\text{ bits}$, ranked by $c(w_a, w_b) \cdot \operatorname{PMI}(w_a, w_b)$, rejecting noisy trailing sentence punctuation on alphabetic words (`"the,"`), capped at `target_learned / 6` (~16.7% of learned slots).
   - **Indexed Priority-Queue BPE Subword Miner**: Doubly-linked-list per unique word + pair occurrence index + max-heap discovers subwords in $\mathcal{O}(N \log V)$, filtering for `is_valid_utf8(merged_str)`.
3. **Subword-Dropout Regularized Parallel Lattice EM (5 Rounds)**:
   - Each round runs an **unbiased parallel Viterbi E-step** (`subword_dropout = false`) across all CPU threads to calibrate `cost_q8` without inflating single-byte fallback probabilities.
   - Then runs a **Subword-Dropout E-step** (`subword_dropout = true`: deterministically clamping `max_tok = 6` B on `20%` of chunks `c % 5 == 4` and `max_tok = 4` B on `10%` of chunks `c % 10 == 9`) to measure subword generalization counts `reg_counts[id]`.
4. **Unified Alternative-Path $\Delta\text{MDL}$ Pruning**:
   - Smoothly anneals active vocabulary size down to exact `target_vocab` by scoring every candidate `id >= 264` via `alt = min_cost_excluding(te.bytes, id)` (running the full PRISM lattice including `<|cap|>`/`<|upper|>` while forbidding `id` itself!):
     $$\text{score}(\text{id}) = \bigl(0.75\,c(\text{id}) + 0.25\,c_{\text{reg}}(\text{id})\bigr) \cdot \max\bigl(0,\; \text{alt} - w(\text{id})\bigr) + \text{bonus}_{\text{radix/utf8}}$$
   - Dead BPE bridges ($c = 0 \implies \text{score} = 0$) and redundant capitalized duplicates (small $\text{alt} - w$ via `[<|cap|>, stem]`) are pruned by the exact same MDL objective, followed by one final unbiased E+M calibration pass on the exact $V$-token vocabulary.

---

## 4. Low-Level Systems Architecture (C++23 AVX-512 + CUDA Blackwell SM 12.0)

### 4.1 `FlatRadixTrie` (`src/trie.hpp`)
- **`cost_1[256]`**: 512-byte L1 array of 1-byte Q8 costs.
- **`jump_2[65536]`**: 256-KB L2 direct jump table indexed by `(b0 << 8) | b1`. Eliminates the top 2 highest-branching Trie levels in **1 array read** (and exits immediately in 1 cycle when `jump_2[key2] == 0`).
- **16-Byte Cache-Aligned `Node`**: `{ uint32_t tok_id; uint32_t first_edge; uint16_t cost_q8; uint16_t child_info; uint32_t pad; }` (4 nodes per 64-byte cache line; `cost_q8` is co-located inside `Node` to prevent secondary cache misses).
- **Contiguous `edge_bytes_[]` + Linear/Binary Hybrid**: Child transition bytes live in a packed `uint8_t` array; degrees $\le 12$ use a branch-predictable tight linear scan inside 1 cache line, while degrees $> 12$ use binary search.
- **Unique-Tail Leaf Compression (`TAIL_FLAG = 0x8000`)**: Any node with `subtree_tokens == 1` collapses its entire remaining byte suffix into `tail_pool_[]` + `TailEntry`, comparing up to 16 bytes via unaligned `uint32_t` / `uint64_t` word loads (`tail_equals`).

### 4.2 Canonical Deterministic Chunking (`src/chunker.hpp`)
- Splits arbitrary byte streams into chunks of target `1,024` B (hard maximum `1,536` B, buffer capacity `1,544` B):
  1. First preference in `[pos + 1024, pos + 1536)`: immediately before `\n` (when preceded by non-`\r`, non-`\n` — exact boundary since no PRISM token crosses into `\n`).
  2. Second preference: immediately before ASCII `' '` (after non-space).
  3. Fallback: `pos + 1024`, advancing up to 3 bytes past UTF-8 continuation bytes `(b & 0xC0) == 0x80`.
- **Two Crucial System Guarantees**:
  1. Every chunk fits entirely on the **CPU thread stack in L1d cache** (`~16 KB` stack arrays, **zero heap allocations per chunk**).
  2. `1-Thread CPU`, `12-Thread CPU`, and `70-SM CUDA Blackwell GPU` execute the exact same chunks with identical tie-breaking, yielding **100.0000% bit-for-bit identical token IDs**.

### 4.3 CUDA Blackwell GPU Engine (`src/gpu_prism.cu`)
- **Persistent `GpuContext`**: Uploads `FlatRadixTrie` and flat decode tables (`~0.8–1.4 MB`, resident in RTX 5070 Ti L2 cache) once, and pools dynamic device workspaces (`d_text_buf`, `d_back_workspace`, `d_staging_ids`, `d_out_ids`, `d_chunk_offsets`, `d_cub_temp`) so repeated calls perform **zero `cudaMalloc`/`cudaFree` syscalls**.
- **16-SubWarp Circular-Ring Viterbi Kernel (`prism_viterbi_subwarp_kernel`)**:
  - Block geometry: `128` threads/block = **`16` independent sub-warps of `8` lanes** (`SUBWARP_SIZE = 8`, `sub_mask = 0xFFu << (threadIdx.x & 24)`), processing **16 chunks concurrently per block** (`__launch_bounds__(128, 2)` $\implies$ 32 chunks/SM $\times$ 70 SMs = **2,240 concurrent chunks per GPU wave**).
  - **64-Entry Circular DP Ring**: Because `max_token_bytes <= 32 < 62`, forward DP only addresses `[i, i + 32]`. Replacing `uint32_t dp[1548]` (`6,192` B) with `uint32_t dp_ring[64]` (`256` B, indexed `& 63u` and reset to `GPU_INF_COST` immediately upon reading `dp_ring[i & 63u]`) and folding lowercase on the fly inside `load_byte<LowerFold>` (`__ldg`) shrinks per-chunk `SubWarpScratch` to **`2,592` bytes** (`16 * 2,592 = 41,472 B < 49,152 B` static Shared Memory).
  - **Bit-Packed 64-bit Wave Edges & 32-bit Backpointers**:
    - Wave edges pack `(match_len:6 | morph_code:2 | edge_cost:18 | tok_id:38)` into `uint64_t` (`MAX_WAVE_EDGES = 12`, with exact direct-walk fallback if `overflow` triggers).
    - Backpointers pack `(prev_pos:11 | morph_code:2 | tok_id:19)` (supporting $V < 524,288$) into a single `uint32_t` stored in disjoint L2-cached `d_back_workspace[c_start .. c_start + len - 1]`.
  - **In-Place Reversal & CUB Compaction**: Sub-lane 0 backtracks into `d_staging_ids + c_start`, all 8 sub-lanes reverse `g_out[0..count-1]` in-place, `cub::DeviceScan::ExclusiveSum` computes global token offsets across chunks, and `prism_compact_chunks_kernel` (1 warp/chunk) compacts output tokens coalesced into `d_out_ids`.
- **Massively Parallel 3-Kernel GPU Decoder (`decode_device`)**:
  1. `prism_decode_lengths_kernel`: 1 thread/token writes emitted byte length (`1` for `id < 256`, `0` for `256..263`, `offsets[id+1] - offsets[id]` for `id >= 264`).
  2. `cub::DeviceScan::ExclusiveSum`: Computes exact output byte offset for every token in microseconds.
  3. `prism_decode_scatter_kernel`: 1 thread/token reads `ids[idx]` and `ids[idx - 1]`, scatters token bytes to `d_out_bytes + d_out_offsets[idx]`, and applies `CAP` or `UPPER` in registers — reaching **`41.17 GB/s`** on RTX 5070 Ti.

### 4.4 Binary `.prsm` Model Format (`Tokenizer::save` / `load`)
Little-endian compact binary file (`models/prism_16k.prsm` is **`189.8 KB`** for $V = 16,384$):
- **Header (16 bytes)**:
  - `magic` (`uint32_t`): `0x4D535250` (`"PRSM"`)
  - `version` (`uint32_t`): `1`
  - `vocab_size` (`uint32_t`): $V \ge 264$
  - `flags` (`uint32_t`): Bit 0 = `enable_case_morphism`, Bit 1 = `enable_numeric_alignment`
- **Entries ($V$ records)**:
  - `cost_q8` (`uint16_t`), `token_flags` (`uint8_t`), `byte_len` (`uint16_t`), followed by `byte_len` raw payload bytes.

---

## 5. Complete Repository File Map

| Path | Role & Key Components |
| :--- | :--- |
| `include/prism_c.h` | Stable C-ABI header (`PrismTokenizer`, `PrismStreamDecoder`, `PrismGpuContext`, reserved IDs `256..263`, train/encode/batch/decode/stream/GPU functions). |
| `include/prism.hpp` | Core C++23 `prism::Tokenizer` class, `TokenEntry`, `TokenFlags`. |
| `include/prism_gpu.hpp` | C++23 `prism::GpuContext` & `query_gpu_device()` interface for CUDA execution. |
| `src/trie.hpp` | `FlatRadixTrie`: 64K 2-byte jump table + unique-tail compression (`TAIL_FLAG`). |
| `src/numeric.hpp` | `__host__ __device__` `compute_numeric_max_span` (Radix-1000 right-aligned integers, left-aligned fractions, `0x` byte-aligned hex). |
| `src/chunker.hpp` | `compute_canonical_chunks` (`1024..1536` B deterministic UTF-8-safe chunker). |
| `src/encoder.cpp` | L1-stack CPU Viterbi encoder (`O(1)` `next_upper`/`next_lower`), `min_cost_excluding`, multi-thread staging compaction, `O(1)`-lookback decoder, `.prsm` I/O. |
| `src/trainer.cpp` | Pre-segmenter, multi-byte UTF-8 character seeder, priority-queue BPE miner, PMI superword miner, Subword-Dropout parallel EM, unified $\Delta\text{MDL}$ pruner. |
| `src/gpu_prism.cu` | CUDA Blackwell 16-subwarp 64-entry circular-ring Viterbi kernel + CUB prefix-sum compaction + massively parallel GPU decoder. |
| `src/c_api.cpp` | C-ABI implementation + `PrismStreamDecoder` (`complete_utf8_prefix_len` UTF-8 holdback + pending morphism state) + VRAM benchmark helpers. |
| `src/cli.cpp` | Standalone `bin/prism` CLI (`prism train`, `prism inspect`, `prism bench`). |
| `prism/__init__.py` | Zero-dependency Python `ctypes` SDK (`PrismTokenizer`, `StreamDecoder`, `encode`, `encode_array` zero-boxing `array('I')` fast path, `encode_batch`, `decode`, GPU `device="gpu"`). |
| `tests/test_prism.py` | 8 comprehensive test suites (multi-domain roundtrip, `<\|cap\|>`/`<\|upper\|>` stem sharing, radix/decimal/hex alignment, 300-round binary/broken-UTF8 fuzzer, random ID stream totality, streaming UTF-8 decoder, `.prsm` serialization, multi-MB RTX 5070 Ti vs CPU bit-exact parity). |
| `benchmarks/sota_eval.cpp` | Optimized C++23 implementations of `Byte-BPE` and `o200k`-style `Regex-BPE` + `Unigram-LM` + `PRISM` head-to-head evaluator (Rényi $\eta_{2.5}$, stem sharing, integer/decimal alignment, CPU/GPU throughput). |
| `benchmarks/run_benchmarks.py` | Strictly file-disjoint real-world corpus builder (`/usr/share/doc`, `/usr/lib/python3.14`, `/usr/include/c++/15`, math/hex ledgers, 9-script multilingual, case-OOD) & `models/prism_16k.prsm` builder. |
| `benchmarks/collect_report_data.py` | Full experimental sweep script ($V \in \{2\text{k}, 4\text{k}, 8\text{k}, 16\text{k}, 32\text{k}\}$, 4-stage ablations, 1..12T CPU scaling, 64KB..32MB GPU scaling, token histograms). |
| `benchmarks/generate_figures.py` | Zero-dependency vector SVG chart generator producing `docs/figures/fig1..fig6.svg`. |
| `benchmarks/results/*.json` | Complete persisted experimental readings (`publication_readings.json`, `sota_v2048..32768.json`). |
| `docs/figures/*.svg` | 6 publication-ready vector SVG graphs/bar charts (`fig1` through `fig6`). |
| `models/prism_16k.prsm` | Pre-trained 16,384-token reference PRISM binary model (`189.8 KB`). |
| `Makefile` | Builds `lib/libprism.so`, `bin/prism`, `bin/sota_eval`, `make test`, `make bench`. |

---

## 6. Complete Raw Experimental Readings

### 6.1 Dataset Byte Breakdown (Strictly File-Disjoint 80/20 Split)

- **Training Corpus (`train_total`)**: `3,031,465` bytes (`2.89 MB`)
- **Unseen Held-Out Test Corpus (`test_total`)**: `878,291` bytes (`857.7 KB`) across 5 domains:
  1. **Technical Prose (`test_prose`)**: `228,371` bytes (`223.0 KB` — unseen `/usr/share/doc` files)
  2. **Source Code (`test_code`)**: `408,649` bytes (`399.1 KB` — unseen Python 3.14 stdlib `.py` & GCC 15 C++ `.h` files)
  3. **Math, Decimals & Hex (`test_math`)**: `152,287` bytes (`148.7 KB` — unseen seed arithmetic ledgers, 6-decimal balances, signed rates, 64-bit `0x` hex addresses)
  4. **Multilingual UTF-8 (`test_multi`)**: `48,720` bytes (`47.6 KB` — unseen passages across Chinese, Japanese, Arabic, Russian, Korean, Hindi, German, French, Greek + ZWJ Emoji)
  5. **Case-Perturbed OOD (`test_case_ood`)**: `40,260` bytes (`39.3 KB` — unseen prose & code perturbed into `Title Case`, `ALL-CAPS`, and mixed `CamelCase`/`SCREAMING_SNAKE_CASE`)

### 6.2 Metric Definitions
- **Compression (`Bytes / Token`)**: $\text{UTF-8 Byte Length} / \text{Emitted Token Count}$ (higher is better; inversely proportional to sequence length $T$).
- **Rényi Efficiency ($\eta_{2.5}$)**: $\frac{1}{1 - \alpha} \log_2 \bigl(\sum_t P(t)^\alpha\bigr) / \log_2 V$ at $\alpha = 2.5$ on the held-out corpus (Zouhar et al., ACL 2023).
- **Active Learned Vocab (`Active %`)**: Percentage of learned tokens (`IDs 264..V-1`) activated at least once on the unseen `878 KB` held-out test set (higher = fewer dead bridge tokens).
- **Semantic Stem Share (`Stem %`)**: Across 200 medium-frequency words (`len 5..14`) that earned a single lowercase token ID `s_id`, percentage of unseen `TitleCase` and `ALL-CAPS` probes whose tokenization contains `s_id`.
- **Integer Place-Value Invariance (`IntAl %`)**: Across 200 triplets `(" <3d>", "<1-2d><3d>", " <4-5d><3d>")` sharing low 3 digits `100..999`, percentage where all three share the exact same final token ID.
- **Decimal Place-Value Invariance (`DecAl %`)**: Across 200 pairs `("<1d>.<3d><1d>", "<3d>.<3d>75")` sharing tenths-thousandths digits, percentage where the token ID immediately following `'.'` matches identically.

---

### 6.3 Full Head-to-Head SOTA Tables Across All 5 Vocabulary Sizes

#### Vocabulary Budget $V = 2,048$
| Model | Overall B/tok | Prose B/tok | Code B/tok | Math/Hex B/tok | Multi B/tok | Case-OOD B/tok | Rényi $\eta_{2.5}$ | Active % | Stem % | IntAl % | DecAl % | CPU-1T (MB/s) | CPU-12T (MB/s) | GPU VRAM Enc (MB/s) | GPU VRAM Dec (MB/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Byte-BPE** | 1.8355 | 2.2242 | 1.7470 | 1.8003 | 1.5347 | 1.5741 | 0.4006 | 80.66% | 0.00% | 100.0% | 79.0% | 79.93 | — | — | — |
| **Regex-BPE (`o200k`)** | 1.9370 | 2.3406 | 2.1222 | 1.4255 | 1.5415 | 1.6197 | 0.5735 | 78.31% | 0.00% | 84.5% | 100.0% | 86.95 | — | — | — |
| **Unigram-LM** | 1.9784 | 2.5378 | 2.2785 | 1.3330 | 1.3865 | 1.5974 | 0.5286 | 84.08% | 0.00% | 100.0% | 100.0% | 113.33 | — | — | — |
| **PRISM (Ours)** | **2.1518** | **2.8290** | **2.4389** | **1.4913** | 1.3567 | **1.8412** | 0.5484 | **86.88%** | **95.54%** | **100.0%** | **100.0%** | 68.79 | **320.53** | **1,472.95** | **32,956.5** |

#### Vocabulary Budget $V = 4,096$
| Model | Overall B/tok | Prose B/tok | Code B/tok | Math/Hex B/tok | Multi B/tok | Case-OOD B/tok | Rényi $\eta_{2.5}$ | Active % | Stem % | IntAl % | DecAl % | CPU-1T (MB/s) | CPU-12T (MB/s) | GPU VRAM Enc (MB/s) | GPU VRAM Dec (MB/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Byte-BPE** | 1.9581 | 2.4762 | 1.8345 | 1.9028 | 1.6751 | 1.6478 | 0.3594 | 59.84% | 0.00% | 99.5% | 76.5% | 78.48 | — | — | — |
| **Regex-BPE (`o200k`)** | 2.0525 | 2.5550 | 2.2303 | 1.4833 | 1.6873 | 1.6943 | 0.5258 | 60.73% | 0.00% | 74.0% | 100.0% | 88.03 | — | — | — |
| **Unigram-LM** | 2.1158 | 2.8395 | 2.4088 | 1.3535 | 1.6934 | 1.6954 | 0.4792 | 76.10% | 0.00% | 100.0% | 100.0% | 95.39 | — | — | — |
| **PRISM (Ours)** | **2.3774** | **3.3401** | **2.6524** | 1.5568 | 1.6771 | **2.0004** | 0.4987 | **79.88%** | **87.19%** | **100.0%** | **100.0%** | 58.79 | **271.33** | **1,303.03** | **35,152.3** |

#### Vocabulary Budget $V = 8,192$
| Model | Overall B/tok | Prose B/tok | Code B/tok | Math/Hex B/tok | Multi B/tok | Case-OOD B/tok | Rényi $\eta_{2.5}$ | Active % | Stem % | IntAl % | DecAl % | CPU-1T (MB/s) | CPU-12T (MB/s) | GPU VRAM Enc (MB/s) | GPU VRAM Dec (MB/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Byte-BPE** | 2.1120 | 2.8754 | 1.9762 | 1.9555 | 1.6914 | 1.7528 | 0.3210 | 51.77% | 0.00% | 98.5% | 73.0% | 73.29 | — | — | — |
| **Regex-BPE (`o200k`)** | 2.1763 | 2.9072 | 2.3659 | 1.4984 | 1.6996 | 1.8300 | 0.4845 | 51.14% | 0.00% | 71.0% | 100.0% | 87.33 | — | — | — |
| **Unigram-LM** | 2.1969 | 3.0354 | 2.4924 | 1.3718 | **1.7643** | 1.8330 | 0.4413 | 59.47% | 0.00% | 99.5% | 100.0% | 84.25 | — | — | — |
| **PRISM (Ours)** | **2.5635** | **3.9419** | **2.8965** | 1.5568 | **1.7643** | **2.2171** | 0.4582 | **62.97%** | **73.91%** | **100.0%** | **100.0%** | 49.17 | **232.98** | **1,130.48** | **36,207.5** |

#### Vocabulary Budget $V = 16,384$ *(Primary Reference Point — `000..999` Full Radix-1000 Seeded)*
| Model | Overall B/tok | Prose B/tok | Code B/tok | Math/Hex B/tok | Multi B/tok | Case-OOD B/tok | Rényi $\eta_{2.5}$ | Active % | Stem % | IntAl % | DecAl % | CPU-1T (MB/s) | CPU-12T (MB/s) | GPU VRAM Enc (MB/s) | GPU VRAM Dec (MB/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Byte-BPE** | 2.2523 | 3.3443 | 2.0516 | 2.1162 | 1.6976 | 1.8455 | 0.2892 | 43.88% | 0.00% | 45.0% | 69.5% | 72.60 | — | — | — |
| **Regex-BPE (`o200k`)** | 2.2333 | 3.0656 | 2.4335 | 1.4989 | 1.7059 | 1.9457 | 0.4485 | 33.39% | 0.00% | 71.0% | 100.0% | 84.70 | — | — | — |
| **Unigram-LM** | 2.2284 | 3.0890 | 2.5305 | 1.3821 | **1.7733** | 1.9117 | 0.4089 | 38.26% | 0.00% | 99.0% | 99.5% | 72.24 | — | — | — |
| **PRISM (Ours)** | **2.9251** | **4.4801** | **3.0898** | **2.0928** | 1.7710 | **2.4032** | 0.4253 | **45.62%** | **65.64%** | **100.0%** | **100.0%** | 41.24 | **205.31** | **976.78** | **38,251.3** |

#### Vocabulary Budget $V = 32,768$
| Model | Overall B/tok | Prose B/tok | Code B/tok | Math/Hex B/tok | Multi B/tok | Case-OOD B/tok | Rényi $\eta_{2.5}$ | Active % | Stem % | IntAl % | DecAl % | CPU-1T (MB/s) | CPU-12T (MB/s) | GPU VRAM Enc (MB/s) | GPU VRAM Dec (MB/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Byte-BPE** | 2.3364 | 3.4631 | 2.1316 | 2.2144 | 1.6996 | 1.9337 | 0.2649 | 30.57% | 0.00% | 31.5% | 60.5% | 65.18 | — | — | — |
| **Regex-BPE (`o200k`)** | 2.2437 | 3.0869 | 2.4473 | 1.4992 | 1.7080 | 1.9761 | 0.4386 | 28.16% | 0.00% | 71.0% | 100.0% | 84.76 | — | — | — |
| **Unigram-LM** | 2.2328 | 3.0898 | 2.5349 | 1.3824 | 1.7755 | 1.9512 | 0.3966 | **29.30%** | 0.00% | 99.0% | 99.5% | 65.09 | — | — | — |
| **PRISM (Ours)** | **3.0449** | **5.0659** | **3.2072** | **2.0928** | **1.7938** | **2.5122** | 0.3984 | 28.70% | **67.15%** | **100.0%** | **100.0%** | 34.78 | **173.14** | **897.70** | **39,894.5** |

---

### 6.4 Stepwise Component Ablation Study ($V = 16,384$)

| Stage | Configuration Enabled | Superwords | Numeric Atoms | Overall B/tok | Prose B/tok | Code B/tok | Math/Hex B/tok | Multi B/tok | Case-OOD B/tok | Rényi $\eta_{2.5}$ | Active % | Stem Share % | Int / Dec Align % | Train Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A0** | Base Penalized-MDL Viterbi Lattice | 0 | 58 | 2.2284 | 3.0890 | 2.5305 | 1.3821 | 1.7732 | 1.9117 | 0.4089 | 38.26% | 0.00% | 99.0% / 99.5% | 0.220 s |
| **A1** | `A0` + Radix-1000 & Hex Fences | 0 | 1,100 | 2.4083 | 3.1238 | 2.5488 | **1.8244** | **1.7846** | 1.9652 | 0.4069 | 38.68% | 0.00% | **100% / 100%** | 0.209 s |
| **A2** | `A1` + Case Morphisms (`<\|cap\|>`, `<\|upper\|>`) | 0 | 1,100 | 2.4265 | 3.2307 | 2.5186 | 1.8223 | 1.7823 | **2.2230** | 0.4059 | 37.45% | **61.94%** | **100% / 100%** | 0.250 s |
| **A3** | `A2` + PMI Superwords (**Full PRISM**) | 2,451 | 1,100 | **2.9251** | **4.4801** | **3.0898** | **2.0928** | 1.7710 | **2.4032** | **0.4253** | **45.62%** | **65.64%** *(C++ probe)* | **100% / 100%** | 0.288 s |

*(Note: In `collect_report_data.py` whitespace-split Python probe vs `sota_eval.cpp` byte-scanned probe, `A3` stem sharing measures `57.79%` and `65.64%` respectively because ultra-frequent capitalized words earn dedicated 1-token slots while all remaining TitleCase/UPPERCASE probes share their exact lowercase root token ID.)*

---

### 6.5 CPU Thread-Scaling & Decode Throughput (`AMD Ryzen 5 9600X`, $V = 16,384$, 16 MB Buffer)

| Execution Mode | Threads | Throughput (MB/s) | Token Rate (MTok/s) | Speedup vs. 1T |
| :--- | :---: | :---: | :---: | :---: |
| Native C-ABI Encode | 1 | 39.64 MB/s | 14.21 MTok/s | 1.00x |
| Native C-ABI Encode | 2 | 68.09 MB/s | 24.41 MTok/s | 1.72x |
| Native C-ABI Encode | 4 | 127.11 MB/s | 45.57 MTok/s | 3.21x |
| Native C-ABI Encode | 6 | 167.96 MB/s | 60.21 MTok/s | 4.24x |
| Native C-ABI Encode | 8 | 205.76 MB/s | 73.76 MTok/s | 5.19x |
| **Native C-ABI Encode** | **12 (SMT)** | **217.66 MB/s** | **78.02 MTok/s** | **5.49x** |
| **Native C-ABI Decode** | **1** | **534.70 MB/s** | **191.65 MTok/s** | — |

*(Systems Note on Python FFI Boxing: Returning `list[int]` in Python boxes millions of `PyLongObject`s on the heap and caps apparent Python throughput to `~59 MB/s`; PRISM's `tok.encode_array(...)` returns a contiguous C `uint32` `array.array('I')` buffer via a single `memcpy`, preserving full native C++/CUDA speed inside Python.)*

---

### 6.6 GPU Payload Scaling (`NVIDIA GeForce RTX 5070 Ti` Blackwell SM 12.0, $V = 16,384$)

| Payload Size | Exact Bytes | Emitted Tokens | End-to-End PCIe Encode (Host $\to$ GPU $\to$ Host) | Pure VRAM Encode Kernel (ms) | Pure VRAM Lattice Encode (MB/s) | Pure VRAM Decode Kernel (ms) | Pure VRAM Parallel Decode (MB/s & GB/s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **64 KB** | 65,536 | 16,861 | 19.09 MB/s | 3.05 ms | 20.53 MB/s | 0.042 ms | 1,501.54 MB/s (**1.50 GB/s**) |
| **256 KB** | 262,144 | 63,467 | 73.50 MB/s | 3.08 ms | 81.18 MB/s | 0.091 ms | 2,744.31 MB/s (**2.74 GB/s**) |
| **1 MB** | 1,048,576 | 339,243 | 268.62 MB/s | 3.30 ms | 302.65 MB/s | 0.065 ms | 15,469.91 MB/s (**15.47 GB/s**) |
| **4 MB** | 4,194,304 | 1,405,318 | 605.78 MB/s | 5.48 ms | 729.72 MB/s | 0.097 ms | **41,171.92 MB/s (41.17 GB/s)** |
| **16 MB** | 16,777,216 | 5,727,280 | 774.15 MB/s | 17.37 ms | 920.95 MB/s | 0.414 ms | 38,685.17 MB/s (**38.69 GB/s**) |
| **32 MB** | 33,554,432 | 11,450,818 | **802.71 MB/s** | 32.52 ms | **983.96 MB/s** | 0.796 ms | 40,220.97 MB/s (**40.22 GB/s**) |

---

### 6.7 Token Byte-Length & Vocabulary Composition Distributions ($V = 16,384$)

- **Learned Vocabulary Composition (`16,120` learned slots = `16,384 - 264`)**:
  - `2 bytes`: `612` tokens (`3.80%`)
  - `3 bytes`: `2,088` tokens (`12.95%`) *(includes 1,000 Radix-1000 `000..999` atoms + 3-byte UTF-8 CJK characters)*
  - `4–6 bytes`: `5,968` tokens (`37.02%`)
  - `7–10 bytes`: `5,060` tokens (`31.39%`)
  - `11–32 bytes`: `2,392` tokens (`14.84%`)
  - *(Of the `16,120` learned tokens, `2,451` are flagged `FLAG_SUPERWORD` and `1,100` are flagged `FLAG_NUMERIC`.)*
- **Emitted Token Distribution on Unseen Held-Out Corpus (`300,262` total tokens for `878,291` bytes)**:
  - `Morphism operators` (`<|cap|>` = `1,689`, `<|upper|>` = `1,674`): `3,363` tokens (`1.12%`)
  - `1-byte literals` (punctuation, delimiters, single digits, spaces): `152,204` tokens (`50.69%`)
  - `2-byte tokens`: `41,675` tokens (`13.88%`)
  - `3-byte tokens`: `30,968` tokens (`10.31%`)
  - `4–6 byte tokens`: `33,010` tokens (`10.99%`)
  - `7–10 byte tokens`: `27,650` tokens (`9.21%`)
  - `11+ byte tokens` (long stems & PMI superwords): `11,392` tokens (`3.79%`)

---

### 6.8 Qualitative Token-by-Token Inspection Traces (`models/prism_16k.prsm`)

#### Trace 1: Case Morphisms (`<|cap|>`, `<|upper|>`) + Dedicated Frequent Capitalized Words + Radix-1000 & Decimal Alignment
```text
Command:
  ./bin/prism inspect models/prism_16k.prsm \
    "The Architecture and ARCHITECTURE of Transformer and TRANSFORMER models: 1234567 + 89567 = 1324134, pi = 3.1415926"

Output (114 bytes -> 42 tokens, 2.714 bytes/tok, Exact roundtrip: PASS):
  [  0..2] "T", "h", "e"
  [  3] id=10204  cost=21.42b  " Architecture"     # High-frequency TitleCase kept its own 1-token slot
  [  4] id=274    cost=12.20b  " and"
  [  5] id=263    cost=12.50b  <|upper|>           # Unseen ALL-CAPS routed via morphism to lowercase root!
  [  6] id=9364   cost=20.29b  " architecture"
  [  7] id=283    cost=12.62b  " of"
  [  8] id=262    cost=12.71b  <|cap|>             # TitleCase & ALL-CAPS BOTH share exact stem id=12862!
  [  9] id=12862  cost=22.35b  " transformer"
  [ 10] id=274    cost=12.20b  " and"
  [ 11] id=263    cost=12.50b  <|upper|>
  [ 12] id=12862  cost=22.35b  " transformer"
  [ 13] id=4464   cost=20.14b  " models"
  [ 14] id=58     cost=10.25b  ":"
  [ 15] id=32     cost=7.43b   " "
  [ 16] id=49     cost=10.21b  "1"                 # 1234567 -> "1" | "234" | "567" (id=2620)
  [ 17] id=3062   cost=18.05b  "234"
  [ 18] id=2620   cost=18.05b  "567"
  ...
  [ 22] id=56     cost=11.00b  "8"                 # 89567 -> "8" | "9" | "567" (exact same id=2620!)
  [ 23] id=57     cost=11.11b  "9"
  [ 24] id=2620   cost=18.05b  "567"
  ...
  [ 28] id=49     cost=10.21b  "1"                 # 1324134 -> "1" | "324" | "134"
  [ 29] id=2460   cost=17.83b  "324"
  [ 30] id=4252   cost=18.01b  "134"
  ...
  [ 37] id=51     cost=10.69b  "3"                 # 3.1415926 -> "3" | "." | "141" | "592" | "6"
  [ 38] id=46     cost=8.93b   "."
  [ 39] id=4160   cost=17.77b  "141"
  [ 40] id=2702   cost=17.98b  "592"
  [ 41] id=54     cost=11.01b  "6"
```

---

## 7. Pre-Generated Vector Figures Available in Repository (`docs/figures/`)

The repository already includes 6 vector SVG charts generated directly from `benchmarks/results/publication_readings.json` (can be embedded in `README.md` via `![caption](docs/figures/<name>.svg)`):

1. `docs/figures/fig1_domain_compression.svg`: Grouped bar chart comparing `Byte-BPE`, `Regex-BPE (o200k)`, `Unigram-LM`, and `PRISM` at $V = 16,384$ across all 6 domains with `% vs o2k` gain badges (`+31.0%` Overall, `+46.1%` Prose, `+27.0%` Code, `+39.6%` Math/Hex, `+3.8%` Multilingual, `+23.5%` Case-OOD).
2. `docs/figures/fig2_vocab_scaling.svg`: Dual-panel vocabulary scaling curves ($V = 2\text{k}, 4\text{k}, 8\text{k}, 16\text{k}, 32\text{k}$) for Overall Held-Out and Python/C++ Source Code showing `Regex-BPE` plateauing while `PRISM` scales past `3.045` B/tok.
3. `docs/figures/fig3_ablation_study.svg`: Dual-panel stepwise ablation (`A0` $\to$ `A1` $\to$ `A2` $\to$ `A3`) across domain compression and `Stem Share %` / `Active Vocab %`.
4. `docs/figures/fig4_hardware_throughput.svg`: Dual-panel hardware throughput figure — Panel A: Ryzen 5 9600X `1T..12T` scaling (`39.6` $\to$ `217.7 MB/s`); Panel B: Log10 cross-backend comparison up to RTX 5070 Ti VRAM Lattice Encode (`1.30–1.47 GB/s`) and Parallel Decode (`38.3–41.2 GB/s`).
5. `docs/figures/fig5_structural_invariance.svg`: Grouped bar comparison of `Integer Place-Value Invariance (%)`, `Decimal Fraction Invariance (%)`, `Case-Variant Root Embedding Share (%)`, and `Held-Out Active Learned Vocab (%)`.
6. `docs/figures/fig6_gpu_payload_and_token_dist.svg`: Dual-panel figure — Panel A: RTX 5070 Ti VRAM vs. PCIe End-to-End saturation curve (`64 KB` to `32 MB`); Panel B: Held-out emitted token byte-length & morphism spectrum.

---

## 8. Verification & Build Reference

### Verification Suite (`tests/test_prism.py` — 8/8 Passing in `0.315s`)
1. `test_01_basic_roundtrip_all_domains`: Lossless roundtrip and $K \le N$ across empty, single-char, prose, code, hex, math, and ZWJ emoji.
2. `test_02_case_morphism_stem_sharing`: Verifies `" photosynthesis"` (1 token `stem_id`), `" Photosynthesis"` (`[TOK_CAP, stem_id]`), and `" PHOTOSYNTHESIS"` (`[TOK_UPPER, stem_id]`).
3. `test_03_decimal_anchored_radix_and_hex_alignment`: Verifies `1234567` $\to$ `["1","234","567"]`, `89567` $\to$ `["89","567"]`, `3.1415926` $\to$ `["3",".","141","592","6"]`, `0x1a2b3c4d` $\le 2$-char byte alignment, and `uint32_t` identifier preservation.
4. `test_04_arbitrary_binary_and_malformed_utf8_fuzz`: All 256 raw bytes `0x00..0xFF` + 300 randomized binary, adversarial case (`McDonald`, `HTTPServer`), and malformed UTF-8 (`\xc0\xaf\xed\xa0\x80`) fuzz rounds with 1T vs 8T bit-parity.
5. `test_05_random_token_id_stream_totality`: 100 random ID streams with consecutive/EOF morphisms verifying total deterministic CPU == GPU decoding.
6. `test_06_streaming_decoder_utf8_and_morphisms`: Token-by-token `StreamDecoder` across split raw UTF-8 bytes verifying zero spurious `U+FFFD` emissions.
7. `test_07_save_load_and_batch_encode`: Multi-threaded `encode_batch` and `.prsm` binary model save/load parity.
8. `test_08_gpu_blackwell_bit_exact_parity`: Multi-megabyte mixed binary + multilingual + code + case-variant payload verifying **100% bit-identical token IDs** between 12-thread CPU and RTX 5070 Ti CUDA GPU.

### Build, CLI & Python Quick Reference
```bash
# Compile C++23 + CUDA shared library (lib/libprism.so), CLI (bin/prism), and evaluator (bin/sota_eval)
make -j12

# Run test suite & benchmarks
make test
make bench

# CLI usage
./bin/prism train   <corpus.txt> <out.prsm> 32768
./bin/prism inspect models/prism_16k.prsm "Your text or @file.txt"
./bin/prism bench   models/prism_16k.prsm <corpus.txt>
```

```python
from prism import PrismTokenizer

# Train or load
tok = PrismTokenizer.load("models/prism_16k.prsm")

# CPU or CUDA Blackwell GPU (100% bit-identical)
ids_cpu = tok.encode("Hello PHOTOSYNTHESIS 1234567 + 3.1415926", device="cpu", num_threads=12)
ids_gpu = tok.encode("Hello PHOTOSYNTHESIS 1234567 + 3.1415926", device="gpu")
assert ids_cpu == ids_gpu

# Zero-boxing contiguous uint32 array('I') fast path
arr = tok.encode_array(b"High-throughput binary/text stream", device="gpu")
raw_back = tok.decode_bytes(arr, device="gpu")

# Token-by-token LLM streaming generation decoder
stream = tok.stream_decoder()
text_out = "".join(stream.push(tid) for tid in ids_gpu) + stream.flush()
```
