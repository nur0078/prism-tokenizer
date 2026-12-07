#include "prism_gpu.hpp"
#include "chunker.hpp"
#include "numeric.hpp"
#include "trie.hpp"

#include <cuda_runtime.h>
#include <cub/cub.cuh>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace prism {

namespace {

#define PRISM_CUDA_CHECK(call)                                                      \
    do {                                                                            \
        cudaError_t err__ = (call);                                                 \
        if (err__ != cudaSuccess) {                                                 \
            throw std::runtime_error(std::string("CUDA error at ") + __FILE__ +     \
                                     ":" + std::to_string(__LINE__) + " -> " +      \
                                     cudaGetErrorString(err__));                    \
        }                                                                           \
    } while (0)

constexpr uint32_t GPU_INF_COST      = 0x3FFFFFFFu;
constexpr int      SUBWARP_SIZE      = 8;
constexpr int      SUBWARPS_PER_BLK  = 16; // 16 independent chunks per block!
constexpr int      THREADS_PER_BLK   = SUBWARP_SIZE * SUBWARPS_PER_BLK; // 128 threads
constexpr int      MAX_WAVE_EDGES    = 12;

struct DeviceTrieView {
    const uint16_t*                 cost_1;
    const uint32_t*                 jump_2;
    const FlatRadixTrie::Node*      nodes;
    const uint8_t*                  edge_bytes;
    const uint32_t*                 edge_targets;
    const FlatRadixTrie::TailEntry* tails;
    const uint8_t*                  tail_pool;
    uint32_t                        max_token_bytes;
    uint16_t                        cap_cost;
    uint16_t                        upper_cost;
    int                             enable_case_morphism;
    int                             enable_numeric_alignment;
};

template <bool LowerFold>
__device__ __forceinline__ uint8_t load_byte(const uint8_t* p, size_t idx) {
    uint8_t c = __ldg(&p[idx]);
    if constexpr (LowerFold) {
        c |= (static_cast<uint8_t>(c - 'A') < 26u) ? 0x20u : 0x00u;
    }
    return c;
}

template <bool LowerFold>
__device__ __forceinline__ bool dev_tail_equals(
    const uint8_t* a,
    const uint8_t* b,
    uint16_t len
) {
    for (uint16_t k = 0; k < len; ++k) {
        if (load_byte<LowerFold>(a, k) != __ldg(&b[k])) return false;
    }
    return true;
}

template <bool LowerFold, typename Callback>
__device__ __forceinline__ void dev_for_each_match_ge2(
    const DeviceTrieView& trie,
    const uint8_t* ptr,
    size_t avail,
    Callback&& cb
) {
    if (avail < 2) return;
    uint16_t b0 = load_byte<LowerFold>(ptr, 0);
    uint16_t b1 = load_byte<LowerFold>(ptr, 1);
    uint16_t key2 = (b0 << 8) | b1;
    uint32_t cur = __ldg(&trie.jump_2[key2]);
    if (cur == 0) return;

    size_t len = 2;
    while (true) {
        FlatRadixTrie::Node node = trie.nodes[cur];
        if (node.tok_id != FlatRadixTrie::INVALID_ID) {
            cb(len, node.tok_id, node.cost_q8);
        }
        uint16_t ci = node.child_info;
        if (ci == 0) return;
        if (ci == FlatRadixTrie::TAIL_FLAG) {
            FlatRadixTrie::TailEntry te = trie.tails[node.first_edge];
            if (len + te.tail_len <= avail &&
                dev_tail_equals<LowerFold>(ptr + len, trie.tail_pool + te.pool_off, te.tail_len)) {
                cb(len + te.tail_len, te.leaf_id, te.leaf_cost_q8);
            }
            return;
        }
        if (len >= avail) return;

        uint8_t target_ch = load_byte<LowerFold>(ptr, len);
        const uint8_t* eb = trie.edge_bytes + node.first_edge;
        uint32_t next_node = 0;

        if (ci <= 12) {
            for (uint16_t k = 0; k < ci; ++k) {
                if (__ldg(&eb[k]) == target_ch) {
                    next_node = __ldg(&trie.edge_targets[node.first_edge + k]);
                    break;
                }
            }
        } else {
            uint16_t lo = 0, hi = ci;
            while (lo < hi) {
                uint16_t mid = (lo + hi) >> 1;
                uint8_t mv = __ldg(&eb[mid]);
                if (mv < target_ch) {
                    lo = mid + 1;
                } else if (mv > target_ch) {
                    hi = mid;
                } else {
                    next_node = __ldg(&trie.edge_targets[node.first_edge + mid]);
                    break;
                }
            }
        }

        if (next_node == 0) return;
        cur = next_node;
        ++len;
    }
}

__device__ __forceinline__ uint64_t pack_edge(
    uint32_t match_len,
    uint32_t morph_code,
    uint32_t edge_cost,
    uint32_t tok_id
) {
    return (static_cast<uint64_t>(match_len & 0x3Fu)) |
           (static_cast<uint64_t>(morph_code & 0x3u) << 6) |
           (static_cast<uint64_t>(edge_cost & 0x3FFFFu) << 8) |
           (static_cast<uint64_t>(tok_id) << 26);
}

__device__ __forceinline__ uint32_t pack_back(
    uint32_t prev_pos,
    uint32_t morph_code,
    uint32_t tok_id
) {
    return (prev_pos & 0x7FFu) | ((morph_code & 0x3u) << 11) | (tok_id << 13);
}

// Ultra-compact 2.5 KB Shared-Memory state per Sub-Warp -> 16 concurrent chunks per Block!
struct SubWarpScratch {
    uint32_t dp_ring[64];
    uint64_t edges[SUBWARP_SIZE][MAX_WAVE_EDGES];
    uint8_t  max_span[CHUNK_BUF_CAP + 4];
    uint8_t  edge_cnt[SUBWARP_SIZE];
    uint8_t  overflow[SUBWARP_SIZE];
    uint32_t emitted_count;
};

__global__ void __launch_bounds__(THREADS_PER_BLK, 2)
prism_viterbi_subwarp_kernel(
    DeviceTrieView trie,
    const uint8_t* __restrict__ d_data,
    const size_t*  __restrict__ d_chunk_offsets,
    size_t num_chunks,
    uint32_t* __restrict__ d_back_workspace,
    uint32_t* __restrict__ d_staging_ids,
    size_t*   __restrict__ d_chunk_tok_counts
) {
    __shared__ SubWarpScratch smem[SUBWARPS_PER_BLK];

    const int sub_in_blk      = threadIdx.x >> 3; // 0..15
    const int sub_lane        = threadIdx.x & 7;  // 0..7
    const unsigned sub_mask   = 0xFFu << (threadIdx.x & 24);
    const size_t chunk_id     = static_cast<size_t>(blockIdx.x) * SUBWARPS_PER_BLK + sub_in_blk;
    if (chunk_id >= num_chunks) return;

    SubWarpScratch& ws = smem[sub_in_blk];

    const size_t c_start = d_chunk_offsets[chunk_id];
    const size_t c_end   = d_chunk_offsets[chunk_id + 1];
    const size_t len     = c_end - c_start;

    if (len == 0) {
        if (sub_lane == 0) d_chunk_tok_counts[chunk_id] = 0;
        return;
    }

    const uint8_t* g_ptr = d_data + c_start;
    uint32_t* g_back     = d_back_workspace + c_start; // Disjoint len uint32_t entries (4*len >= len+1 bytes)

    // 1. Initialize 64-entry circular DP ring & numeric radix alignment fences
    for (int r = sub_lane; r < 64; r += SUBWARP_SIZE) {
        ws.dp_ring[r] = (r == 0) ? 0u : GPU_INF_COST;
    }

    if (trie.enable_numeric_alignment) {
        if (sub_lane == 0) {
            compute_numeric_max_span(g_ptr, len, reinterpret_cast<uint8_t*>(g_back), ws.max_span);
        }
    } else {
        for (size_t idx = sub_lane; idx < len; idx += SUBWARP_SIZE) {
            ws.max_span[idx] = 255u;
        }
    }
    __syncwarp(sub_mask);

    // 2. 8-lane sub-warp parallel Trie + Morphism edge discovery & circular ring Viterbi DP
    for (size_t base = 0; base < len; base += SUBWARP_SIZE) {
        const size_t pos = base + sub_lane;
        uint8_t cnt = 0;
        uint8_t ovf = 0;

        if (pos < len) {
            uint8_t b0 = __ldg(&g_ptr[pos]);
            ws.edges[sub_lane][cnt++] = pack_edge(1u, 0u, __ldg(&trie.cost_1[b0]), static_cast<uint32_t>(b0));

            size_t avail = len - pos;
            if (avail > trie.max_token_bytes) avail = trie.max_token_bytes;
            if (avail > ws.max_span[pos]) avail = ws.max_span[pos];

            if (avail >= 2) {
                dev_for_each_match_ge2<false>(trie, g_ptr + pos, avail,
                    [&](size_t m, uint32_t tok_id, uint16_t tok_cost) {
                        if (cnt < MAX_WAVE_EDGES) {
                            ws.edges[sub_lane][cnt++] = pack_edge(
                                static_cast<uint32_t>(m), 0u, tok_cost, tok_id);
                        } else {
                            ovf = 1;
                        }
                    }
                );

                if (trie.enable_case_morphism && !ovf) {
                    size_t u1 = avail;
                    for (size_t k = 0; k < avail; ++k) {
                        uint8_t c = __ldg(&g_ptr[pos + k]);
                        if (is_ascii_alpha(c)) {
                            if (is_ascii_upper(c)) u1 = k;
                            break;
                        }
                    }

                    if (u1 < avail) {
                        size_t u2 = avail;
                        size_t l1 = avail;
                        for (size_t k = u1 + 1; k < avail; ++k) {
                            uint8_t c = __ldg(&g_ptr[pos + k]);
                            if (u2 == avail && is_ascii_upper(c)) u2 = k;
                            if (l1 == avail && is_ascii_lower(c)) l1 = k;
                            if (u2 < avail && l1 < avail) break;
                        }
                        size_t morph_avail = (u2 > l1) ? u2 : l1;
                        if (morph_avail >= 3) {
                            dev_for_each_match_ge2<true>(trie, g_ptr + pos, morph_avail,
                                [&](size_t m, uint32_t tok_id, uint16_t tok_cost) {
                                    if (m < 3) return;
                                    if (m > u1 && m <= u2) {
                                        if (cnt < MAX_WAVE_EDGES) {
                                            ws.edges[sub_lane][cnt++] = pack_edge(
                                                static_cast<uint32_t>(m), 1u,
                                                static_cast<uint32_t>(trie.cap_cost) + tok_cost,
                                                tok_id);
                                        } else {
                                            ovf = 1;
                                        }
                                    } else if (m > u2 && m <= l1) {
                                        if (cnt < MAX_WAVE_EDGES) {
                                            ws.edges[sub_lane][cnt++] = pack_edge(
                                                static_cast<uint32_t>(m), 2u,
                                                static_cast<uint32_t>(trie.upper_cost) + tok_cost,
                                                tok_id);
                                        } else {
                                            ovf = 1;
                                        }
                                    }
                                }
                            );
                        }
                    }
                }
            }
        }

        ws.edge_cnt[sub_lane] = cnt;
        ws.overflow[sub_lane] = ovf;
        __syncwarp(sub_mask);

        if (sub_lane == 0) {
            size_t wave_end = (base + SUBWARP_SIZE < len) ? SUBWARP_SIZE : (len - base);
            for (size_t l = 0; l < wave_end; ++l) {
                size_t i = base + l;
                uint32_t base_cost = ws.dp_ring[i & 63u];
                ws.dp_ring[i & 63u] = GPU_INF_COST; // Reset ring slot immediately for i + 64
                if (base_cost >= GPU_INF_COST) continue;

                if (!ws.overflow[l]) {
                    uint8_t ec = ws.edge_cnt[l];
                    for (uint8_t e = 0; e < ec; ++e) {
                        uint64_t pk         = ws.edges[l][e];
                        uint32_t m          = static_cast<uint32_t>(pk & 0x3Fu);
                        uint32_t morph_code = static_cast<uint32_t>((pk >> 6) & 0x3u);
                        uint32_t ecost      = static_cast<uint32_t>((pk >> 8) & 0x3FFFFu);
                        uint32_t tok_id     = static_cast<uint32_t>(pk >> 26);

                        uint32_t cand = base_cost + ecost;
                        size_t nxt    = i + m;
                        uint32_t slot = static_cast<uint32_t>(nxt & 63u);
                        if (cand < ws.dp_ring[slot]) {
                            ws.dp_ring[slot] = cand;
                            g_back[nxt - 1]  = pack_back(static_cast<uint32_t>(i), morph_code, tok_id);
                        }
                    }
                } else {
                    uint8_t b0 = __ldg(&g_ptr[i]);
                    uint32_t c1 = base_cost + __ldg(&trie.cost_1[b0]);
                    uint32_t s1 = static_cast<uint32_t>((i + 1) & 63u);
                    if (c1 < ws.dp_ring[s1]) {
                        ws.dp_ring[s1] = c1;
                        g_back[i]      = pack_back(static_cast<uint32_t>(i), 0u, static_cast<uint32_t>(b0));
                    }
                    size_t avail = len - i;
                    if (avail > trie.max_token_bytes) avail = trie.max_token_bytes;
                    if (avail > ws.max_span[i]) avail = ws.max_span[i];
                    dev_for_each_match_ge2<false>(trie, g_ptr + i, avail,
                        [&](size_t m, uint32_t tok_id, uint16_t tok_cost) {
                            uint32_t cand = base_cost + tok_cost;
                            uint32_t sl   = static_cast<uint32_t>((i + m) & 63u);
                            if (cand < ws.dp_ring[sl]) {
                                ws.dp_ring[sl]    = cand;
                                g_back[i + m - 1] = pack_back(static_cast<uint32_t>(i), 0u, tok_id);
                            }
                        }
                    );
                    if (trie.enable_case_morphism) {
                        size_t u1 = avail;
                        for (size_t k = 0; k < avail; ++k) {
                            uint8_t c = __ldg(&g_ptr[i + k]);
                            if (is_ascii_alpha(c)) {
                                if (is_ascii_upper(c)) u1 = k;
                                break;
                            }
                        }
                        if (u1 < avail) {
                            size_t u2 = avail, l1 = avail;
                            for (size_t k = u1 + 1; k < avail; ++k) {
                                uint8_t c = __ldg(&g_ptr[i + k]);
                                if (u2 == avail && is_ascii_upper(c)) u2 = k;
                                if (l1 == avail && is_ascii_lower(c)) l1 = k;
                                if (u2 < avail && l1 < avail) break;
                            }
                            size_t morph_avail = (u2 > l1) ? u2 : l1;
                            if (morph_avail >= 3) {
                                dev_for_each_match_ge2<true>(trie, g_ptr + i, morph_avail,
                                    [&](size_t m, uint32_t tok_id, uint16_t tok_cost) {
                                        if (m < 3) return;
                                        uint32_t sl = static_cast<uint32_t>((i + m) & 63u);
                                        if (m > u1 && m <= u2) {
                                            uint32_t cand = base_cost + trie.cap_cost + tok_cost;
                                            if (cand < ws.dp_ring[sl]) {
                                                ws.dp_ring[sl]    = cand;
                                                g_back[i + m - 1] = pack_back(static_cast<uint32_t>(i), 1u, tok_id);
                                            }
                                        } else if (m > u2 && m <= l1) {
                                            uint32_t cand = base_cost + trie.upper_cost + tok_cost;
                                            if (cand < ws.dp_ring[sl]) {
                                                ws.dp_ring[sl]    = cand;
                                                g_back[i + m - 1] = pack_back(static_cast<uint32_t>(i), 2u, tok_id);
                                            }
                                        }
                                    }
                                );
                            }
                        }
                    }
                }
            }
        }
        __syncwarp(sub_mask);
    }

    // 3. Backtrack into g_out and reverse in-place across all 8 sub-lanes
    uint32_t* g_out = d_staging_ids + c_start;
    if (sub_lane == 0) {
        uint32_t count = 0;
        uint32_t cur = static_cast<uint32_t>(len);
        while (cur > 0) {
            uint32_t bk         = g_back[cur - 1];
            uint32_t prev_pos   = bk & 0x7FFu;
            uint32_t morph_code = (bk >> 11) & 0x3u;
            uint32_t tok_id     = bk >> 13;

            g_out[count++] = tok_id;
            if (morph_code == 1u) {
                g_out[count++] = PRISM_TOK_CAP;
            } else if (morph_code == 2u) {
                g_out[count++] = PRISM_TOK_UPPER;
            }
            cur = prev_pos;
        }
        ws.emitted_count = count;
        d_chunk_tok_counts[chunk_id] = count;
    }
    __syncwarp(sub_mask);

    uint32_t total_emitted = ws.emitted_count;
    uint32_t half = total_emitted >> 1;
    for (uint32_t k = sub_lane; k < half; k += SUBWARP_SIZE) {
        uint32_t a = g_out[k];
        uint32_t b = g_out[total_emitted - 1 - k];
        g_out[k] = b;
        g_out[total_emitted - 1 - k] = a;
    }
}

__global__ void prism_compact_chunks_kernel(
    const uint32_t* __restrict__ d_staging_ids,
    const size_t*   __restrict__ d_byte_offsets,
    const size_t*   __restrict__ d_tok_offsets,
    const size_t*   __restrict__ d_chunk_counts,
    size_t num_chunks,
    uint32_t* __restrict__ d_out_ids
) {
    const size_t warp_global = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane           = threadIdx.x & 31;
    if (warp_global >= num_chunks) return;

    const size_t count   = d_chunk_counts[warp_global];
    const uint32_t* src  = d_staging_ids + d_byte_offsets[warp_global];
    uint32_t* dst        = d_out_ids + d_tok_offsets[warp_global];

    for (size_t k = lane; k < count; k += 32) {
        dst[k] = src[k];
    }
}

__global__ void prism_decode_lengths_kernel(
    const uint32_t* __restrict__ d_ids,
    size_t num_ids,
    const uint32_t* __restrict__ d_vocab_offsets,
    uint32_t vocab_size,
    size_t* __restrict__ d_byte_lens
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < num_ids) {
        uint32_t id = d_ids[idx];
        size_t blen = 0;
        if (id < 256u) {
            blen = 1;
        } else if (id < vocab_size) {
            blen = __ldg(&d_vocab_offsets[id + 1]) - __ldg(&d_vocab_offsets[id]);
        }
        d_byte_lens[idx] = blen;
    } else if (idx == num_ids) {
        d_byte_lens[num_ids] = 0;
    }
}

__global__ void prism_decode_scatter_kernel(
    const uint32_t* __restrict__ d_ids,
    size_t num_ids,
    const uint32_t* __restrict__ d_vocab_offsets,
    const uint8_t*  __restrict__ d_vocab_pool,
    uint32_t vocab_size,
    const size_t*   __restrict__ d_out_offsets,
    uint8_t*        __restrict__ d_out_bytes
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= num_ids) return;

    uint32_t id = d_ids[idx];
    if (id >= vocab_size) return;

    uint32_t prev_id = (idx > 0) ? d_ids[idx - 1] : 0u;
    size_t dst_off   = d_out_offsets[idx];

    if (id < 256u) {
        uint8_t b = static_cast<uint8_t>(id);
        if ((prev_id == PRISM_TOK_CAP || prev_id == PRISM_TOK_UPPER) && is_ascii_lower(b)) {
            b &= ~0x20u;
        }
        d_out_bytes[dst_off] = b;
        return;
    }

    uint32_t p_start = __ldg(&d_vocab_offsets[id]);
    uint32_t p_end   = __ldg(&d_vocab_offsets[id + 1]);
    uint32_t blen    = p_end - p_start;
    if (blen == 0) return;

    const uint8_t* src = d_vocab_pool + p_start;
    uint8_t* dst       = d_out_bytes + dst_off;

    if (prev_id == PRISM_TOK_CAP) {
        bool capped = false;
        for (uint32_t k = 0; k < blen; ++k) {
            uint8_t c = __ldg(&src[k]);
            if (!capped && is_ascii_alpha(c)) {
                if (is_ascii_lower(c)) c &= ~0x20u;
                capped = true;
            }
            dst[k] = c;
        }
    } else if (prev_id == PRISM_TOK_UPPER) {
        for (uint32_t k = 0; k < blen; ++k) {
            uint8_t c = __ldg(&src[k]);
            if (is_ascii_lower(c)) c &= ~0x20u;
            dst[k] = c;
        }
    } else {
        for (uint32_t k = 0; k < blen; ++k) {
            dst[k] = __ldg(&src[k]);
        }
    }
}

} // namespace

GpuDeviceInfo query_gpu_device() {
    GpuDeviceInfo info;
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        return info;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        return info;
    }
    info.available        = true;
    info.name             = prop.name;
    info.major            = prop.major;
    info.minor            = prop.minor;
    info.sm_count         = prop.multiProcessorCount;
    info.global_mem_bytes = prop.totalGlobalMem;
    return info;
}

struct GpuContext::Impl {
    uint32_t vocab_size = 0;
    DeviceTrieView trie_view{};

    uint16_t*                 d_cost_1        = nullptr;
    uint32_t*                 d_jump_2        = nullptr;
    FlatRadixTrie::Node*      d_nodes         = nullptr;
    uint8_t*                  d_edge_bytes    = nullptr;
    uint32_t*                 d_edge_targets  = nullptr;
    FlatRadixTrie::TailEntry* d_tails         = nullptr;
    uint8_t*                  d_tail_pool     = nullptr;
    uint32_t*                 d_vocab_offsets = nullptr;
    uint8_t*                  d_vocab_pool    = nullptr;

    uint8_t*  d_text_buf       = nullptr;
    size_t    cap_text         = 0;

    uint32_t* d_back_workspace = nullptr;
    uint32_t* d_staging_ids    = nullptr;
    uint32_t* d_out_ids        = nullptr;
    size_t    cap_ids          = 0;

    size_t*   d_chunk_offsets  = nullptr;
    size_t*   d_chunk_counts   = nullptr;
    size_t*   d_tok_offsets    = nullptr;
    size_t    cap_chunks       = 0;

    void*     d_cub_temp       = nullptr;
    size_t    cap_cub_temp     = 0;

    cudaEvent_t ev_start       = nullptr;
    cudaEvent_t ev_stop        = nullptr;

    ~Impl() {
        if (ev_start) cudaEventDestroy(ev_start);
        if (ev_stop)  cudaEventDestroy(ev_stop);
        cudaFree(d_cost_1);
        cudaFree(d_jump_2);
        cudaFree(d_nodes);
        cudaFree(d_edge_bytes);
        cudaFree(d_edge_targets);
        cudaFree(d_tails);
        cudaFree(d_tail_pool);
        cudaFree(d_vocab_offsets);
        cudaFree(d_vocab_pool);
        cudaFree(d_text_buf);
        cudaFree(d_back_workspace);
        cudaFree(d_staging_ids);
        cudaFree(d_out_ids);
        cudaFree(d_chunk_offsets);
        cudaFree(d_chunk_counts);
        cudaFree(d_tok_offsets);
        cudaFree(d_cub_temp);
    }

    template <typename T>
    static T* upload_vec(const T* ptr, size_t count) {
        size_t bytes = std::max<size_t>(1, count) * sizeof(T);
        T* d_ptr = nullptr;
        PRISM_CUDA_CHECK(cudaMalloc(&d_ptr, bytes));
        if (count > 0) {
            PRISM_CUDA_CHECK(cudaMemcpy(d_ptr, ptr, count * sizeof(T), cudaMemcpyHostToDevice));
        }
        return d_ptr;
    }

    void ensure_text_cap(size_t n) {
        if (n > cap_text) {
            cudaFree(d_text_buf);
            cap_text = std::max<size_t>(n + (n >> 2), 1 << 20);
            PRISM_CUDA_CHECK(cudaMalloc(&d_text_buf, cap_text));
        }
    }

    void ensure_ids_cap(size_t n) {
        if (n > cap_ids) {
            cudaFree(d_back_workspace);
            cudaFree(d_staging_ids);
            cudaFree(d_out_ids);
            cap_ids = std::max<size_t>(n + (n >> 2), 1 << 20);
            PRISM_CUDA_CHECK(cudaMalloc(&d_back_workspace, (cap_ids + 16) * sizeof(uint32_t)));
            PRISM_CUDA_CHECK(cudaMalloc(&d_staging_ids, cap_ids * sizeof(uint32_t)));
            PRISM_CUDA_CHECK(cudaMalloc(&d_out_ids, cap_ids * sizeof(uint32_t)));
        }
    }

    void ensure_chunks_cap(size_t n) {
        if (n > cap_chunks) {
            cudaFree(d_chunk_offsets);
            cudaFree(d_chunk_counts);
            cudaFree(d_tok_offsets);
            cap_chunks = std::max<size_t>(n + (n >> 2), 4096);
            PRISM_CUDA_CHECK(cudaMalloc(&d_chunk_offsets, cap_chunks * sizeof(size_t)));
            PRISM_CUDA_CHECK(cudaMalloc(&d_chunk_counts, cap_chunks * sizeof(size_t)));
            PRISM_CUDA_CHECK(cudaMalloc(&d_tok_offsets, cap_chunks * sizeof(size_t)));
        }
    }

    void ensure_cub_cap(size_t bytes) {
        if (bytes > cap_cub_temp) {
            cudaFree(d_cub_temp);
            cap_cub_temp = std::max<size_t>(bytes * 2, 65536);
            PRISM_CUDA_CHECK(cudaMalloc(&d_cub_temp, cap_cub_temp));
        }
    }
};

GpuContext::GpuContext(const Tokenizer& tok) : impl_(std::make_unique<Impl>()) {
    if (tok.vocab_size() >= (1u << 19)) {
        throw std::runtime_error("GPU packed backpointer supports vocab_size < 524,288");
    }
    if (tok.max_token_bytes() >= 62) {
        throw std::runtime_error("GPU 64-entry circular DP ring requires max_token_bytes < 62");
    }
    impl_->vocab_size = tok.vocab_size();
    const FlatRadixTrie& tr = tok.trie();

    impl_->d_cost_1       = Impl::upload_vec(tr.cost_1.data(), tr.cost_1.size());
    impl_->d_jump_2       = Impl::upload_vec(tr.jump_2.data(), tr.jump_2.size());
    impl_->d_nodes        = Impl::upload_vec(tr.nodes_.data(), tr.nodes_.size());
    impl_->d_edge_bytes   = Impl::upload_vec(tr.edge_bytes_.data(), tr.edge_bytes_.size());
    impl_->d_edge_targets = Impl::upload_vec(tr.edge_targets_.data(), tr.edge_targets_.size());
    impl_->d_tails        = Impl::upload_vec(tr.tails_.data(), tr.tails_.size());
    impl_->d_tail_pool    = Impl::upload_vec(tr.tail_pool_.data(), tr.tail_pool_.size());

    std::vector<uint32_t> h_offsets(impl_->vocab_size + 1, 0);
    std::vector<uint8_t>  h_pool;
    h_pool.reserve(impl_->vocab_size * 6);
    for (uint32_t id = 0; id < impl_->vocab_size; ++id) {
        h_offsets[id] = static_cast<uint32_t>(h_pool.size());
        const auto& s = tok.token(id).bytes;
        h_pool.insert(
            h_pool.end(),
            reinterpret_cast<const uint8_t*>(s.data()),
            reinterpret_cast<const uint8_t*>(s.data() + s.size())
        );
    }
    h_offsets[impl_->vocab_size] = static_cast<uint32_t>(h_pool.size());

    impl_->d_vocab_offsets = Impl::upload_vec(h_offsets.data(), h_offsets.size());
    impl_->d_vocab_pool    = Impl::upload_vec(h_pool.data(), h_pool.size());

    impl_->trie_view.cost_1                   = impl_->d_cost_1;
    impl_->trie_view.jump_2                   = impl_->d_jump_2;
    impl_->trie_view.nodes                    = impl_->d_nodes;
    impl_->trie_view.edge_bytes               = impl_->d_edge_bytes;
    impl_->trie_view.edge_targets             = impl_->d_edge_targets;
    impl_->trie_view.tails                    = impl_->d_tails;
    impl_->trie_view.tail_pool                = impl_->d_tail_pool;
    impl_->trie_view.max_token_bytes          = tok.max_token_bytes();
    impl_->trie_view.cap_cost                 = (tok.vocab_size() > PRISM_TOK_CAP) ? tok.token(PRISM_TOK_CAP).cost_q8 : 4000;
    impl_->trie_view.upper_cost               = (tok.vocab_size() > PRISM_TOK_UPPER) ? tok.token(PRISM_TOK_UPPER).cost_q8 : 4500;
    impl_->trie_view.enable_case_morphism     = tok.case_morphism_enabled() ? 1 : 0;
    impl_->trie_view.enable_numeric_alignment = tok.numeric_alignment_enabled() ? 1 : 0;

    PRISM_CUDA_CHECK(cudaEventCreate(&impl_->ev_start));
    PRISM_CUDA_CHECK(cudaEventCreate(&impl_->ev_stop));
}

GpuContext::~GpuContext() = default;

uint8_t* GpuContext::ensure_device_text_buf(size_t bytes) {
    impl_->ensure_text_cap(bytes);
    return impl_->d_text_buf;
}

uint32_t* GpuContext::ensure_device_ids_buf(size_t num_ids) {
    impl_->ensure_ids_cap(num_ids);
    return impl_->d_out_ids;
}

size_t* GpuContext::ensure_device_offsets_buf(size_t count) {
    impl_->ensure_chunks_cap(count);
    return impl_->d_chunk_offsets;
}

size_t GpuContext::encode_device(
    const uint8_t* d_data,
    size_t len,
    const size_t* h_or_d_offsets,
    size_t num_chunks,
    bool offsets_on_device,
    uint32_t* d_out_ids,
    double* out_kernel_ms
) {
    if (len == 0 || num_chunks == 0) {
        if (out_kernel_ms) *out_kernel_ms = 0.0;
        return 0;
    }

    impl_->ensure_ids_cap(len);
    impl_->ensure_chunks_cap(num_chunks + 2);

    const size_t* d_offs = h_or_d_offsets;
    if (!offsets_on_device) {
        PRISM_CUDA_CHECK(cudaMemcpy(
            impl_->d_chunk_offsets,
            h_or_d_offsets,
            (num_chunks + 1) * sizeof(size_t),
            cudaMemcpyHostToDevice
        ));
        d_offs = impl_->d_chunk_offsets;
    }

    PRISM_CUDA_CHECK(cudaMemsetAsync(impl_->d_chunk_counts + num_chunks, 0, sizeof(size_t)));

    size_t cub_bytes = 0;
    PRISM_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
        nullptr, cub_bytes,
        impl_->d_chunk_counts, impl_->d_tok_offsets,
        num_chunks + 1
    ));
    impl_->ensure_cub_cap(cub_bytes);

    if (out_kernel_ms) {
        PRISM_CUDA_CHECK(cudaEventRecord(impl_->ev_start));
    }

    uint32_t grid_viterbi = static_cast<uint32_t>((num_chunks + SUBWARPS_PER_BLK - 1) / SUBWARPS_PER_BLK);
    prism_viterbi_subwarp_kernel<<<grid_viterbi, THREADS_PER_BLK>>>(
        impl_->trie_view,
        d_data,
        d_offs,
        num_chunks,
        impl_->d_back_workspace,
        impl_->d_staging_ids,
        impl_->d_chunk_counts
    );

    PRISM_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
        impl_->d_cub_temp, cub_bytes,
        impl_->d_chunk_counts, impl_->d_tok_offsets,
        num_chunks + 1
    ));

    uint32_t warps_per_compact_blk = 8;
    uint32_t grid_compact = static_cast<uint32_t>((num_chunks + warps_per_compact_blk - 1) / warps_per_compact_blk);
    prism_compact_chunks_kernel<<<grid_compact, warps_per_compact_blk * 32>>>(
        impl_->d_staging_ids,
        d_offs,
        impl_->d_tok_offsets,
        impl_->d_chunk_counts,
        num_chunks,
        d_out_ids
    );

    if (out_kernel_ms) {
        PRISM_CUDA_CHECK(cudaEventRecord(impl_->ev_stop));
        PRISM_CUDA_CHECK(cudaEventSynchronize(impl_->ev_stop));
        float ms = 0.0f;
        PRISM_CUDA_CHECK(cudaEventElapsedTime(&ms, impl_->ev_start, impl_->ev_stop));
        *out_kernel_ms = static_cast<double>(ms);
    }

    size_t total_tokens = 0;
    PRISM_CUDA_CHECK(cudaMemcpy(
        &total_tokens,
        impl_->d_tok_offsets + num_chunks,
        sizeof(size_t),
        cudaMemcpyDeviceToHost
    ));
    return total_tokens;
}

size_t GpuContext::encode_host(
    const uint8_t* data,
    size_t len,
    uint32_t* out_ids,
    size_t out_cap,
    double* out_kernel_ms
) {
    if (len == 0) {
        if (out_kernel_ms) *out_kernel_ms = 0.0;
        return 0;
    }

    std::vector<size_t> h_offsets;
    compute_canonical_chunks(data, len, h_offsets);
    size_t num_chunks = h_offsets.size() - 1;

    impl_->ensure_text_cap(len);
    impl_->ensure_ids_cap(len);
    PRISM_CUDA_CHECK(cudaMemcpy(impl_->d_text_buf, data, len, cudaMemcpyHostToDevice));

    size_t total_tokens = encode_device(
        impl_->d_text_buf,
        len,
        h_offsets.data(),
        num_chunks,
        false,
        impl_->d_out_ids,
        out_kernel_ms
    );

    if (out_ids != nullptr && out_cap >= total_tokens && total_tokens > 0) {
        PRISM_CUDA_CHECK(cudaMemcpy(
            out_ids,
            impl_->d_out_ids,
            total_tokens * sizeof(uint32_t),
            cudaMemcpyDeviceToHost
        ));
    }
    return total_tokens;
}

size_t GpuContext::decode_device(
    const uint32_t* d_ids,
    size_t num_ids,
    uint8_t* d_out_bytes,
    double* out_kernel_ms
) {
    if (num_ids == 0) {
        if (out_kernel_ms) *out_kernel_ms = 0.0;
        return 0;
    }

    impl_->ensure_chunks_cap(num_ids + 2);

    size_t cub_bytes = 0;
    PRISM_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
        nullptr, cub_bytes,
        impl_->d_chunk_counts, impl_->d_tok_offsets,
        num_ids + 1
    ));
    impl_->ensure_cub_cap(cub_bytes);

    if (out_kernel_ms) {
        PRISM_CUDA_CHECK(cudaEventRecord(impl_->ev_start));
    }

    uint32_t blk = 256;
    uint32_t grid = static_cast<uint32_t>((num_ids + 1 + blk - 1) / blk);
    prism_decode_lengths_kernel<<<grid, blk>>>(
        d_ids,
        num_ids,
        impl_->d_vocab_offsets,
        impl_->vocab_size,
        impl_->d_chunk_counts
    );

    PRISM_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
        impl_->d_cub_temp, cub_bytes,
        impl_->d_chunk_counts, impl_->d_tok_offsets,
        num_ids + 1
    ));

    uint32_t grid_scatter = static_cast<uint32_t>((num_ids + blk - 1) / blk);
    prism_decode_scatter_kernel<<<grid_scatter, blk>>>(
        d_ids,
        num_ids,
        impl_->d_vocab_offsets,
        impl_->d_vocab_pool,
        impl_->vocab_size,
        impl_->d_tok_offsets,
        d_out_bytes
    );

    if (out_kernel_ms) {
        PRISM_CUDA_CHECK(cudaEventRecord(impl_->ev_stop));
        PRISM_CUDA_CHECK(cudaEventSynchronize(impl_->ev_stop));
        float ms = 0.0f;
        PRISM_CUDA_CHECK(cudaEventElapsedTime(&ms, impl_->ev_start, impl_->ev_stop));
        *out_kernel_ms = static_cast<double>(ms);
    }

    size_t total_bytes = 0;
    PRISM_CUDA_CHECK(cudaMemcpy(
        &total_bytes,
        impl_->d_tok_offsets + num_ids,
        sizeof(size_t),
        cudaMemcpyDeviceToHost
    ));
    return total_bytes;
}

size_t GpuContext::decode_host(
    const uint32_t* ids,
    size_t num_ids,
    uint8_t* out_bytes,
    size_t out_cap,
    double* out_kernel_ms
) {
    if (num_ids == 0) {
        if (out_kernel_ms) *out_kernel_ms = 0.0;
        return 0;
    }

    impl_->ensure_ids_cap(num_ids);
    size_t max_bytes = num_ids * std::max<size_t>(1, impl_->trie_view.max_token_bytes);
    impl_->ensure_text_cap(max_bytes);

    PRISM_CUDA_CHECK(cudaMemcpy(
        impl_->d_staging_ids,
        ids,
        num_ids * sizeof(uint32_t),
        cudaMemcpyHostToDevice
    ));

    size_t total_bytes = decode_device(
        impl_->d_staging_ids,
        num_ids,
        impl_->d_text_buf,
        out_kernel_ms
    );

    if (out_bytes != nullptr && out_cap >= total_bytes && total_bytes > 0) {
        PRISM_CUDA_CHECK(cudaMemcpy(
            out_bytes,
            impl_->d_text_buf,
            total_bytes,
            cudaMemcpyDeviceToHost
        ));
    }
    return total_bytes;
}

} // namespace prism
