#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace prism {

static constexpr size_t CHUNK_TARGET_BYTES = 1024;
static constexpr size_t CHUNK_HARD_MAX     = 1536;
static constexpr size_t CHUNK_BUF_CAP      = 1544; // Includes UTF-8 continuation guard

// Deterministically partition `data[0..len)` into chunks of size <= CHUNK_BUF_CAP - 1.
// Produces identical chunk offsets regardless of thread count or CPU/GPU backend,
// guaranteeing 100% bit-identical tokenization across 1-thread CPU, N-thread CPU, and CUDA GPU.
inline void compute_canonical_chunks(
    const uint8_t* data,
    size_t len,
    std::vector<size_t>& chunk_offsets
) {
    chunk_offsets.clear();
    chunk_offsets.reserve(len / CHUNK_TARGET_BYTES + 2);
    chunk_offsets.push_back(0);
    if (len == 0) return;

    size_t pos = 0;
    while (pos < len) {
        if (len - pos <= CHUNK_HARD_MAX) {
            pos = len;
            chunk_offsets.push_back(pos);
            break;
        }

        size_t search_start = pos + CHUNK_TARGET_BYTES;
        size_t search_end   = pos + CHUNK_HARD_MAX;
        size_t split = 0;

        // 1. Prefer splitting immediately before '\n' (after non-'\r', non-'\n')
        for (size_t p = search_start; p < search_end; ++p) {
            if (data[p] == '\n' && data[p - 1] != '\r' && data[p - 1] != '\n') {
                split = p;
                break;
            }
        }

        // 2. Fallback: split immediately before ASCII space ' ' (after non-space)
        if (split == 0) {
            for (size_t p = search_start; p < search_end; ++p) {
                if (data[p] == ' ' && data[p - 1] != ' ') {
                    split = p;
                    break;
                }
            }
        }

        // 3. Fallback: split at CHUNK_TARGET_BYTES, advancing past UTF-8 continuation bytes (10xxxxxx)
        if (split == 0) {
            split = search_start;
            size_t guard = 0;
            while (split < len && guard < 3 && (data[split] & 0xC0u) == 0x80u) {
                ++split;
                ++guard;
            }
        }

        pos = split;
        chunk_offsets.push_back(pos);
    }
}

} // namespace prism
