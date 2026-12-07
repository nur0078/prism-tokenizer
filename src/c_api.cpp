#include "prism_c.h"
#include "prism.hpp"
#include "prism_gpu.hpp"
#include "chunker.hpp"
#include "numeric.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

struct PrismTokenizer {
    prism::Tokenizer inner;
};

struct PrismGpuContext {
    prism::GpuContext inner;
    explicit PrismGpuContext(const prism::Tokenizer& t) : inner(t) {}
};

struct PrismStreamDecoder {
    const prism::Tokenizer* tok = nullptr;
    uint32_t pending_morph = 0; // 0, PRISM_TOK_CAP, or PRISM_TOK_UPPER
    std::vector<uint8_t> utf8_buf;
};

namespace {

// Return length of longest prefix of `buf` that ends on a complete UTF-8 codepoint boundary
// (holding back at most 3 trailing bytes if they form a valid incomplete multi-byte UTF-8 prefix).
size_t complete_utf8_prefix_len(const uint8_t* buf, size_t n) noexcept {
    if (n == 0) return 0;
    // Inspect up to the last 3 bytes to see if there is an unfinished multi-byte lead byte
    size_t check_limit = std::min<size_t>(n, 3);
    for (size_t back = 1; back <= check_limit; ++back) {
        uint8_t b = buf[n - back];
        if ((b & 0x80u) == 0u) {
            // ASCII byte is complete; everything up to and including n - back is finalized
            return n;
        }
        if ((b & 0xC0u) == 0xC0u) {
            // Found a UTF-8 lead byte at n - back! Determine expected codepoint byte length:
            size_t expected = 1;
            if ((b & 0xE0u) == 0xC0u && b >= 0xC2u) expected = 2;
            else if ((b & 0xF0u) == 0xE0u) expected = 3;
            else if ((b & 0xF8u) == 0xF0u && b <= 0xF4u) expected = 4;
            else return n; // Invalid lead byte: emit immediately rather than stalling

            // Verify intermediate bytes after lead byte are valid continuation bytes 10xxxxxx
            for (size_t k = n - back + 1; k < n; ++k) {
                if ((buf[k] & 0xC0u) != 0x80u) return n;
            }

            if (back < expected) {
                // Incomplete multi-byte UTF-8 sequence at end of buffer: hold back `back` bytes!
                return n - back;
            }
            return n;
        }
        // Else (b & 0xC0) == 0x80: continuation byte, keep walking backward up to 3 bytes
    }
    return n;
}

} // namespace

extern "C" {

void prism_default_train_config(PrismTrainConfig* cfg) {
    if (!cfg) return;
    cfg->vocab_size               = 32768;
    cfg->min_pair_freq            = 2;
    cfg->em_iterations            = 5;
    cfg->pmi_threshold            = 4.5f;
    cfg->Candidate_oversample     = 1.65f;
    cfg->enable_case_morphism     = 1;
    cfg->enable_numeric_alignment = 1;
    cfg->enable_superwords        = 1;
    cfg->num_threads              = 0;
}

PrismTokenizer* prism_train_from_bytes(
    const uint8_t* data,
    size_t len,
    const PrismTrainConfig* cfg
) {
    try {
        PrismTrainConfig local_cfg;
        if (cfg) {
            local_cfg = *cfg;
        } else {
            prism_default_train_config(&local_cfg);
        }
        std::string_view sv(reinterpret_cast<const char*>(data ? data : reinterpret_cast<const uint8_t*>("")), len);
        auto* handle = new PrismTokenizer();
        handle->inner = prism::Tokenizer::train(sv, local_cfg);
        return handle;
    } catch (...) {
        return nullptr;
    }
}

PrismTokenizer* prism_train_from_file(
    const char* path,
    const PrismTrainConfig* cfg
) {
    if (!path) return nullptr;
    try {
        PrismTrainConfig local_cfg;
        if (cfg) {
            local_cfg = *cfg;
        } else {
            prism_default_train_config(&local_cfg);
        }
        auto* handle = new PrismTokenizer();
        handle->inner = prism::Tokenizer::train_from_file(std::string(path), local_cfg);
        return handle;
    } catch (...) {
        return nullptr;
    }
}

PrismTokenizer* prism_load(const char* path) {
    if (!path) return nullptr;
    try {
        auto* handle = new PrismTokenizer();
        handle->inner = prism::Tokenizer::load(std::string(path));
        return handle;
    } catch (...) {
        return nullptr;
    }
}

int prism_save(const PrismTokenizer* tok, const char* path) {
    if (!tok || !path) return 0;
    try {
        return tok->inner.save(std::string(path)) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

void prism_free(PrismTokenizer* tok) {
    delete tok;
}

void prism_get_stats(const PrismTokenizer* tok, PrismStats* out_stats) {
    if (!tok || !out_stats) return;
    const auto& t = tok->inner;
    out_stats->vocab_size               = t.vocab_size();
    out_stats->max_token_bytes          = t.max_token_bytes();
    out_stats->enable_case_morphism     = t.case_morphism_enabled() ? 1 : 0;
    out_stats->enable_numeric_alignment = t.numeric_alignment_enabled() ? 1 : 0;
    uint32_t n_super = 0, n_num = 0;
    for (uint32_t id = 0; id < t.vocab_size(); ++id) {
        uint8_t fl = t.token(id).flags;
        if (fl & prism::FLAG_SUPERWORD) ++n_super;
        if (fl & prism::FLAG_NUMERIC)   ++n_num;
    }
    out_stats->num_superwords     = n_super;
    out_stats->num_numeric_tokens = n_num;
}

uint32_t prism_vocab_size(const PrismTokenizer* tok) {
    return tok ? tok->inner.vocab_size() : 0;
}

uint16_t prism_token_cost(const PrismTokenizer* tok, uint32_t id) {
    if (!tok || id >= tok->inner.vocab_size()) return 0;
    return tok->inner.token(id).cost_q8;
}

int prism_token_bytes(const PrismTokenizer* tok, uint32_t id, const uint8_t** out_ptr, uint32_t* out_len) {
    if (!tok || id >= tok->inner.vocab_size()) return 0;
    const auto& s = tok->inner.token(id).bytes;
    if (out_ptr) *out_ptr = reinterpret_cast<const uint8_t*>(s.data());
    if (out_len) *out_len = static_cast<uint32_t>(s.size());
    return 1;
}

int64_t prism_Piece_to_id(const PrismTokenizer* tok, const uint8_t* bytes, uint32_t len) {
    if (!tok || (!bytes && len > 0)) return -1;
    return tok->inner.piece_to_id(std::string_view(reinterpret_cast<const char*>(bytes), len));
}

size_t prism_encode(
    const PrismTokenizer* tok,
    const uint8_t* data,
    size_t len,
    uint32_t* out_ids,
    size_t out_cap,
    uint32_t num_threads
) {
    if (!tok || len == 0) return 0;
    return tok->inner.encode_into(data, len, out_ids, out_cap, num_threads);
}

size_t prism_encode_batch(
    const PrismTokenizer* tok,
    const uint8_t* const* texts,
    const size_t* lens,
    size_t num_texts,
    uint32_t* flat_ids_out,
    size_t flat_cap,
    size_t* offsets_out,
    uint32_t num_threads
) {
    if (!tok || num_texts == 0) {
        if (offsets_out) offsets_out[0] = 0;
        return 0;
    }
    if (num_threads == 0) {
        num_threads = std::max(1u, std::thread::hardware_concurrency());
    }

    std::vector<std::vector<uint32_t>> encoded(num_texts);
    uint32_t actual_threads = std::min<uint32_t>(num_threads, static_cast<uint32_t>(num_texts));

    auto worker = [&](uint32_t tid) {
        size_t s = (num_texts * tid) / actual_threads;
        size_t e = (num_texts * (tid + 1)) / actual_threads;
        for (size_t i = s; i < e; ++i) {
            encoded[i].resize(lens[i]);
            size_t n = tok->inner.encode_into(texts[i], lens[i], encoded[i].data(), lens[i], 1);
            encoded[i].resize(n);
        }
    };

    if (actual_threads <= 1) {
        worker(0);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(actual_threads - 1);
        for (uint32_t t = 1; t < actual_threads; ++t) pool.emplace_back(worker, t);
        worker(0);
        for (auto& th : pool) th.join();
    }

    size_t total = 0;
    for (size_t i = 0; i < num_texts; ++i) {
        if (offsets_out) offsets_out[i] = total;
        total += encoded[i].size();
    }
    if (offsets_out) offsets_out[num_texts] = total;

    if (flat_ids_out && flat_cap >= total) {
        size_t pos = 0;
        for (size_t i = 0; i < num_texts; ++i) {
            if (!encoded[i].empty()) {
                std::memcpy(flat_ids_out + pos, encoded[i].data(), encoded[i].size() * sizeof(uint32_t));
                pos += encoded[i].size();
            }
        }
    }
    return total;
}

size_t prism_decode(
    const PrismTokenizer* tok,
    const uint32_t* ids,
    size_t num_ids,
    uint8_t* out_bytes,
    size_t out_cap
) {
    if (!tok || num_ids == 0) return 0;
    return tok->inner.decode_into(ids, num_ids, out_bytes, out_cap);
}

PrismStreamDecoder* prism_stream_decoder_create(const PrismTokenizer* tok) {
    if (!tok) return nullptr;
    auto* dec = new PrismStreamDecoder();
    dec->tok = &tok->inner;
    dec->utf8_buf.reserve(64);
    return dec;
}

void prism_stream_decoder_reset(PrismStreamDecoder* dec) {
    if (!dec) return;
    dec->pending_morph = 0;
    dec->utf8_buf.clear();
}

void prism_stream_decoder_free(PrismStreamDecoder* dec) {
    delete dec;
}

size_t prism_stream_decoder_push(
    PrismStreamDecoder* dec,
    uint32_t token_id,
    uint8_t* out_buf,
    size_t out_cap
) {
    if (!dec || !dec->tok) return 0;
    const auto& t = *dec->tok;
    if (token_id >= t.vocab_size()) {
        dec->pending_morph = 0;
        return 0;
    }

    if (token_id == PRISM_TOK_CAP || token_id == PRISM_TOK_UPPER) {
        dec->pending_morph = token_id;
        return 0;
    }

    uint32_t morph = dec->pending_morph;
    dec->pending_morph = 0;

    size_t old_sz = dec->utf8_buf.size();
    if (token_id < 256u) {
        uint8_t b = static_cast<uint8_t>(token_id);
        if ((morph == PRISM_TOK_CAP || morph == PRISM_TOK_UPPER) && prism::is_ascii_lower(b)) {
            b &= ~0x20u;
        }
        dec->utf8_buf.push_back(b);
    } else {
        const auto& s = t.token(token_id).bytes;
        if (s.empty()) return 0;
        dec->utf8_buf.insert(
            dec->utf8_buf.end(),
            reinterpret_cast<const uint8_t*>(s.data()),
            reinterpret_cast<const uint8_t*>(s.data() + s.size())
        );
        if (morph == PRISM_TOK_CAP) {
            for (size_t k = old_sz; k < dec->utf8_buf.size(); ++k) {
                uint8_t c = dec->utf8_buf[k];
                if (prism::is_ascii_alpha(c)) {
                    if (prism::is_ascii_lower(c)) dec->utf8_buf[k] = c & ~0x20u;
                    break;
                }
            }
        } else if (morph == PRISM_TOK_UPPER) {
            for (size_t k = old_sz; k < dec->utf8_buf.size(); ++k) {
                uint8_t c = dec->utf8_buf[k];
                if (prism::is_ascii_lower(c)) dec->utf8_buf[k] = c & ~0x20u;
            }
        }
    }

    size_t ready = complete_utf8_prefix_len(dec->utf8_buf.data(), dec->utf8_buf.size());
    if (ready == 0) return 0;

    size_t to_write = (out_buf != nullptr) ? std::min(ready, out_cap) : 0;
    if (to_write > 0) {
        std::memcpy(out_buf, dec->utf8_buf.data(), to_write);
    }
    dec->utf8_buf.erase(dec->utf8_buf.begin(), dec->utf8_buf.begin() + static_cast<ptrdiff_t>(to_write));
    return to_write;
}

size_t prism_stream_decoder_flush(
    PrismStreamDecoder* dec,
    uint8_t* out_buf,
    size_t out_cap
) {
    if (!dec) return 0;
    dec->pending_morph = 0;
    size_t n = dec->utf8_buf.size();
    size_t to_write = (out_buf != nullptr) ? std::min(n, out_cap) : 0;
    if (to_write > 0) {
        std::memcpy(out_buf, dec->utf8_buf.data(), to_write);
    }
    dec->utf8_buf.erase(dec->utf8_buf.begin(), dec->utf8_buf.begin() + static_cast<ptrdiff_t>(to_write));
    return to_write;
}

// ============================================================================
// CUDA GPU C-ABI
// ============================================================================
int prism_gpu_available(void) {
    auto info = prism::query_gpu_device();
    return info.available ? 1 : 0;
}

int prism_gpu_device_name(char* out_name, size_t cap) {
    auto info = prism::query_gpu_device();
    if (!info.available) return 0;
    if (out_name && cap > 0) {
        std::snprintf(out_name, cap, "%s (SM %d.%d, %d SMs)",
                      info.name.c_str(), info.major, info.minor, info.sm_count);
    }
    return 1;
}

PrismGpuContext* prism_gpu_create(const PrismTokenizer* tok) {
    if (!tok) return nullptr;
    try {
        return new PrismGpuContext(tok->inner);
    } catch (...) {
        return nullptr;
    }
}

void prism_gpu_free(PrismGpuContext* ctx) {
    delete ctx;
}

size_t prism_gpu_encode(
    PrismGpuContext* ctx,
    const uint8_t* data,
    size_t len,
    uint32_t* out_ids,
    size_t out_cap,
    double* out_kernel_ms
) {
    if (!ctx || len == 0) return 0;
    try {
        return ctx->inner.encode_host(data, len, out_ids, out_cap, out_kernel_ms);
    } catch (...) {
        return 0;
    }
}

size_t prism_gpu_benchmark_vram_encode(
    PrismGpuContext* ctx,
    const uint8_t* host_data,
    size_t len,
    uint32_t iterations,
    double* out_avg_kernel_ms
) {
    if (!ctx || !host_data || len == 0 || iterations == 0) return 0;
    try {
        std::vector<size_t> h_offsets;
        prism::compute_canonical_chunks(host_data, len, h_offsets);
        size_t num_chunks = h_offsets.size() - 1;

        uint8_t*  d_text = ctx->inner.ensure_device_text_buf(len);
        uint32_t* d_ids  = ctx->inner.ensure_device_ids_buf(len);
        size_t*   d_offs = ctx->inner.ensure_device_offsets_buf(num_chunks + 2);

        cudaMemcpy(d_text, host_data, len, cudaMemcpyHostToDevice);
        cudaMemcpy(d_offs, h_offsets.data(), (num_chunks + 1) * sizeof(size_t), cudaMemcpyHostToDevice);

        // Warmup run
        size_t tok_count = ctx->inner.encode_device(d_text, len, d_offs, num_chunks, true, d_ids, nullptr);

        double total_ms = 0.0;
        for (uint32_t it = 0; it < iterations; ++it) {
            double ms = 0.0;
            tok_count = ctx->inner.encode_device(d_text, len, d_offs, num_chunks, true, d_ids, &ms);
            total_ms += ms;
        }
        if (out_avg_kernel_ms) {
            *out_avg_kernel_ms = total_ms / static_cast<double>(iterations);
        }
        return tok_count;
    } catch (...) {
        return 0;
    }
}

size_t prism_gpu_decode(
    PrismGpuContext* ctx,
    const uint32_t* ids,
    size_t num_ids,
    uint8_t* out_bytes,
    size_t out_cap,
    double* out_kernel_ms
) {
    if (!ctx || num_ids == 0) return 0;
    try {
        return ctx->inner.decode_host(ids, num_ids, out_bytes, out_cap, out_kernel_ms);
    } catch (...) {
        return 0;
    }
}

size_t prism_gpu_benchmark_vram_decode(
    PrismGpuContext* ctx,
    const uint32_t* host_ids,
    size_t num_ids,
    uint32_t iterations,
    double* out_avg_kernel_ms
) {
    if (!ctx || !host_ids || num_ids == 0 || iterations == 0) return 0;
    try {
        uint32_t* d_ids_src = nullptr;
        cudaMalloc(&d_ids_src, num_ids * sizeof(uint32_t));
        cudaMemcpy(d_ids_src, host_ids, num_ids * sizeof(uint32_t), cudaMemcpyHostToDevice);
        uint8_t* d_out = ctx->inner.ensure_device_text_buf(num_ids * 32 + 1024);

        size_t total_bytes = ctx->inner.decode_device(d_ids_src, num_ids, d_out, nullptr);

        double total_ms = 0.0;
        for (uint32_t it = 0; it < iterations; ++it) {
            double ms = 0.0;
            total_bytes = ctx->inner.decode_device(d_ids_src, num_ids, d_out, &ms);
            total_ms += ms;
        }
        cudaFree(d_ids_src);
        if (out_avg_kernel_ms) {
            *out_avg_kernel_ms = total_ms / static_cast<double>(iterations);
        }
        return total_bytes;
    } catch (...) {
        return 0;
    }
}

} // extern "C"
