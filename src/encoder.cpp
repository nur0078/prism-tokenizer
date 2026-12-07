#include "prism.hpp"
#include "chunker.hpp"
#include "numeric.hpp"
#include "trie.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <thread>

namespace prism {

namespace {
constexpr uint32_t PRISM_MAGIC   = 0x4D535250u; // "PRSM"
constexpr uint32_t PRISM_VERSION = 1u;
constexpr uint32_t INF_COST      = 0x3FFFFFFFu;
} // namespace

Tokenizer::Tokenizer() : trie_(std::make_unique<FlatRadixTrie>()) {}
Tokenizer::~Tokenizer() = default;
Tokenizer::Tokenizer(Tokenizer&&) noexcept = default;
Tokenizer& Tokenizer::operator=(Tokenizer&&) noexcept = default;

void Tokenizer::init_from_vocab(
    std::vector<TokenEntry> vocab,
    bool enable_case_morphism,
    bool enable_numeric_alignment
) {
    vocab_ = std::move(vocab);
    enable_case_morphism_ = enable_case_morphism;
    enable_numeric_alignment_ = enable_numeric_alignment;
    build_index();
}

void Tokenizer::build_index() {
    max_token_bytes_ = 1;
    for (const auto& e : vocab_) {
        if (!(e.flags & (FLAG_SPECIAL | FLAG_MORPHISM))) {
            if (e.bytes.size() > max_token_bytes_) {
                max_token_bytes_ = static_cast<uint32_t>(e.bytes.size());
            }
        }
    }
    if (!trie_) {
        trie_ = std::make_unique<FlatRadixTrie>();
    }
    trie_->build(vocab_);
}

int64_t Tokenizer::piece_to_id(std::string_view bytes) const noexcept {
    if (!trie_) return -1;
    auto it = trie_->exact_map_.find(bytes);
    if (it == trie_->exact_map_.end()) return -1;
    return static_cast<int64_t>(it->second);
}

// L1-cache-resident stack Viterbi lattice encoder for a single canonical chunk (len < CHUNK_BUF_CAP).
size_t Tokenizer::encode_chunk(
    const uint8_t* raw,
    size_t len,
    uint32_t* out_ids,
    uint32_t max_tok_override
) const {
    if (len == 0) return 0;

    uint32_t dp[CHUNK_BUF_CAP + 1];
    uint16_t back_prev[CHUNK_BUF_CAP + 1];
    uint32_t back_tok[CHUNK_BUF_CAP + 1];
    uint16_t back_morph[CHUNK_BUF_CAP + 1]; // 0 = none, PRISM_TOK_CAP, or PRISM_TOK_UPPER

    uint8_t lower_buf[CHUNK_BUF_CAP];
    uint16_t next_upper[CHUNK_BUF_CAP + 1];
    uint16_t next_lower[CHUNK_BUF_CAP + 1];
    uint8_t fence_buf[CHUNK_BUF_CAP + 1];
    uint8_t max_span[CHUNK_BUF_CAP];

    if (enable_case_morphism_) {
        for (size_t i = 0; i < len; ++i) {
            uint8_t c = raw[i];
            uint8_t is_up = (static_cast<uint8_t>(c - 'A') < 26u) ? 0x20u : 0x00u;
            lower_buf[i] = c | is_up;
        }
        next_upper[len] = static_cast<uint16_t>(len);
        next_lower[len] = static_cast<uint16_t>(len);
        for (size_t p = len; p-- > 0;) {
            uint8_t c = raw[p];
            next_upper[p] = is_ascii_upper(c) ? static_cast<uint16_t>(p) : next_upper[p + 1];
            next_lower[p] = is_ascii_lower(c) ? static_cast<uint16_t>(p) : next_lower[p + 1];
        }
    }

    if (enable_numeric_alignment_) {
        compute_numeric_max_span(raw, len, fence_buf, max_span);
    } else {
        std::memset(max_span, 255, len);
    }

    dp[0] = 0;
    for (size_t i = 1; i <= len; ++i) {
        dp[i] = INF_COST;
    }

    const FlatRadixTrie& trie = *trie_;
    const uint16_t cap_cost   = (vocab_.size() > PRISM_TOK_CAP)   ? vocab_[PRISM_TOK_CAP].cost_q8   : 4000;
    const uint16_t upper_cost = (vocab_.size() > PRISM_TOK_UPPER) ? vocab_[PRISM_TOK_UPPER].cost_q8 : 4500;
    const size_t max_tok = (max_tok_override > 0 && max_tok_override < max_token_bytes_)
        ? static_cast<size_t>(max_tok_override)
        : static_cast<size_t>(max_token_bytes_);

    for (size_t i = 0; i < len; ++i) {
        const uint32_t base_cost = dp[i];
        if (base_cost >= INF_COST) continue;

        // 1. Guaranteed single-byte edge (ID 0..255 == raw[i])
        {
            uint8_t b0 = raw[i];
            uint32_t c1 = base_cost + trie.cost_1[b0];
            if (c1 < dp[i + 1]) {
                dp[i + 1]         = c1;
                back_prev[i + 1]  = static_cast<uint16_t>(i);
                back_tok[i + 1]   = static_cast<uint32_t>(b0);
                back_morph[i + 1] = 0;
            }
        }

        size_t avail = len - i;
        if (avail > max_tok) avail = max_tok;
        if (avail > max_span[i]) avail = max_span[i];
        if (avail < 2) continue;

        // 2. Direct vocabulary matches of length >= 2
        trie.for_each_match_ge2(raw + i, avail, [&](size_t m, uint32_t tok_id, uint16_t tok_cost) {
            uint32_t cand = base_cost + tok_cost;
            size_t nxt = i + m;
            if (cand < dp[nxt]) {
                dp[nxt]         = cand;
                back_prev[nxt]  = static_cast<uint16_t>(i);
                back_tok[nxt]   = tok_id;
                back_morph[nxt] = 0;
            }
        });

        // 3. Reversible Case-Morphism lattice edges (<|cap|> and <|upper|>) via O(1) next_upper/next_lower lookup!
        if (enable_case_morphism_) {
            size_t nu1 = next_upper[i];
            size_t nl1 = next_lower[i];
            if (nu1 < i + avail && nu1 < nl1) {
                size_t u1 = nu1 - i;
                size_t u2 = std::min<size_t>(avail, static_cast<size_t>(next_upper[nu1 + 1]) - i);
                size_t l1 = std::min<size_t>(avail, nl1 - i);
                size_t morph_avail = (u2 > l1) ? u2 : l1;
                if (morph_avail >= 3) {
                    trie.for_each_match_ge2(lower_buf + i, morph_avail,
                        [&](size_t m, uint32_t tok_id, uint16_t tok_cost) {
                            if (m < 3) return;
                            size_t nxt = i + m;
                            if (m > u1 && m <= u2) {
                                uint32_t cand = base_cost + cap_cost + tok_cost;
                                if (cand < dp[nxt]) {
                                    dp[nxt]         = cand;
                                    back_prev[nxt]  = static_cast<uint16_t>(i);
                                    back_tok[nxt]   = tok_id;
                                    back_morph[nxt] = PRISM_TOK_CAP;
                                }
                            } else if (m > u2 && m <= l1) {
                                uint32_t cand = base_cost + upper_cost + tok_cost;
                                if (cand < dp[nxt]) {
                                    dp[nxt]         = cand;
                                    back_prev[nxt]  = static_cast<uint16_t>(i);
                                    back_tok[nxt]   = tok_id;
                                    back_morph[nxt] = PRISM_TOK_UPPER;
                                }
                            }
                        }
                    );
                }
            }
        }
    }

    // Backtrack optimal path (remember: total emitted tokens <= len is mathematically guaranteed!)
    uint32_t rev_ids[CHUNK_BUF_CAP];
    size_t count = 0;
    size_t cur = len;
    while (cur > 0) {
        rev_ids[count++] = back_tok[cur];
        uint16_t morph = back_morph[cur];
        if (morph != 0) {
            rev_ids[count++] = static_cast<uint32_t>(morph);
        }
        cur = back_prev[cur];
    }

    if (out_ids != nullptr) {
        for (size_t k = 0; k < count; ++k) {
            out_ids[k] = rev_ids[count - 1 - k];
        }
    }
    return count;
}

uint64_t Tokenizer::min_cost_excluding(std::string_view piece, uint32_t excluded_id) const {
    const size_t len = piece.size();
    if (len == 0 || len >= CHUNK_BUF_CAP) return INF_COST;
    const uint8_t* raw = reinterpret_cast<const uint8_t*>(piece.data());

    uint32_t dp[CHUNK_BUF_CAP + 1];
    uint8_t lower_buf[CHUNK_BUF_CAP];
    uint8_t fence_buf[CHUNK_BUF_CAP + 1];
    uint8_t max_span[CHUNK_BUF_CAP];

    if (enable_case_morphism_) {
        for (size_t i = 0; i < len; ++i) {
            uint8_t c = raw[i];
            lower_buf[i] = c | ((static_cast<uint8_t>(c - 'A') < 26u) ? 0x20u : 0x00u);
        }
    }
    if (enable_numeric_alignment_) {
        compute_numeric_max_span(raw, len, fence_buf, max_span);
    } else {
        std::memset(max_span, 255, len);
    }

    dp[0] = 0;
    for (size_t i = 1; i <= len; ++i) dp[i] = INF_COST;

    const FlatRadixTrie& trie = *trie_;
    const uint16_t cap_cost   = (vocab_.size() > PRISM_TOK_CAP)   ? vocab_[PRISM_TOK_CAP].cost_q8   : 4000;
    const uint16_t upper_cost = (vocab_.size() > PRISM_TOK_UPPER) ? vocab_[PRISM_TOK_UPPER].cost_q8 : 4500;

    for (size_t i = 0; i < len; ++i) {
        uint32_t base_cost = dp[i];
        if (base_cost >= INF_COST) continue;

        uint8_t b0 = raw[i];
        if (static_cast<uint32_t>(b0) != excluded_id) {
            uint32_t c1 = base_cost + trie.cost_1[b0];
            if (c1 < dp[i + 1]) dp[i + 1] = c1;
        }

        size_t avail = std::min({len - i, static_cast<size_t>(max_token_bytes_), static_cast<size_t>(max_span[i])});
        if (avail < 2) continue;

        trie.for_each_match_ge2(raw + i, avail, [&](size_t m, uint32_t tok_id, uint16_t tok_cost) {
            if (tok_id == excluded_id) return;
            uint32_t cand = base_cost + tok_cost;
            if (cand < dp[i + m]) dp[i + m] = cand;
        });

        if (enable_case_morphism_) {
            size_t u1 = avail;
            for (size_t k = 0; k < avail; ++k) {
                uint8_t c = raw[i + k];
                if (is_ascii_alpha(c)) {
                    if (is_ascii_upper(c)) u1 = k;
                    break;
                }
            }
            if (u1 < avail) {
                size_t u2 = avail, l1 = avail;
                for (size_t k = u1 + 1; k < avail; ++k) {
                    uint8_t c = raw[i + k];
                    if (u2 == avail && is_ascii_upper(c)) u2 = k;
                    if (l1 == avail && is_ascii_lower(c)) l1 = k;
                    if (u2 < avail && l1 < avail) break;
                }
                size_t morph_avail = (u2 > l1) ? u2 : l1;
                if (morph_avail >= 3) {
                    trie.for_each_match_ge2(lower_buf + i, morph_avail,
                        [&](size_t m, uint32_t tok_id, uint16_t tok_cost) {
                            if (m < 3 || tok_id == excluded_id) return;
                            if (m > u1 && m <= u2) {
                                uint32_t cand = base_cost + cap_cost + tok_cost;
                                if (cand < dp[i + m]) dp[i + m] = cand;
                            } else if (m > u2 && m <= l1) {
                                uint32_t cand = base_cost + upper_cost + tok_cost;
                                if (cand < dp[i + m]) dp[i + m] = cand;
                            }
                        }
                    );
                }
            }
        }
    }
    return dp[len];
}

uint64_t Tokenizer::accumulate_counts_chunk(
    const uint8_t* data,
    size_t len,
    uint64_t* counts_out,
    uint32_t max_tok_override
) const {
    if (len == 0) return 0;
    uint32_t tmp_ids[CHUNK_BUF_CAP];
    size_t n = encode_chunk(data, len, tmp_ids, max_tok_override);
    uint64_t total_cost = 0;
    for (size_t k = 0; k < n; ++k) {
        uint32_t id = tmp_ids[k];
        counts_out[id] += 1;
        total_cost += vocab_[id].cost_q8;
    }
    return total_cost;
}

size_t Tokenizer::encode_into(
    const uint8_t* data,
    size_t len,
    uint32_t* out_ids,
    size_t out_cap,
    uint32_t num_threads
) const {
    if (len == 0) return 0;

    std::vector<size_t> offsets;
    compute_canonical_chunks(data, len, offsets);
    const size_t num_chunks = offsets.size() - 1;

    if (num_chunks == 1) {
        if (out_ids != nullptr && out_cap >= len) {
            return encode_chunk(data, len, out_ids);
        }
        uint32_t scratch[CHUNK_BUF_CAP];
        size_t n = encode_chunk(data, len, scratch);
        if (out_ids != nullptr && out_cap >= n) {
            std::memcpy(out_ids, scratch, n * sizeof(uint32_t));
        }
        return n;
    }

    if (num_threads == 0) {
        num_threads = std::max(1u, std::thread::hardware_concurrency());
    }
    if (num_chunks < 8 || num_threads <= 1) {
        size_t written = 0;
        uint32_t scratch[CHUNK_BUF_CAP];
        for (size_t c = 0; c < num_chunks; ++c) {
            size_t c_off = offsets[c];
            size_t c_len = offsets[c + 1] - c_off;
            if (out_ids != nullptr && written + c_len <= out_cap) {
                written += encode_chunk(data + c_off, c_len, out_ids + written);
            } else {
                size_t n = encode_chunk(data + c_off, c_len, scratch);
                if (out_ids != nullptr && written + n <= out_cap) {
                    std::memcpy(out_ids + written, scratch, n * sizeof(uint32_t));
                }
                written += n;
            }
        }
        return written;
    }

    // Multi-threaded parallel chunk encoding with uninitialized staging + single-join compaction
    uint32_t actual_threads = std::min<uint32_t>(num_threads, static_cast<uint32_t>(num_chunks));
    std::vector<size_t> chunk_tok_counts(num_chunks);
    std::unique_ptr<uint32_t[]> staging(new uint32_t[len]);

    auto worker = [&](uint32_t tid) {
        size_t start_c = (num_chunks * tid) / actual_threads;
        size_t end_c   = (num_chunks * (tid + 1)) / actual_threads;
        for (size_t c = start_c; c < end_c; ++c) {
            size_t c_off = offsets[c];
            size_t c_len = offsets[c + 1] - c_off;
            chunk_tok_counts[c] = encode_chunk(data + c_off, c_len, staging.get() + c_off);
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(actual_threads - 1);
    for (uint32_t t = 1; t < actual_threads; ++t) {
        pool.emplace_back(worker, t);
    }
    worker(0);
    for (auto& th : pool) th.join();

    // Exclusive prefix sum of chunk_tok_counts
    std::vector<size_t> tok_offsets(num_chunks + 1, 0);
    for (size_t c = 0; c < num_chunks; ++c) {
        tok_offsets[c + 1] = tok_offsets[c] + chunk_tok_counts[c];
    }
    size_t total_tokens = tok_offsets[num_chunks];

    if (out_ids != nullptr && out_cap >= total_tokens) {
        auto copy_worker = [&](uint32_t tid) {
            size_t start_c = (num_chunks * tid) / actual_threads;
            size_t end_c   = (num_chunks * (tid + 1)) / actual_threads;
            for (size_t c = start_c; c < end_c; ++c) {
                size_t n = chunk_tok_counts[c];
                if (n > 0) {
                    std::memcpy(
                        out_ids + tok_offsets[c],
                        staging.get() + offsets[c],
                        n * sizeof(uint32_t)
                    );
                }
            }
        };
        pool.clear();
        for (uint32_t t = 1; t < actual_threads; ++t) {
            pool.emplace_back(copy_worker, t);
        }
        copy_worker(0);
        for (auto& th : pool) th.join();
    }

    return total_tokens;
}

std::vector<uint32_t> Tokenizer::encode(std::string_view text, uint32_t num_threads) const {
    std::vector<uint32_t> ids(text.size());
    if (text.empty()) return ids;
    size_t n = encode_into(
        reinterpret_cast<const uint8_t*>(text.data()),
        text.size(),
        ids.data(),
        ids.size(),
        num_threads
    );
    ids.resize(n);
    return ids;
}

// O(1)-lookback branch-light decoder (100% consistent with parallel GPU decoder!)
size_t Tokenizer::decode_into(
    const uint32_t* ids,
    size_t num_ids,
    uint8_t* out_bytes,
    size_t out_cap
) const {
    const uint32_t vsize = static_cast<uint32_t>(vocab_.size());

    // First compute exact byte length if buffer is null or potentially undersized
    size_t total_bytes = 0;
    for (size_t idx = 0; idx < num_ids; ++idx) {
        uint32_t id = ids[idx];
        if (id < 256u) {
            total_bytes += 1;
        } else if (id < vsize) {
            total_bytes += vocab_[id].bytes.size();
        }
    }

    if (out_bytes == nullptr || out_cap < total_bytes) {
        return total_bytes;
    }

    size_t pos = 0;
    for (size_t idx = 0; idx < num_ids; ++idx) {
        uint32_t id = ids[idx];
        if (id >= vsize) continue;

        uint32_t prev_id = (idx > 0) ? ids[idx - 1] : 0u;

        if (id < 256u) {
            uint8_t b = static_cast<uint8_t>(id);
            if ((prev_id == PRISM_TOK_CAP || prev_id == PRISM_TOK_UPPER) && is_ascii_lower(b)) {
                b &= ~0x20u;
            }
            out_bytes[pos++] = b;
            continue;
        }

        const TokenEntry& te = vocab_[id];
        const size_t blen = te.bytes.size();
        if (blen == 0) continue; // Control or morphism token itself emits 0 bytes

        uint8_t* dst = out_bytes + pos;
        std::memcpy(dst, te.bytes.data(), blen);

        if (prev_id == PRISM_TOK_CAP) {
            for (size_t k = 0; k < blen; ++k) {
                uint8_t c = dst[k];
                if (is_ascii_alpha(c)) {
                    if (is_ascii_lower(c)) {
                        dst[k] = c & ~0x20u;
                    }
                    break;
                }
            }
        } else if (prev_id == PRISM_TOK_UPPER) {
            for (size_t k = 0; k < blen; ++k) {
                uint8_t c = dst[k];
                if (is_ascii_lower(c)) {
                    dst[k] = c & ~0x20u;
                }
            }
        }

        pos += blen;
    }
    return pos;
}

std::string Tokenizer::decode(const uint32_t* ids, size_t num_ids) const {
    size_t needed = decode_into(ids, num_ids, nullptr, 0);
    std::string out(needed, '\0');
    if (needed > 0) {
        decode_into(ids, num_ids, reinterpret_cast<uint8_t*>(out.data()), needed);
    }
    return out;
}

bool Tokenizer::save(const std::string& path) const {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;

    uint32_t magic   = PRISM_MAGIC;
    uint32_t version = PRISM_VERSION;
    uint32_t vsize   = static_cast<uint32_t>(vocab_.size());
    uint32_t flags   = (enable_case_morphism_ ? 1u : 0u) |
                       (enable_numeric_alignment_ ? 2u : 0u);

    out.write(reinterpret_cast<const char*>(&magic), 4);
    out.write(reinterpret_cast<const char*>(&version), 4);
    out.write(reinterpret_cast<const char*>(&vsize), 4);
    out.write(reinterpret_cast<const char*>(&flags), 4);

    for (uint32_t i = 0; i < vsize; ++i) {
        const auto& e = vocab_[i];
        uint16_t len = static_cast<uint16_t>(e.bytes.size());
        out.write(reinterpret_cast<const char*>(&e.cost_q8), 2);
        out.write(reinterpret_cast<const char*>(&e.flags), 1);
        out.write(reinterpret_cast<const char*>(&len), 2);
        if (len > 0) {
            out.write(e.bytes.data(), len);
        }
    }
    return static_cast<bool>(out);
}

Tokenizer Tokenizer::load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open PRISM model file: " + path);
    }
    uint32_t magic = 0, version = 0, vsize = 0, flags = 0;
    in.read(reinterpret_cast<char*>(&magic), 4);
    in.read(reinterpret_cast<char*>(&version), 4);
    in.read(reinterpret_cast<char*>(&vsize), 4);
    in.read(reinterpret_cast<char*>(&flags), 4);

    if (magic != PRISM_MAGIC || version != PRISM_VERSION || vsize < PRISM_NUM_RESERVED) {
        throw std::runtime_error("Invalid or corrupted PRISM model file: " + path);
    }

    std::vector<TokenEntry> vocab(vsize);
    for (uint32_t i = 0; i < vsize; ++i) {
        uint16_t len = 0;
        in.read(reinterpret_cast<char*>(&vocab[i].cost_q8), 2);
        in.read(reinterpret_cast<char*>(&vocab[i].flags), 1);
        in.read(reinterpret_cast<char*>(&len), 2);
        if (len > 0) {
            vocab[i].bytes.resize(len);
            in.read(vocab[i].bytes.data(), len);
        }
    }
    if (!in) {
        throw std::runtime_error("Truncated PRISM model file: " + path);
    }

    Tokenizer tok;
    tok.init_from_vocab(
        std::move(vocab),
        (flags & 1u) != 0,
        (flags & 2u) != 0
    );
    return tok;
}

} // namespace prism
