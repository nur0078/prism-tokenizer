#pragma once

#include "prism_c.h"
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace prism {

struct TokenEntry {
    std::string bytes;      // Empty for pure control/morphism tokens (256..263)
    uint16_t    cost_q8 = 0;// Fixed-point 1/256 bits (-256 * log2(P))
    uint8_t     flags   = 0;// Bit 0: control/special, Bit 1: morphism, Bit 2: numeric, Bit 3: superword
};

enum TokenFlags : uint8_t {
    FLAG_NONE      = 0,
    FLAG_SPECIAL   = 1 << 0,
    FLAG_MORPHISM  = 1 << 1,
    FLAG_NUMERIC   = 1 << 2,
    FLAG_SUPERWORD = 1 << 3,
};

class FlatRadixTrie;

class Tokenizer {
public:
    Tokenizer();
    ~Tokenizer();
    Tokenizer(Tokenizer&&) noexcept;
    Tokenizer& operator=(Tokenizer&&) noexcept;

    static Tokenizer train(std::string_view corpus, const PrismTrainConfig& cfg);
    static Tokenizer train_from_file(const std::string& path, const PrismTrainConfig& cfg);
    static Tokenizer load(const std::string& path);
    bool save(const std::string& path) const;

    void build_index();

    // Core operations
    std::vector<uint32_t> encode(std::string_view text, uint32_t num_threads = 1) const;
    size_t encode_into(const uint8_t* data, size_t len, uint32_t* out_ids, size_t out_cap, uint32_t num_threads = 1) const;

    // Encode disallowing one specific token ID (used during exact MDL delta-loss pruning in EM!)
    uint64_t min_cost_excluding(std::string_view piece, uint32_t excluded_id) const;

    // Viterbi E-step helper for EM training: returns total corpus Q8 cost and accumulates token counts
    uint64_t accumulate_counts_chunk(
        const uint8_t* data,
        size_t len,
        uint64_t* counts_out,
        uint32_t max_tok_override = 0
    ) const;

    std::string decode(const uint32_t* ids, size_t num_ids) const;
    size_t decode_into(const uint32_t* ids, size_t num_ids, uint8_t* out_bytes, size_t out_cap) const;

    uint32_t vocab_size() const noexcept { return static_cast<uint32_t>(vocab_.size()); }
    uint32_t max_token_bytes() const noexcept { return max_token_bytes_; }
    const TokenEntry& token(uint32_t id) const noexcept { return vocab_[id]; }
    int64_t piece_to_id(std::string_view bytes) const noexcept;

    bool case_morphism_enabled() const noexcept { return enable_case_morphism_; }
    bool numeric_alignment_enabled() const noexcept { return enable_numeric_alignment_; }
    const FlatRadixTrie& trie() const noexcept { return *trie_; }

    // Internal builder access
    void init_from_vocab(
        std::vector<TokenEntry> vocab,
        bool enable_case_morphism,
        bool enable_numeric_alignment
    );

private:
    std::vector<TokenEntry> vocab_;
    uint32_t max_token_bytes_ = 1;
    bool enable_case_morphism_ = true;
    bool enable_numeric_alignment_ = true;
    std::unique_ptr<FlatRadixTrie> trie_;

    size_t encode_chunk(
        const uint8_t* data,
        size_t len,
        uint32_t* out_ids,
        uint32_t max_tok_override = 0
    ) const;
};

} // namespace prism
