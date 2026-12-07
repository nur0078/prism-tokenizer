#include "prism.hpp"
#include "chunker.hpp"
#include "numeric.hpp"
#include "trie.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace prism {

namespace {

bool is_valid_utf8(std::string_view s) noexcept {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(s.data());
    size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        uint8_t b0 = p[i];
        if (b0 < 0x80u) {
            ++i;
        } else if ((b0 & 0xE0u) == 0xC0u) {
            if (b0 < 0xC2u || i + 1 >= n || (p[i + 1] & 0xC0u) != 0x80u) return false;
            i += 2;
        } else if ((b0 & 0xF0u) == 0xE0u) {
            if (i + 2 >= n || (p[i + 1] & 0xC0u) != 0x80u || (p[i + 2] & 0xC0u) != 0x80u) return false;
            if (b0 == 0xE0u && p[i + 1] < 0xA0u) return false;
            if (b0 == 0xEDu && p[i + 1] >= 0xA0u) return false;
            i += 3;
        } else if ((b0 & 0xF8u) == 0xF0u) {
            if (b0 > 0xF4u || i + 3 >= n ||
                (p[i + 1] & 0xC0u) != 0x80u ||
                (p[i + 2] & 0xC0u) != 0x80u ||
                (p[i + 3] & 0xC0u) != 0x80u) return false;
            if (b0 == 0xF0u && p[i + 1] < 0x90u) return false;
            if (b0 == 0xF4u && p[i + 1] >= 0x90u) return false;
            i += 4;
        } else {
            return false;
        }
    }
    return true;
}

inline size_t utf8_char_len(const uint8_t* p, size_t avail) noexcept {
    if (avail == 0) return 0;
    uint8_t b0 = p[0];
    if (b0 < 0x80u) return 1;
    if ((b0 & 0xE0u) == 0xC0u && avail >= 2 && (p[1] & 0xC0u) == 0x80u) return 2;
    if ((b0 & 0xF0u) == 0xE0u && avail >= 3 && (p[1] & 0xC0u) == 0x80u && (p[2] & 0xC0u) == 0x80u) return 3;
    if ((b0 & 0xF8u) == 0xF0u && avail >= 4 && (p[1] & 0xC0u) == 0x80u && (p[2] & 0xC0u) == 0x80u && (p[3] & 0xC0u) == 0x80u) return 4;
    return 1;
}

inline bool is_single_multibyte_codepoint(std::string_view s) noexcept {
    if (s.size() < 2 || s.size() > 4) return false;
    return is_valid_utf8(s) &&
           utf8_char_len(reinterpret_cast<const uint8_t*>(s.data()), s.size()) == s.size();
}

inline bool is_word_byte(uint8_t b) noexcept {
    return is_ascii_alpha(b) || b >= 0x80u;
}

inline bool is_code_op_byte(uint8_t b) noexcept {
    switch (b) {
        case '=': case '!': case '<': case '>': case '-': case '+':
        case '*': case '/': case ':': case '&': case '|': case '_':
        case '.': case '#':
            return true;
        default:
            return false;
    }
}

inline bool is_space_attachable_punct(uint8_t b) noexcept {
    if (is_code_op_byte(b)) return true;
    switch (b) {
        case '(': case '{': case '[': case '"': case '\'': case '$': case '@': case '%': case '~':
            return true;
        default:
            return false;
    }
}

struct PairHash {
    size_t operator()(const std::pair<uint32_t, uint32_t>& p) const noexcept {
        uint64_t v = (static_cast<uint64_t>(p.first) << 32) | static_cast<uint64_t>(p.second);
        v ^= v >> 33;
        v *= 0xff51afd7ed558ccdULL;
        v ^= v >> 33;
        return static_cast<size_t>(v);
    }
};

struct CorpusStats {
    uint64_t raw_byte_counts[256] = {0};
    std::unordered_map<std::string, uint64_t> utf8_cp_counts;
    std::unordered_map<std::string, uint64_t> piece_counts;
    std::unordered_map<std::string, uint32_t> piece_to_seq_id;
    std::vector<std::string> id_to_piece;
    std::vector<uint64_t> unigram_by_id;
    std::unordered_map<std::pair<uint32_t, uint32_t>, uint64_t, PairHash> bigram_counts;
    uint64_t total_stream_chunks = 0;
    uint64_t total_bytes = 0;
};

// Accumulate structural pre-chunks, UTF-8 codepoint counts, and cross-boundary bigrams
// for a contiguous buffer slice (called once for in-memory training or repeatedly while streaming 1GB+ files!).
void accumulate_corpus_stats(
    const uint8_t* data,
    size_t len,
    bool enable_numeric_alignment,
    CorpusStats& st,
    bool collect_bigrams
) {
    if (len == 0) return;
    st.total_bytes += len;

    // 1. Raw byte & multi-byte UTF-8 codepoint scan
    for (size_t i = 0; i < len; ++i) {
        st.raw_byte_counts[data[i]] += 1;
    }
    {
        size_t i = 0;
        while (i < len) {
            if (data[i] < 0x80u) {
                ++i;
            } else {
                size_t cl = utf8_char_len(data + i, len - i);
                if (cl >= 2) {
                    std::string cp(reinterpret_cast<const char*>(data + i), cl);
                    if (is_valid_utf8(cp)) {
                        st.utf8_cp_counts[cp] += 1;
                    }
                    i += cl;
                } else {
                    ++i;
                }
            }
        }
    }

    // 2. Structural pre-segmentation in 64 KB windows
    constexpr size_t WIN = 65536;
    std::vector<uint8_t> fence_buf(WIN + 1);
    std::vector<uint8_t> max_span(WIN);

    uint32_t prev_seq_id = UINT32_MAX;
    bool prev_can_merge_right = false;

    size_t base = 0;
    while (base < len) {
        size_t wlen = std::min(WIN, len - base);
        if (base + wlen < len) {
            size_t back = wlen;
            while (back > wlen - 256 && back > 0 && data[base + back - 1] != '\n') {
                --back;
            }
            if (back > wlen - 256 && back > 0) {
                wlen = back;
            } else {
                while (wlen < len - base && (data[base + wlen] & 0xC0u) == 0x80u) {
                    ++wlen;
                }
            }
        }

        const uint8_t* ptr = data + base;
        if (enable_numeric_alignment) {
            compute_numeric_max_span(ptr, wlen, fence_buf.data(), max_span.data());
        } else {
            std::memset(max_span.data(), 255, wlen);
            std::memset(fence_buf.data(), 0, wlen + 1);
        }

        size_t i = 0;
        while (i < wlen) {
            size_t start = i;
            size_t limit = std::min<size_t>(wlen, i + std::min<size_t>(32, max_span[i]));
            bool is_fenced_num = enable_numeric_alignment && is_ascii_digit(ptr[i]) && fence_buf[i];

            if (is_fenced_num) {
                i = start + max_span[start];
                if (i > wlen) i = wlen;
            } else if (ptr[i] == '\n') {
                ++i;
                while (i < limit && (ptr[i] == ' ' || ptr[i] == '\t') && (i - start) < 16) {
                    ++i;
                }
            } else if (ptr[i] == ' ' && i + 1 < limit && ptr[i + 1] == ' ') {
                // Multi-space indentation run; stop 1 space before a word/operator so next token keeps leading ' '!
                ++i;
                while (i < limit && ptr[i] == ' ' && (i - start) < 16) {
                    if (i + 1 < limit && (is_word_byte(ptr[i + 1]) || is_space_attachable_punct(ptr[i + 1]))) {
                        break;
                    }
                    ++i;
                }
            } else if ((ptr[i] == ' ' && i + 1 < limit && is_word_byte(ptr[i + 1])) || is_word_byte(ptr[i])) {
                if (ptr[i] == ' ') ++i;
                bool started_multibyte = (i < limit && ptr[i] >= 0x80u);
                size_t word_limit = started_multibyte ? std::min<size_t>(limit, start + 12) : limit;
                while (i < word_limit) {
                    if (is_ascii_alpha(ptr[i])) {
                        if (started_multibyte) break;
                        ++i;
                    } else if (ptr[i] >= 0x80u) {
                        size_t cl = utf8_char_len(ptr + i, word_limit - i);
                        if (cl <= 1 || i + cl > word_limit) break;
                        i += cl;
                    } else if (is_ascii_digit(ptr[i]) && !fence_buf[i] && !started_multibyte) {
                        ++i;
                    } else {
                        break;
                    }
                }
            } else if (ptr[i] == '\'' && i + 1 < limit && is_ascii_alpha(ptr[i + 1])) {
                ++i;
                while (i < limit && is_ascii_alpha(ptr[i]) && (i - start) <= 4) {
                    ++i;
                }
            } else if ((ptr[i] == ' ' && i + 1 < limit && is_space_attachable_punct(ptr[i + 1])) ||
                       is_code_op_byte(ptr[i])) {
                // Attach optional leading ' ' to common code operators & opening punctuation (" =", " (", " {", " \"")!
                if (ptr[i] == ' ') ++i;
                if (is_code_op_byte(ptr[i])) {
                    while (i < limit && is_code_op_byte(ptr[i]) && (i - start) < 8) {
                        ++i;
                    }
                } else {
                    ++i;
                }
            } else {
                size_t cl = utf8_char_len(ptr + i, limit - i);
                i += (cl > 0) ? cl : 1;
            }

            if (i <= start) i = start + 1;
            std::string piece(reinterpret_cast<const char*>(ptr + start), i - start);
            st.piece_counts[piece] += 1;
            st.total_stream_chunks += 1;

            if (collect_bigrams) {
                uint32_t cur_id = UINT32_MAX;
                auto it = st.piece_to_seq_id.find(piece);
                if (it != st.piece_to_seq_id.end()) {
                    cur_id = it->second;
                    st.unigram_by_id[cur_id] += 1;
                } else if (st.id_to_piece.size() < 250000) {
                    cur_id = static_cast<uint32_t>(st.id_to_piece.size());
                    st.piece_to_seq_id.emplace(piece, cur_id);
                    st.id_to_piece.push_back(piece);
                    st.unigram_by_id.push_back(1);
                }

                bool cur_is_num = is_ascii_digit(static_cast<uint8_t>(piece[0])) ||
                                  (piece.size() >= 2 && piece[0] == '0' && (piece[1] == 'x' || piece[1] == 'X'));
                bool cur_starts_nl = (piece[0] == '\n' || piece[0] == '\r');
                bool can_merge_with_prev = prev_can_merge_right && !cur_is_num && !cur_starts_nl &&
                                           prev_seq_id != UINT32_MAX && cur_id != UINT32_MAX;

                if (can_merge_with_prev && st.bigram_counts.size() < 600000) {
                    const std::string& prev_p = st.id_to_piece[prev_seq_id];
                    if (prev_p.size() + piece.size() <= 20) {
                        st.bigram_counts[{prev_seq_id, cur_id}] += 1;
                    }
                }

                uint8_t last_ch = static_cast<uint8_t>(piece.back());
                bool noisy_punct = (last_ch == ',' || last_ch == ';' || last_ch == '?' ||
                                    last_ch == '!' || last_ch == ')' || last_ch == ']' ||
                                    last_ch == '}' || last_ch == '"' || last_ch == '\r');
                prev_seq_id = cur_id;
                prev_can_merge_right = !cur_is_num && !noisy_punct &&
                                       (piece.find('\n') == std::string::npos || piece[0] == '\n');
            }
        }

        base += wlen;
    }
}

void prune_low_freq_pieces(std::unordered_map<std::string, uint64_t>& mp, size_t max_entries) {
    if (mp.size() <= max_entries) return;
    std::vector<std::pair<uint64_t, std::string>> items;
    items.reserve(mp.size());
    for (auto& [k, v] : mp) {
        if (v >= 2) items.emplace_back(v, k);
    }
    size_t keep = std::min(items.size(), max_entries / 2);
    std::partial_sort(items.begin(), items.begin() + keep, items.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    items.resize(keep);
    mp.clear();
    mp.reserve(keep * 2);
    for (auto& [v, k] : items) {
        mp.emplace(std::move(k), v);
    }
}

// Fast priority-queue indexed BPE subword candidate miner
std::vector<std::pair<std::string, uint64_t>> mine_bpe_candidates(
    const std::unordered_map<std::string, uint64_t>& word_freqs,
    size_t max_merges,
    uint32_t min_pair_freq
) {
    struct WordNode {
        uint32_t sym;
        int32_t prev;
        int32_t next;
        bool alive;
    };

    std::vector<std::string> sym_bytes(256);
    for (uint32_t b = 0; b < 256; ++b) {
        sym_bytes[b] = std::string(1, static_cast<char>(b));
    }

    // Keep top 120,000 most frequent pre-chunks for ultra-fast, memory-bounded BPE mining
    std::vector<std::pair<uint64_t, std::string>> top_words;
    top_words.reserve(word_freqs.size());
    for (const auto& [w, cnt] : word_freqs) {
        if (w.size() >= 2 && w.size() <= 32 && cnt >= min_pair_freq) {
            top_words.emplace_back(cnt, w);
        }
    }
    constexpr size_t MAX_BPE_WORDS = 120000;
    if (top_words.size() > MAX_BPE_WORDS) {
        std::partial_sort(top_words.begin(), top_words.begin() + MAX_BPE_WORDS, top_words.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        top_words.resize(MAX_BPE_WORDS);
    }

    std::vector<uint64_t> w_counts;
    std::vector<std::vector<WordNode>> words;
    w_counts.reserve(top_words.size());
    words.reserve(top_words.size());

    for (const auto& [cnt, w] : top_words) {
        w_counts.push_back(cnt);
        std::vector<WordNode> nodes(w.size());
        for (size_t k = 0; k < w.size(); ++k) {
            nodes[k] = WordNode{
                static_cast<uint8_t>(w[k]),
                static_cast<int32_t>(k) - 1,
                (k + 1 < w.size()) ? static_cast<int32_t>(k + 1) : -1,
                true
            };
        }
        words.push_back(std::move(nodes));
    }

    std::unordered_map<std::pair<uint32_t, uint32_t>, uint64_t, PairHash> pair_freq;
    std::unordered_map<std::pair<uint32_t, uint32_t>, std::vector<std::pair<uint32_t, int32_t>>, PairHash> pair_occs;
    pair_freq.reserve(words.size() * 2 + 256);
    pair_occs.reserve(words.size() * 2 + 256);

    for (uint32_t wid = 0; wid < static_cast<uint32_t>(words.size()); ++wid) {
        const auto& nodes = words[wid];
        uint64_t c = w_counts[wid];
        for (size_t k = 0; k + 1 < nodes.size(); ++k) {
            auto pr = std::make_pair(nodes[k].sym, nodes[k + 1].sym);
            pair_freq[pr] += c;
            pair_occs[pr].emplace_back(wid, static_cast<int32_t>(k));
        }
    }

    struct HeapItem {
        uint64_t freq;
        uint32_t left;
        uint32_t right;
        bool operator<(const HeapItem& o) const noexcept {
            if (freq != o.freq) return freq < o.freq;
            if (left != o.left) return left > o.left;
            return right > o.right;
        }
    };

    std::priority_queue<HeapItem> pq;
    for (const auto& [pr, f] : pair_freq) {
        if (f >= min_pair_freq) {
            pq.push(HeapItem{f, pr.first, pr.second});
        }
    }

    std::vector<std::pair<std::string, uint64_t>> discovered;
    discovered.reserve(max_merges);

    while (!pq.empty() && discovered.size() < max_merges) {
        HeapItem top = pq.top();
        pq.pop();

        auto pr = std::make_pair(top.left, top.right);
        auto fit = pair_freq.find(pr);
        if (fit == pair_freq.end() || fit->second != top.freq || top.freq < min_pair_freq) {
            continue;
        }

        std::string merged_str = sym_bytes[top.left] + sym_bytes[top.right];
        if (merged_str.size() > 28) {
            fit->second = 0;
            continue;
        }

        uint32_t new_sym = static_cast<uint32_t>(sym_bytes.size());
        sym_bytes.push_back(merged_str);
        if (is_valid_utf8(merged_str)) {
            discovered.emplace_back(merged_str, top.freq);
        }

        auto occ_it = pair_occs.find(pr);
        if (occ_it == pair_occs.end()) continue;
        auto occs = std::move(occ_it->second);
        pair_occs.erase(occ_it);
        pair_freq.erase(fit);

        std::unordered_set<std::pair<uint32_t, uint32_t>, PairHash> touched_pairs;

        for (const auto& [wid, idx] : occs) {
            auto& nodes = words[wid];
            if (!nodes[idx].alive || nodes[idx].sym != top.left) continue;
            int32_t r_idx = nodes[idx].next;
            if (r_idx < 0 || !nodes[r_idx].alive || nodes[r_idx].sym != top.right) continue;

            uint64_t wc = w_counts[wid];
            int32_t prev_idx = nodes[idx].prev;
            int32_t next_idx = nodes[r_idx].next;

            if (prev_idx >= 0) {
                auto old_l = std::make_pair(nodes[prev_idx].sym, top.left);
                auto it_l = pair_freq.find(old_l);
                if (it_l != pair_freq.end() && it_l->second >= wc) it_l->second -= wc;
            }
            if (next_idx >= 0) {
                auto old_r = std::make_pair(top.right, nodes[next_idx].sym);
                auto it_r = pair_freq.find(old_r);
                if (it_r != pair_freq.end() && it_r->second >= wc) it_r->second -= wc;
            }

            nodes[idx].sym = new_sym;
            nodes[idx].next = next_idx;
            nodes[r_idx].alive = false;
            if (next_idx >= 0) nodes[next_idx].prev = idx;

            if (prev_idx >= 0) {
                auto new_l = std::make_pair(nodes[prev_idx].sym, new_sym);
                pair_freq[new_l] += wc;
                pair_occs[new_l].emplace_back(wid, prev_idx);
                touched_pairs.insert(new_l);
            }
            if (next_idx >= 0) {
                auto new_r = std::make_pair(new_sym, nodes[next_idx].sym);
                pair_freq[new_r] += wc;
                pair_occs[new_r].emplace_back(wid, idx);
                touched_pairs.insert(new_r);
            }
        }

        for (const auto& tp : touched_pairs) {
            uint64_t nf = pair_freq[tp];
            if (nf >= min_pair_freq) {
                pq.push(HeapItem{nf, tp.first, tp.second});
            }
        }
    }

    return discovered;
}

// Quantize probability + per-token sequence boundary penalty lambda_tok_q8 (1280 = 5.0 bits)
uint16_t prob_to_cost_q8(double count, double total_mass, uint16_t lambda_tok_q8 = 1280) noexcept {
    double p = count / total_mass;
    if (p < 1e-12) p = 1e-12;
    double bits = -std::log2(p);
    double q8 = std::round(bits * 256.0) + static_cast<double>(lambda_tok_q8);
    if (q8 < 256.0) q8 = 256.0;
    if (q8 > 62000.0) q8 = 62000.0;
    return static_cast<uint16_t>(q8);
}

// Shared training core from global CorpusStats + stratified EM sample buffer
Tokenizer train_from_stats_and_sample(
    CorpusStats& st,
    std::string_view em_sample,
    const PrismTrainConfig& cfg
) {
    const uint32_t target_vocab = std::max<uint32_t>(cfg.vocab_size, PRISM_NUM_RESERVED);
    const uint32_t num_threads = (cfg.num_threads == 0)
        ? std::max(1u, std::thread::hardware_concurrency())
        : cfg.num_threads;

    std::vector<TokenEntry> base_vocab(PRISM_NUM_RESERVED);
    for (uint32_t b = 0; b < 256; ++b) {
        base_vocab[b].bytes = std::string(1, static_cast<char>(b));
        base_vocab[b].cost_q8 = 3600;
        base_vocab[b].flags = FLAG_NONE;
    }
    for (uint32_t s = 256; s < PRISM_NUM_RESERVED; ++s) {
        base_vocab[s].bytes.clear();
        base_vocab[s].cost_q8 = 60000;
        base_vocab[s].flags = (s == PRISM_TOK_CAP || s == PRISM_TOK_UPPER) ? FLAG_MORPHISM : FLAG_SPECIAL;
    }
    if (cfg.enable_case_morphism) {
        base_vocab[PRISM_TOK_CAP].cost_q8   = 1800;
        base_vocab[PRISM_TOK_UPPER].cost_q8 = 2100;
    }

    if (em_sample.empty() || target_vocab == PRISM_NUM_RESERVED) {
        Tokenizer tok;
        tok.init_from_vocab(
            std::move(base_vocab),
            cfg.enable_case_morphism != 0,
            cfg.enable_numeric_alignment != 0
        );
        return tok;
    }

    // Augment BPE pool with:
    //  (a) lowercase-folded stems (for case morphisms)
    //  (b) unprefixed stems of leading-space words (" the" -> "the", " The" -> "The") so start-of-line
    //      and bare code tokens like "The", "In", "function", "return" NEVER shatter into single bytes!
    std::unordered_map<std::string, uint64_t> bpe_word_pool = st.piece_counts;
    for (const auto& [piece, cnt] : st.piece_counts) {
        if (piece.size() < 2) continue;

        if (piece[0] == ' ' && piece.size() >= 3 && is_word_byte(static_cast<uint8_t>(piece[1]))) {
            uint64_t bonus = std::max<uint64_t>(1, cnt / 4);
            bpe_word_pool[piece.substr(1)] += bonus;
        }

        if (cfg.enable_case_morphism) {
            bool has_upper = false;
            for (unsigned char c : piece) {
                if (is_ascii_upper(c)) { has_upper = true; break; }
            }
            if (has_upper) {
                std::string folded = piece;
                for (char& c : folded) {
                    if (is_ascii_upper(static_cast<uint8_t>(c))) {
                        c = static_cast<char>(static_cast<uint8_t>(c) | 0x20u);
                    }
                }
                bpe_word_pool[folded] += cnt;
            }
        }
    }

    const uint32_t target_learned = target_vocab - PRISM_NUM_RESERVED;
    const float oversample = std::max(1.25f, cfg.Candidate_oversample);
    const size_t desired_pool = static_cast<size_t>(std::ceil(target_learned * oversample)) + 256;

    std::unordered_map<std::string, std::pair<uint64_t, uint8_t>> cand_map;
    cand_map.reserve(desired_pool * 2);

    // 1. Seed observed multi-byte UTF-8 characters (CJK, Arabic, Cyrillic, Devanagari, Emoji)
    {
        std::vector<std::pair<uint64_t, std::string>> sorted_cps;
        sorted_cps.reserve(st.utf8_cp_counts.size());
        uint64_t min_cp_f = std::max<uint64_t>(2, cfg.min_pair_freq);
        for (const auto& [cp, cnt] : st.utf8_cp_counts) {
            if (cnt >= min_cp_f) sorted_cps.emplace_back(cnt, cp);
        }
        std::sort(sorted_cps.begin(), sorted_cps.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        size_t max_cp_seeds = std::max<size_t>(64, target_learned / 4);
        for (size_t k = 0; k < std::min(sorted_cps.size(), max_cp_seeds); ++k) {
            cand_map.emplace(sorted_cps[k].second, std::make_pair(sorted_cps[k].first, FLAG_NONE));
        }
    }

    // 2. Seed structural indentation, operators, and space-attached punctuation atoms
    static const char* const kStructSeeds[] = {
        "    ", "        ", "            ", "                ",
        "\n    ", "\n        ", "\n            ", "\n\n", "\r\n", "\t\t", "\n\t",
        "0x", "://", "->", "::", "==", "!=", "<=", ">=", "=>", "&&", "||",
        " =", " (", " {", " [", " \"", " '", " #", " +", " -", " *", " /",
        " ==", " !=", " ->", " =>", "self.", "std::", "The", "In", "For", "This"
    };
    for (const char* seed : kStructSeeds) {
        std::string s(seed);
        if (s.size() >= 2) {
            cand_map.emplace(s, std::make_pair<uint64_t, uint8_t>(20, FLAG_NONE));
        }
    }

    // 3. Seed aligned Radix-1000 numeric atoms
    if (cfg.enable_numeric_alignment && target_learned >= 256) {
        if (target_vocab >= 1024) {
            for (int d = 0; d < 100; ++d) {
                char buf[3] = {static_cast<char>('0' + d / 10), static_cast<char>('0' + d % 10), '\0'};
                cand_map[std::string(buf, 2)] = {10, FLAG_NUMERIC};
            }
        }
        if (target_vocab >= 6144) {
            for (int d = 0; d < 1000; ++d) {
                char buf[4] = {
                    static_cast<char>('0' + d / 100),
                    static_cast<char>('0' + (d / 10) % 10),
                    static_cast<char>('0' + d % 10),
                    '\0'
                };
                cand_map[std::string(buf, 3)] = {5, FLAG_NUMERIC};
            }
        }
    }

    // 4. Mine conservative, high-PMI Cross-Boundary Superwords (capped at ~8% of vocab so core subwords & Rényi stay high!)
    if (cfg.enable_superwords && st.total_stream_chunks > 0 && target_learned >= 64) {
        struct SuperCand {
            double score;
            uint64_t freq;
            std::string str;
        };
        std::vector<SuperCand> super_cands;
        const uint64_t min_bg_freq = std::max<uint64_t>(8, cfg.min_pair_freq * 4);
        const double n_total = static_cast<double>(st.total_stream_chunks);

        for (const auto& [bg, cnt] : st.bigram_counts) {
            if (cnt < min_bg_freq) continue;
            uint64_t c1 = st.unigram_by_id[bg.first];
            uint64_t c2 = st.unigram_by_id[bg.second];
            if (c1 == 0 || c2 == 0) continue;

            double pmi = std::log2((static_cast<double>(cnt) * n_total) /
                                   (static_cast<double>(c1) * static_cast<double>(c2)));
            if (pmi < static_cast<double>(cfg.pmi_threshold)) continue;

            const std::string& s1 = st.id_to_piece[bg.first];
            const std::string& s2 = st.id_to_piece[bg.second];
            std::string merged = s1 + s2;
            if (merged.size() < 2 || merged.size() > 20 || !is_valid_utf8(merged)) continue;

            uint8_t back_ch = static_cast<uint8_t>(merged.back());
            if ((back_ch == ',' || back_ch == ';' || back_ch == ':') &&
                is_ascii_alpha(static_cast<uint8_t>(s1.back())) && s2.size() == 1) {
                continue;
            }
            if (back_ch == '.' && s2.size() == 1 && s1 != "self" && s1 != " self" && s1 != "this") {
                continue;
            }

            // Sublinear frequency * PMI prevents boilerplate dominance
            double score = std::pow(static_cast<double>(cnt), 0.75) * pmi;
            super_cands.push_back(SuperCand{score, cnt, std::move(merged)});
        }

        std::sort(super_cands.begin(), super_cands.end(),
                  [](const SuperCand& a, const SuperCand& b) { return a.score > b.score; });

        size_t max_super = std::max<size_t>(16, target_learned / 12);
        for (size_t k = 0; k < std::min(super_cands.size(), max_super); ++k) {
            cand_map[super_cands[k].str] = {super_cands[k].freq, FLAG_SUPERWORD};
        }
    }

    // 5. Mine BPE morphological subwords & stems
    auto bpe_cands = mine_bpe_candidates(
        bpe_word_pool,
        desired_pool,
        std::max<uint32_t>(2, cfg.min_pair_freq)
    );
    for (const auto& [s, f] : bpe_cands) {
        if (s.size() < 2) continue;
        bool all_digits = true;
        for (unsigned char c : s) {
            if (!is_ascii_digit(c)) { all_digits = false; break; }
        }
        uint8_t fl = all_digits ? FLAG_NUMERIC : FLAG_NONE;
        auto it = cand_map.find(s);
        if (it == cand_map.end()) {
            cand_map.emplace(s, std::make_pair(f, fl));
        } else {
            it->second.first = std::max(it->second.first, f);
            it->second.second |= fl;
        }
    }

    // Assemble initial oversampled candidate vocabulary
    std::vector<TokenEntry> cur_vocab = base_vocab;
    cur_vocab.reserve(PRISM_NUM_RESERVED + cand_map.size());

    double init_total_mass = static_cast<double>(std::max<uint64_t>(1, st.total_bytes)) + 1024.0;
    for (uint32_t b = 0; b < 256; ++b) {
        cur_vocab[b].cost_q8 = prob_to_cost_q8(static_cast<double>(st.raw_byte_counts[b]) + 1.0, init_total_mass);
    }

    struct InitCand {
        std::string bytes;
        uint64_t freq;
        uint8_t flags;
    };
    std::vector<InitCand> init_list;
    init_list.reserve(cand_map.size());
    for (auto& [s, pr] : cand_map) {
        if (s.size() >= 2 && is_valid_utf8(s)) {
            init_list.push_back(InitCand{s, pr.first, pr.second});
        }
    }
    std::sort(init_list.begin(), init_list.end(), [](const InitCand& a, const InitCand& b) {
        double ga = std::pow(static_cast<double>(a.freq), 0.85) * static_cast<double>(a.bytes.size() - 1);
        double gb = std::pow(static_cast<double>(b.freq), 0.85) * static_cast<double>(b.bytes.size() - 1);
        if (ga != gb) return ga > gb;
        return a.bytes < b.bytes;
    });

    size_t max_initial_learned = std::max<size_t>(target_learned, desired_pool + 512);
    if (init_list.size() > max_initial_learned) {
        init_list.resize(max_initial_learned);
    }

    for (const auto& ic : init_list) {
        TokenEntry te;
        te.bytes = ic.bytes;
        te.cost_q8 = prob_to_cost_q8(static_cast<double>(ic.freq) + 0.5, init_total_mass);
        te.flags = ic.flags;
        cur_vocab.push_back(std::move(te));
    }

    // 6. Parallel Lattice EM + Rényi-Optimal Sublinear Delta-MDL Pruning
    std::vector<size_t> chunk_offsets;
    compute_canonical_chunks(
        reinterpret_cast<const uint8_t*>(em_sample.data()),
        em_sample.size(),
        chunk_offsets
    );
    const size_t num_chunks = (chunk_offsets.size() > 1) ? (chunk_offsets.size() - 1) : 0;

    Tokenizer work_tok;
    const uint32_t em_rounds = std::max<uint32_t>(2, cfg.em_iterations);

    auto run_parallel_estep = [&](const Tokenizer& tok, std::vector<uint64_t>& global_counts, bool subword_dropout) {
        const uint32_t vsize = tok.vocab_size();
        global_counts.assign(vsize, 0);
        if (num_chunks == 0) return;

        auto chunk_max_override = [&](size_t c) -> uint32_t {
            if (!subword_dropout) return 0u;
            if ((c % 10) == 9) return 4u;
            if ((c % 5) == 4)  return 6u;
            return 0u;
        };

        uint32_t threads = std::min<uint32_t>(num_threads, static_cast<uint32_t>(num_chunks));
        const uint8_t* ptr = reinterpret_cast<const uint8_t*>(em_sample.data());
        if (threads <= 1) {
            for (size_t c = 0; c < num_chunks; ++c) {
                tok.accumulate_counts_chunk(
                    ptr + chunk_offsets[c],
                    chunk_offsets[c + 1] - chunk_offsets[c],
                    global_counts.data(),
                    chunk_max_override(c)
                );
            }
            return;
        }

        std::vector<std::vector<uint64_t>> local_counts(threads, std::vector<uint64_t>(vsize, 0));
        auto worker = [&](uint32_t tid) {
            size_t c_start = (num_chunks * tid) / threads;
            size_t c_end   = (num_chunks * (tid + 1)) / threads;
            uint64_t* lc = local_counts[tid].data();
            for (size_t c = c_start; c < c_end; ++c) {
                tok.accumulate_counts_chunk(
                    ptr + chunk_offsets[c],
                    chunk_offsets[c + 1] - chunk_offsets[c],
                    lc,
                    chunk_max_override(c)
                );
            }
        };

        std::vector<std::thread> pool;
        pool.reserve(threads - 1);
        for (uint32_t t = 1; t < threads; ++t) pool.emplace_back(worker, t);
        worker(0);
        for (auto& th : pool) th.join();

        for (uint32_t t = 0; t < threads; ++t) {
            for (uint32_t id = 0; id < vsize; ++id) {
                global_counts[id] += local_counts[t][id];
            }
        }
    };

    auto update_mstep_costs = [&](std::vector<TokenEntry>& vocab, const std::vector<uint64_t>& counts) {
        double total_mass = 0.0;
        for (uint32_t id = 0; id < static_cast<uint32_t>(vocab.size()); ++id) {
            if (vocab[id].flags & FLAG_SPECIAL) continue;
            double prior = (id < 256) ? (0.5 + 0.01 * static_cast<double>(st.raw_byte_counts[id] > 0)) : 0.25;
            total_mass += static_cast<double>(counts[id]) + prior;
        }
        if (total_mass < 1.0) total_mass = 1.0;

        for (uint32_t id = 0; id < static_cast<uint32_t>(vocab.size()); ++id) {
            if (vocab[id].flags & FLAG_SPECIAL) {
                vocab[id].cost_q8 = 60000;
                continue;
            }
            if (vocab[id].flags & FLAG_MORPHISM) {
                if (!cfg.enable_case_morphism) {
                    vocab[id].cost_q8 = 60000;
                } else {
                    double eff = std::max<double>(static_cast<double>(counts[id]), total_mass * 0.002);
                    vocab[id].cost_q8 = prob_to_cost_q8(eff, total_mass);
                }
                continue;
            }
            double prior = (id < 256)
                ? (1.0 + 0.05 * std::log2(1.0 + static_cast<double>(st.raw_byte_counts[id])))
                : ((vocab[id].flags & FLAG_NUMERIC) ? 0.5 : 0.2);
            vocab[id].cost_q8 = prob_to_cost_q8(static_cast<double>(counts[id]) + prior, total_mass);
        }
    };

    std::vector<uint64_t> counts;
    std::vector<uint64_t> reg_counts;
    for (uint32_t r = 0; r < em_rounds; ++r) {
        work_tok.init_from_vocab(
            std::move(cur_vocab),
            cfg.enable_case_morphism != 0,
            cfg.enable_numeric_alignment != 0
        );

        run_parallel_estep(work_tok, counts, false);

        const uint32_t cur_size = work_tok.vocab_size();
        cur_vocab.resize(cur_size);
        for (uint32_t id = 0; id < cur_size; ++id) {
            cur_vocab[id] = work_tok.token(id);
        }
        update_mstep_costs(cur_vocab, counts);

        if (cur_size <= target_vocab) {
            break;
        }

        run_parallel_estep(work_tok, reg_counts, true);

        work_tok.init_from_vocab(
            cur_vocab,
            cfg.enable_case_morphism != 0,
            cfg.enable_numeric_alignment != 0
        );

        uint32_t rounds_left = em_rounds - r;
        uint32_t next_size = target_vocab;
        if (rounds_left > 1) {
            double frac = static_cast<double>(rounds_left - 1) / static_cast<double>(rounds_left);
            uint32_t excess = cur_size - target_vocab;
            next_size = target_vocab + static_cast<uint32_t>(std::round(excess * frac * 0.65));
            if (next_size >= cur_size) next_size = cur_size - 1;
            if (next_size < target_vocab) next_size = target_vocab;
        }

        uint32_t num_cand = cur_size - PRISM_NUM_RESERVED;
        std::vector<double> mdl_gain(num_cand, 0.0);

        uint32_t p_threads = std::min<uint32_t>(num_threads, std::max(1u, num_cand / 64));
        auto prune_worker = [&](uint32_t tid) {
            uint32_t s_idx = (num_cand * tid) / p_threads;
            uint32_t e_idx = (num_cand * (tid + 1)) / p_threads;
            for (uint32_t k = s_idx; k < e_idx; ++k) {
                uint32_t id = PRISM_NUM_RESERVED + k;
                const auto& te = work_tok.token(id);
                double eff_c = 0.70 * static_cast<double>(counts[id]) + 0.30 * static_cast<double>(reg_counts[id]);
                uint64_t alt = work_tok.min_cost_excluding(te.bytes, id);
                double delta = (alt > te.cost_q8) ? static_cast<double>(alt - te.cost_q8) : 0.0;

                // Rényi-optimal sublinear count weighting (exponent 0.80) balances mid-frequency subwords
                // against hyper-peaked boilerplate phrases!
                double score = (eff_c > 0.0) ? (std::pow(eff_c, 0.80) * delta) : 0.0;

                if ((te.flags & FLAG_NUMERIC) && te.bytes.size() <= 3 && target_vocab >= 6144) {
                    score += 256.0;
                } else if ((te.flags & FLAG_NUMERIC) && te.bytes.size() == 2 && target_vocab >= 2048) {
                    score += 256.0;
                }
                if (is_single_multibyte_codepoint(te.bytes)) {
                    auto cp_it = st.utf8_cp_counts.find(te.bytes);
                    if (cp_it != st.utf8_cp_counts.end()) {
                        score += std::pow(static_cast<double>(cp_it->second), 0.75) * 192.0;
                    }
                }
                mdl_gain[k] = score;
            }
        };

        if (p_threads <= 1) {
            prune_worker(0);
        } else {
            std::vector<std::thread> pool;
            pool.reserve(p_threads - 1);
            for (uint32_t t = 1; t < p_threads; ++t) pool.emplace_back(prune_worker, t);
            prune_worker(0);
            for (auto& th : pool) th.join();
        }

        std::vector<uint32_t> order(num_cand);
        std::iota(order.begin(), order.end(), 0u);
        uint32_t keep_learned = next_size - PRISM_NUM_RESERVED;
        std::partial_sort(
            order.begin(),
            order.begin() + std::min<uint32_t>(keep_learned, num_cand),
            order.end(),
            [&](uint32_t a, uint32_t b) {
                if (mdl_gain[a] != mdl_gain[b]) return mdl_gain[a] > mdl_gain[b];
                return cur_vocab[PRISM_NUM_RESERVED + a].bytes < cur_vocab[PRISM_NUM_RESERVED + b].bytes;
            }
        );

        order.resize(std::min<uint32_t>(keep_learned, num_cand));
        std::vector<TokenEntry> pruned_vocab;
        pruned_vocab.reserve(PRISM_NUM_RESERVED + order.size());
        for (uint32_t b = 0; b < PRISM_NUM_RESERVED; ++b) {
            pruned_vocab.push_back(std::move(cur_vocab[b]));
        }
        for (uint32_t idx : order) {
            pruned_vocab.push_back(std::move(cur_vocab[PRISM_NUM_RESERVED + idx]));
        }
        cur_vocab = std::move(pruned_vocab);
    }

    // Final unbiased E-step + M-step calibration on the exact target_vocab
    work_tok.init_from_vocab(
        std::move(cur_vocab),
        cfg.enable_case_morphism != 0,
        cfg.enable_numeric_alignment != 0
    );
    run_parallel_estep(work_tok, counts, false);
    cur_vocab.resize(work_tok.vocab_size());
    for (uint32_t id = 0; id < work_tok.vocab_size(); ++id) {
        cur_vocab[id] = work_tok.token(id);
    }
    update_mstep_costs(cur_vocab, counts);

    work_tok.init_from_vocab(
        std::move(cur_vocab),
        cfg.enable_case_morphism != 0,
        cfg.enable_numeric_alignment != 0
    );
    return work_tok;
}

} // namespace

Tokenizer Tokenizer::train(std::string_view corpus, const PrismTrainConfig& cfg) {
    CorpusStats st;
    st.piece_counts.reserve(65536);
    st.piece_to_seq_id.reserve(65536);
    st.utf8_cp_counts.reserve(4096);

    accumulate_corpus_stats(
        reinterpret_cast<const uint8_t*>(corpus.data()),
        corpus.size(),
        cfg.enable_numeric_alignment != 0,
        st,
        cfg.enable_superwords != 0
    );

    // Build stratified EM sample up to 32 MB if corpus is larger
    std::string sampled_buf;
    std::string_view em_view = corpus;
    constexpr size_t MAX_EM_SAMPLE = 32 * 1024 * 1024;
    if (corpus.size() > MAX_EM_SAMPLE) {
        constexpr size_t SLICES = 32;
        size_t slice_len = MAX_EM_SAMPLE / SLICES;
        sampled_buf.reserve(MAX_EM_SAMPLE + 1024);
        for (size_t s = 0; s < SLICES; ++s) {
            size_t off = (corpus.size() - slice_len) * s / (SLICES - 1);
            while (off < corpus.size() && (static_cast<uint8_t>(corpus[off]) & 0xC0u) == 0x80u) ++off;
            size_t end = std::min(corpus.size(), off + slice_len);
            while (end < corpus.size() && (static_cast<uint8_t>(corpus[end]) & 0xC0u) == 0x80u) ++end;
            sampled_buf.append(corpus.data() + off, end - off);
            sampled_buf.push_back('\n');
        }
        em_view = sampled_buf;
    }

    return train_from_stats_and_sample(st, em_view, cfg);
}

Tokenizer Tokenizer::train_from_file(const std::string& path, const PrismTrainConfig& cfg) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        throw std::runtime_error("Failed to open training corpus file: " + path);
    }
    const size_t file_size = static_cast<size_t>(in.tellg());
    in.seekg(0, std::ios::beg);

    if (file_size <= 64 * 1024 * 1024) {
        std::string buf(file_size, '\0');
        in.read(buf.data(), static_cast<std::streamsize>(file_size));
        return train(buf, cfg);
    }

    // Streaming pass across entire 1GB+ corpus file in 16 MB blocks!
    CorpusStats st;
    st.piece_counts.reserve(250000);
    st.piece_to_seq_id.reserve(250000);
    st.utf8_cp_counts.reserve(16384);

    constexpr size_t BLOCK_BYTES = 16 * 1024 * 1024;
    constexpr size_t TARGET_EM_BYTES = 48 * 1024 * 1024; // 48 MB stratified EM sample across full 1GB+ file
    const size_t num_blocks = (file_size + BLOCK_BYTES - 1) / BLOCK_BYTES;
    const size_t sample_per_block = std::max<size_t>(65536, TARGET_EM_BYTES / std::max<size_t>(1, num_blocks));

    std::string block_buf;
    block_buf.resize(BLOCK_BYTES);
    std::string em_sample;
    em_sample.reserve(TARGET_EM_BYTES + 1024 * 1024);

    size_t block_idx = 0;
    while (in) {
        in.read(block_buf.data(), static_cast<std::streamsize>(BLOCK_BYTES));
        size_t got = static_cast<size_t>(in.gcount());
        if (got == 0) break;

        // Collect bigrams across first 256 MB (plenty for exact PMI!) and piece/UTF-8 counts across 100% of file!
        bool do_bigrams = (cfg.enable_superwords != 0) && (block_idx < 16);
        accumulate_corpus_stats(
            reinterpret_cast<const uint8_t*>(block_buf.data()),
            got,
            cfg.enable_numeric_alignment != 0,
            st,
            do_bigrams
        );

        // Keep piece_counts map memory-bounded even on 10GB+ corpora
        if (st.piece_counts.size() > 600000) {
            prune_low_freq_pieces(st.piece_counts, 400000);
        }

        // Extract clean UTF-8 slice from every block into the 48 MB stratified EM sample
        size_t take = std::min(got, sample_per_block);
        size_t s_off = (got > take) ? ((block_idx * 9973) % (got - take)) : 0;
        while (s_off < got && (static_cast<uint8_t>(block_buf[s_off]) & 0xC0u) == 0x80u) ++s_off;
        size_t s_end = std::min(got, s_off + take);
        while (s_end > s_off && (static_cast<uint8_t>(block_buf[s_end - 1]) & 0xC0u) == 0x80u) --s_end;
        if (s_end > s_off) {
            em_sample.append(block_buf.data() + s_off, s_end - s_off);
            em_sample.push_back('\n');
        }
        ++block_idx;
    }

    return train_from_stats_and_sample(st, em_sample, cfg);
}

} // namespace prism
