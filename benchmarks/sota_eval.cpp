#include "prism.hpp"
#include "prism_c.h"
#include "prism_gpu.hpp"
#include "numeric.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <queue>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

struct PairHash {
    size_t operator()(const std::pair<uint32_t, uint32_t>& p) const noexcept {
        uint64_t v = (static_cast<uint64_t>(p.first) << 32) | static_cast<uint64_t>(p.second);
        v ^= v >> 33;
        v *= 0xff51afd7ed558ccdULL;
        v ^= v >> 33;
        return static_cast<size_t>(v);
    }
};

inline size_t utf8_step(const uint8_t* p, size_t avail) noexcept {
    if (avail == 0) return 0;
    uint8_t b = p[0];
    if (b < 0x80u) return 1;
    if ((b & 0xE0u) == 0xC0u && avail >= 2 && (p[1] & 0xC0u) == 0x80u) return 2;
    if ((b & 0xF0u) == 0xE0u && avail >= 3 && (p[1] & 0xC0u) == 0x80u && (p[2] & 0xC0u) == 0x80u) return 3;
    if ((b & 0xF8u) == 0xF0u && avail >= 4 && (p[1] & 0xC0u) == 0x80u && (p[2] & 0xC0u) == 0x80u && (p[3] & 0xC0u) == 0x80u) return 4;
    return 1;
}

inline bool is_letter_byte(uint8_t b) noexcept {
    return prism::is_ascii_alpha(b) || b >= 0x80u;
}

inline bool is_ws_byte(uint8_t b) noexcept {
    return b == ' ' || b == '\t' || b == '\n' || b == '\r';
}

// GPT-4o / cl100k / Llama-3 style pre-tokenizer:
//   - Contractions: 's, 't, 're, 've, 'm, 'll, 'd
//   - Words: optional non-newline/non-alnum prefix (usually ' ') + letters+
//   - Numbers: LEFT-TO-RIGHT 1..3 digits (\p{N}{1,3})
//   - Punctuation: optional ' ' + non-ws/non-alnum+
//   - Whitespace runs
void split_gpt4_style(std::string_view text, std::vector<std::string_view>& out) {
    out.clear();
    const uint8_t* p = reinterpret_cast<const uint8_t*>(text.data());
    const size_t n = text.size();
    size_t i = 0;

    while (i < n) {
        // 1. Contractions
        if (p[i] == '\'' && i + 1 < n && prism::is_ascii_alpha(p[i + 1])) {
            uint8_t c1 = p[i + 1] | 0x20u;
            if (i + 2 < n && prism::is_ascii_alpha(p[i + 2])) {
                uint8_t c2 = p[i + 2] | 0x20u;
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    if (i + 3 >= n || !prism::is_ascii_alpha(p[i + 3])) {
                        out.emplace_back(text.data() + i, 3);
                        i += 3;
                        continue;
                    }
                }
            }
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                if (i + 2 >= n || !prism::is_ascii_alpha(p[i + 2])) {
                    out.emplace_back(text.data() + i, 2);
                    i += 2;
                    continue;
                }
            }
        }

        // 2. Left-to-right 1..3 digits (\p{N}{1,3})
        if (prism::is_ascii_digit(p[i])) {
            size_t j = i + 1;
            while (j < n && (j - i) < 3 && prism::is_ascii_digit(p[j])) {
                ++j;
            }
            out.emplace_back(text.data() + i, j - i);
            i = j;
            continue;
        }

        // 3. Optional single ' ' + letters+
        if (is_letter_byte(p[i]) || (p[i] == ' ' && i + 1 < n && is_letter_byte(p[i + 1]))) {
            size_t start = i;
            if (p[i] == ' ') ++i;
            while (i < n && is_letter_byte(p[i])) {
                i += utf8_step(p + i, n - i);
            }
            out.emplace_back(text.data() + start, i - start);
            continue;
        }

        // 4. Optional single ' ' + punctuation+
        auto is_punct = [&](uint8_t b) {
            return !is_ws_byte(b) && !is_letter_byte(b) && !prism::is_ascii_digit(b);
        };
        if (is_punct(p[i]) || (p[i] == ' ' && i + 1 < n && is_punct(p[i + 1]))) {
            size_t start = i;
            if (p[i] == ' ') ++i;
            while (i < n && is_punct(p[i])) {
                ++i;
            }
            out.emplace_back(text.data() + start, i - start);
            continue;
        }

        // 5. Whitespace / newline run (stop before ' ' + letter/punct so next word gets leading space!)
        if (is_ws_byte(p[i])) {
            size_t start = i;
            if (p[i] == '\n' || p[i] == '\r') {
                while (i < n && (p[i] == '\n' || p[i] == '\r')) ++i;
            } else {
                ++i;
                while (i < n && (p[i] == ' ' || p[i] == '\t')) {
                    // Leave final space if followed by letter or punct (tiktoken regex ` ?\p{L}+` lookahead behavior)
                    if (p[i] == ' ' && i + 1 < n && (is_letter_byte(p[i + 1]) || is_punct(p[i + 1]))) {
                        break;
                    }
                    ++i;
                }
            }
            out.emplace_back(text.data() + start, i - start);
            continue;
        }

        out.emplace_back(text.data() + i, 1);
        ++i;
    }
}

// Classic GPT-2 / Raw Whitespace Byte-BPE splitter (no digit chunking, only whitespace+word boundaries)
void split_classic_bpe(std::string_view text, std::vector<std::string_view>& out) {
    out.clear();
    const uint8_t* p = reinterpret_cast<const uint8_t*>(text.data());
    const size_t n = text.size();
    size_t i = 0;
    while (i < n) {
        size_t start = i;
        if (p[i] == '\n' || p[i] == '\r') {
            ++i;
        } else if (p[i] == ' ') {
            ++i;
            while (i < n && !is_ws_byte(p[i])) ++i;
        } else if (p[i] == '\t') {
            while (i < n && p[i] == '\t') ++i;
        } else {
            while (i < n && !is_ws_byte(p[i])) ++i;
        }
        out.emplace_back(text.data() + start, i - start);
    }
}

// Exact C++23 Greedy BPE Model (supports both Classic Byte-BPE and GPT-4o Regex-BPE)
class BaselineBPE {
public:
    bool regex_mode = true;
    uint32_t vocab_size = 0;
    std::vector<std::string> vocab;
    std::unordered_map<std::pair<uint32_t, uint32_t>, uint32_t, PairHash> merge_ranks;
    std::unordered_map<std::string_view, uint32_t> exact_piece_map;

    static BaselineBPE train(std::string_view corpus, uint32_t target_vocab, bool use_regex) {
        BaselineBPE model;
        model.regex_mode = use_regex;
        model.vocab_size = std::max<uint32_t>(target_vocab, PRISM_NUM_RESERVED);
        model.vocab.resize(PRISM_NUM_RESERVED);
        for (uint32_t b = 0; b < 256; ++b) {
            model.vocab[b] = std::string(1, static_cast<char>(b));
        }

        std::vector<std::string_view> chunks;
        if (use_regex) split_gpt4_style(corpus, chunks);
        else split_classic_bpe(corpus, chunks);

        std::unordered_map<std::string, uint64_t> word_freqs;
        word_freqs.reserve(65536);
        for (auto sv : chunks) {
            if (sv.size() <= 64) {
                word_freqs[std::string(sv)] += 1;
            } else {
                for (size_t off = 0; off < sv.size(); off += 64) {
                    word_freqs[std::string(sv.substr(off, 64))] += 1;
                }
            }
        }

        struct Node {
            uint32_t sym;
            int32_t prev;
            int32_t next;
            bool alive;
        };

        std::vector<uint64_t> w_counts;
        std::vector<std::vector<Node>> words;
        w_counts.reserve(word_freqs.size());
        words.reserve(word_freqs.size());

        for (const auto& [w, c] : word_freqs) {
            if (w.size() < 2) continue;
            w_counts.push_back(c);
            std::vector<Node> ns(w.size());
            for (size_t k = 0; k < w.size(); ++k) {
                ns[k] = Node{
                    static_cast<uint8_t>(w[k]),
                    static_cast<int32_t>(k) - 1,
                    (k + 1 < w.size()) ? static_cast<int32_t>(k + 1) : -1,
                    true
                };
            }
            words.push_back(std::move(ns));
        }

        std::unordered_map<std::pair<uint32_t, uint32_t>, uint64_t, PairHash> pair_freq;
        std::unordered_map<std::pair<uint32_t, uint32_t>, std::vector<std::pair<uint32_t, int32_t>>, PairHash> pair_occs;
        pair_freq.reserve(words.size() * 2 + 256);
        pair_occs.reserve(words.size() * 2 + 256);

        for (uint32_t wid = 0; wid < static_cast<uint32_t>(words.size()); ++wid) {
            const auto& ns = words[wid];
            uint64_t c = w_counts[wid];
            for (size_t k = 0; k + 1 < ns.size(); ++k) {
                auto pr = std::make_pair(ns[k].sym, ns[k + 1].sym);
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
            if (f >= 2) pq.push(HeapItem{f, pr.first, pr.second});
        }

        model.merge_ranks.reserve(model.vocab_size * 2);

        while (!pq.empty() && model.vocab.size() < model.vocab_size) {
            HeapItem top = pq.top();
            pq.pop();

            auto pr = std::make_pair(top.left, top.right);
            auto fit = pair_freq.find(pr);
            if (fit == pair_freq.end() || fit->second != top.freq || top.freq < 2) continue;

            uint32_t new_id = static_cast<uint32_t>(model.vocab.size());
            model.vocab.push_back(model.vocab[top.left] + model.vocab[top.right]);
            model.merge_ranks[pr] = new_id;

            auto occ_it = pair_occs.find(pr);
            if (occ_it == pair_occs.end()) continue;
            auto occs = std::move(occ_it->second);
            pair_occs.erase(occ_it);
            pair_freq.erase(fit);

            std::unordered_set<std::pair<uint32_t, uint32_t>, PairHash> touched;
            for (const auto& [wid, idx] : occs) {
                auto& ns = words[wid];
                if (!ns[idx].alive || ns[idx].sym != top.left) continue;
                int32_t r = ns[idx].next;
                if (r < 0 || !ns[r].alive || ns[r].sym != top.right) continue;

                uint64_t wc = w_counts[wid];
                int32_t p_idx = ns[idx].prev;
                int32_t n_idx = ns[r].next;

                if (p_idx >= 0) {
                    auto ol = std::make_pair(ns[p_idx].sym, top.left);
                    auto itl = pair_freq.find(ol);
                    if (itl != pair_freq.end() && itl->second >= wc) itl->second -= wc;
                }
                if (n_idx >= 0) {
                    auto orr = std::make_pair(top.right, ns[n_idx].sym);
                    auto itr = pair_freq.find(orr);
                    if (itr != pair_freq.end() && itr->second >= wc) itr->second -= wc;
                }

                ns[idx].sym = new_id;
                ns[idx].next = n_idx;
                ns[r].alive = false;
                if (n_idx >= 0) ns[n_idx].prev = idx;

                if (p_idx >= 0) {
                    auto nl = std::make_pair(ns[p_idx].sym, new_id);
                    pair_freq[nl] += wc;
                    pair_occs[nl].emplace_back(wid, p_idx);
                    touched.insert(nl);
                }
                if (n_idx >= 0) {
                    auto nr = std::make_pair(new_id, ns[n_idx].sym);
                    pair_freq[nr] += wc;
                    pair_occs[nr].emplace_back(wid, idx);
                    touched.insert(nr);
                }
            }

            for (const auto& tp : touched) {
                uint64_t nf = pair_freq[tp];
                if (nf >= 2) pq.push(HeapItem{nf, tp.first, tp.second});
            }
        }

        model.vocab_size = static_cast<uint32_t>(model.vocab.size());
        model.exact_piece_map.reserve(model.vocab_size * 2);
        for (uint32_t id = 0; id < model.vocab_size; ++id) {
            if (!model.vocab[id].empty()) {
                model.exact_piece_map[model.vocab[id]] = id;
            }
        }
        return model;
    }

    void encode_piece(std::string_view piece, std::vector<uint32_t>& out) const {
        if (piece.empty()) return;
        if (piece.size() == 1) {
            out.push_back(static_cast<uint8_t>(piece[0]));
            return;
        }
        auto eit = exact_piece_map.find(piece);
        if (eit != exact_piece_map.end()) {
            // Fast path only valid if piece was formed by exact BPE sequence — wait: in BPE a rare
            // multi-merge path could differ only in pathological cases, so run exact priority merge!
        }

        std::vector<uint32_t> syms(piece.size());
        for (size_t i = 0; i < piece.size(); ++i) {
            syms[i] = static_cast<uint8_t>(piece[i]);
        }

        while (syms.size() >= 2) {
            uint32_t best_rank = UINT32_MAX;
            size_t best_pos = 0;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                auto it = merge_ranks.find({syms[i], syms[i + 1]});
                if (it != merge_ranks.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_pos = i;
                }
            }
            if (best_rank == UINT32_MAX) break;

            syms[best_pos] = best_rank;
            syms.erase(syms.begin() + static_cast<ptrdiff_t>(best_pos + 1));
        }

        out.insert(out.end(), syms.begin(), syms.end());
    }

    std::vector<uint32_t> encode(std::string_view text) const {
        std::vector<std::string_view> chunks;
        if (regex_mode) split_gpt4_style(text, chunks);
        else split_classic_bpe(text, chunks);

        std::vector<uint32_t> out;
        out.reserve(text.size() / 3 + 16);
        std::unordered_map<std::string_view, std::vector<uint32_t>> memo;
        memo.reserve(8192);

        for (auto sv : chunks) {
            if (sv.size() <= 32) {
                auto it = memo.find(sv);
                if (it != memo.end()) {
                    out.insert(out.end(), it->second.begin(), it->second.end());
                    continue;
                }
                std::vector<uint32_t> tmp;
                encode_piece(sv, tmp);
                out.insert(out.end(), tmp.begin(), tmp.end());
                if (memo.size() < 32768) {
                    memo.emplace(sv, std::move(tmp));
                }
            } else {
                for (size_t off = 0; off < sv.size(); off += 64) {
                    encode_piece(sv.substr(off, 64), out);
                }
            }
        }
        return out;
    }
};

struct EvalMetrics {
    double bpt_prose     = 0.0;
    double bpt_code      = 0.0;
    double bpt_math_num  = 0.0;
    double bpt_multiling = 0.0;
    double bpt_case_ood  = 0.0;
    double bpt_overall   = 0.0;
    double renyi_eff     = 0.0; // alpha = 2.5
    double active_pct    = 0.0; // % of learned tokens active on held-out test corpus
    double stem_share_pct = 0.0; // % of TitleCase/ALLCAPS words sharing exact lowercase stem token ID
    double int_align_pct = 0.0; // % of (X, k*1000+X) sharing trailing place-value token ID
    double dec_align_pct = 0.0; // % of (a.bcdX, e.bcdYZ) sharing leading fractional token ID
    double cpu1_mbs      = 0.0;
    double cpumt_mbs     = 0.0;
    double gpu_vram_enc_mbs = 0.0;
    double gpu_vram_dec_mbs = 0.0;
};

double compute_renyi_efficiency(const std::vector<uint32_t>& ids, uint32_t vocab_size, double& out_active_learned_pct) {
    if (ids.empty() || vocab_size <= PRISM_NUM_RESERVED) {
        out_active_learned_pct = 0.0;
        return 0.0;
    }
    std::vector<uint64_t> counts(vocab_size, 0);
    for (uint32_t id : ids) {
        if (id < vocab_size) counts[id] += 1;
    }

    uint32_t active_total = 0;
    uint32_t active_learned = 0;
    const double n = static_cast<double>(ids.size());
    constexpr double alpha = 2.5;
    double sum_p_alpha = 0.0;

    for (uint32_t id = 0; id < vocab_size; ++id) {
        if (counts[id] > 0) {
            ++active_total;
            if (id >= PRISM_NUM_RESERVED) ++active_learned;
            double p = static_cast<double>(counts[id]) / n;
            sum_p_alpha += std::pow(p, alpha);
        }
    }

    uint32_t total_learned = vocab_size - PRISM_NUM_RESERVED;
    out_active_learned_pct = 100.0 * static_cast<double>(active_learned) / static_cast<double>(total_learned);
    if (active_total <= 1) return 0.0;
    double h_alpha = (1.0 / (1.0 - alpha)) * std::log2(sum_p_alpha);
    return h_alpha / std::log2(static_cast<double>(vocab_size));
}

std::string read_file(const std::string& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "Missing benchmark file: %s\n", p.c_str());
        std::exit(1);
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 8) {
        std::fprintf(stderr,
            "Usage: sota_eval <train_file> <test_prose> <test_code> <test_math> <test_multi> <test_case_ood> <vocab_size> [json_out]\n");
        return 1;
    }

    std::string train_data = read_file(argv[1]);
    std::string t_prose    = read_file(argv[2]);
    std::string t_code     = read_file(argv[3]);
    std::string t_math     = read_file(argv[4]);
    std::string t_multi    = read_file(argv[5]);
    std::string t_case     = read_file(argv[6]);
    uint32_t vocab_size    = static_cast<uint32_t>(std::stoul(argv[7]));
    std::string json_path  = (argc >= 9) ? argv[8] : "";

    std::string all_test = t_prose + "\n" + t_code + "\n" + t_math + "\n" + t_multi + "\n" + t_case;

    // Extract 200 multi-character lowercase words from train_data to test stem sharing under TitleCase & ALLCAPS
    std::vector<std::string> probe_words;
    {
        std::unordered_map<std::string, int> wcnt;
        size_t i = 0;
        while (i < train_data.size()) {
            if (train_data[i] == ' ' && i + 1 < train_data.size() && prism::is_ascii_lower(static_cast<uint8_t>(train_data[i + 1]))) {
                size_t j = i + 1;
                while (j < train_data.size() && prism::is_ascii_lower(static_cast<uint8_t>(train_data[j]))) ++j;
                if (j - (i + 1) >= 5 && j - (i + 1) <= 14) {
                    wcnt[train_data.substr(i, j - i)] += 1;
                }
                i = j;
            } else {
                ++i;
            }
        }
        std::vector<std::pair<int, std::string>> sorted_w;
        for (auto& [w, c] : wcnt) {
            if (c >= 4 && c <= 120) sorted_w.emplace_back(c, w);
        }
        std::sort(sorted_w.begin(), sorted_w.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        for (size_t k = 0; k < std::min<size_t>(200, sorted_w.size()); ++k) {
            probe_words.push_back(sorted_w[k].second);
        }
    }

    auto eval_generic = [&](auto&& encode_fn, uint32_t actual_vsize) -> EvalMetrics {
        EvalMetrics m{};
        auto bpt = [&](const std::string& s) {
            auto ids = encode_fn(s);
            return ids.empty() ? 0.0 : static_cast<double>(s.size()) / static_cast<double>(ids.size());
        };
        m.bpt_prose     = bpt(t_prose);
        m.bpt_code      = bpt(t_code);
        m.bpt_math_num  = bpt(t_math);
        m.bpt_multiling = bpt(t_multi);
        m.bpt_case_ood  = bpt(t_case);

        auto all_ids = encode_fn(all_test);
        m.bpt_overall = all_ids.empty() ? 0.0 : static_cast<double>(all_test.size()) / static_cast<double>(all_ids.size());
        m.renyi_eff   = compute_renyi_efficiency(all_ids, actual_vsize, m.active_pct);

        // Semantic stem sharing test across TitleCase and UPPERCASE variants
        int stem_hits = 0, stem_total = 0;
        for (const auto& lw : probe_words) {
            auto base_ids = encode_fn(lw);
            if (base_ids.size() != 1) continue; // Only test words that earned a single stem token
            uint32_t stem_id = base_ids[0];

            std::string title_w = lw;
            title_w[1] = static_cast<char>(static_cast<uint8_t>(title_w[1]) & ~0x20u);

            std::string upper_w = lw;
            for (size_t k = 1; k < upper_w.size(); ++k) {
                upper_w[k] = static_cast<char>(static_cast<uint8_t>(upper_w[k]) & ~0x20u);
            }

            auto t_ids = encode_fn(title_w);
            auto u_ids = encode_fn(upper_w);
            if (std::find(t_ids.begin(), t_ids.end(), stem_id) != t_ids.end()) ++stem_hits;
            if (std::find(u_ids.begin(), u_ids.end(), stem_id) != u_ids.end()) ++stem_hits;
            stem_total += 2;
        }
        m.stem_share_pct = (stem_total > 0) ? (100.0 * stem_hits / stem_total) : 0.0;

        // Integer right-aligned place-value invariance test: " 482" vs "19482" vs "7053482"
        int int_hits = 0;
        for (int k = 0; k < 200; ++k) {
            int low = 100 + ((k * 73 + 19) % 900); // 3-digit low group 100..999
            int hi1 = 1 + (k % 99);                // 1..2 digit high prefix
            int hi2 = 1000 + ((k * 37) % 89000);   // 4..5 digit high prefix

            std::string s0 = " " + std::to_string(low);
            std::string s1 = std::to_string(hi1) + std::to_string(low);
            std::string s2 = " " + std::to_string(hi2) + std::to_string(low);

            auto i0 = encode_fn(s0);
            auto i1 = encode_fn(s1);
            auto i2 = encode_fn(s2);
            if (!i0.empty() && !i1.empty() && !i2.empty() &&
                i0.back() == i1.back() && i1.back() == i2.back()) {
                ++int_hits;
            }
        }
        m.int_align_pct = 100.0 * int_hits / 200.0;

        // Decimal fraction tenths-thousandths invariance test: "3.142" vs "128.142857"
        int dec_hits = 0;
        for (int k = 0; k < 200; ++k) {
            int frac_hi = 100 + ((k * 97 + 13) % 900);
            std::string d1 = std::to_string(k % 9 + 1) + "." + std::to_string(frac_hi) + std::to_string(k % 9);
            std::string d2 = std::to_string(100 + k) + "." + std::to_string(frac_hi) + "75";

            auto a1 = encode_fn(d1);
            auto a2 = encode_fn(d2);
            // Find '.' token or token immediately following integer+dot
            uint32_t dot_id = static_cast<uint8_t>('.');
            auto p1 = std::find(a1.begin(), a1.end(), dot_id);
            auto p2 = std::find(a2.begin(), a2.end(), dot_id);
            if (p1 != a1.end() && (p1 + 1) != a1.end() &&
                p2 != a2.end() && (p2 + 1) != a2.end() &&
                *(p1 + 1) == *(p2 + 1)) {
                ++dec_hits;
            }
        }
        m.dec_align_pct = 100.0 * dec_hits / 200.0;

        return m;
    };

    // Build larger throughput benchmark buffer (~8 MB)
    std::string speed_buf;
    while (speed_buf.size() < 8 * 1024 * 1024) {
        speed_buf += all_test;
        speed_buf.push_back('\n');
    }
    const double speed_mb = static_cast<double>(speed_buf.size()) / (1024.0 * 1024.0);

    // 1. Classic Byte-BPE
    auto bpe_raw = BaselineBPE::train(train_data, vocab_size, false);
    EvalMetrics m_raw = eval_generic([&](const std::string& s) { return bpe_raw.encode(s); }, bpe_raw.vocab_size);
    {
        auto t0 = std::chrono::steady_clock::now();
        auto sink = bpe_raw.encode(speed_buf);
        (void)sink;
        auto t1 = std::chrono::steady_clock::now();
        m_raw.cpu1_mbs = speed_mb / std::chrono::duration<double>(t1 - t0).count();
    }

    // 2. GPT-4o / Llama-3 style Regex-BPE
    auto bpe_rgx = BaselineBPE::train(train_data, vocab_size, true);
    EvalMetrics m_rgx = eval_generic([&](const std::string& s) { return bpe_rgx.encode(s); }, bpe_rgx.vocab_size);
    {
        auto t0 = std::chrono::steady_clock::now();
        auto sink = bpe_rgx.encode(speed_buf);
        (void)sink;
        auto t1 = std::chrono::steady_clock::now();
        m_rgx.cpu1_mbs = speed_mb / std::chrono::duration<double>(t1 - t0).count();
    }

    // 3. SentencePiece-style Unigram Viterbi LM (ablation: no morphisms, no superwords, no numeric alignment)
    PrismTrainConfig u_cfg;
    prism_default_train_config(&u_cfg);
    u_cfg.vocab_size               = vocab_size;
    u_cfg.enable_case_morphism     = 0;
    u_cfg.enable_numeric_alignment = 0;
    u_cfg.enable_superwords        = 0;
    auto unigram_tok = prism::Tokenizer::train(train_data, u_cfg);
    EvalMetrics m_uni = eval_generic([&](const std::string& s) { return unigram_tok.encode(s, 1); }, unigram_tok.vocab_size());
    {
        std::vector<uint32_t> tmp(speed_buf.size());
        unigram_tok.encode_into(reinterpret_cast<const uint8_t*>(speed_buf.data()), speed_buf.size(), tmp.data(), tmp.size(), 1);
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 3; ++r) {
            unigram_tok.encode_into(reinterpret_cast<const uint8_t*>(speed_buf.data()), speed_buf.size(), tmp.data(), tmp.size(), 1);
        }
        auto t1 = std::chrono::steady_clock::now();
        m_uni.cpu1_mbs = (speed_mb * 3) / std::chrono::duration<double>(t1 - t0).count();
    }

    // 4. Full PRISM SOTA Tokenizer (CPU Zen 5 AVX-512 + GPU RTX 5070 Ti Blackwell SM 12.0)
    PrismTrainConfig p_cfg;
    prism_default_train_config(&p_cfg);
    p_cfg.vocab_size = vocab_size;
    auto prism_tok = prism::Tokenizer::train(train_data, p_cfg);
    EvalMetrics m_prism = eval_generic([&](const std::string& s) { return prism_tok.encode(s, 1); }, prism_tok.vocab_size());
    {
        std::vector<uint32_t> tmp(speed_buf.size());
        prism_tok.encode_into(reinterpret_cast<const uint8_t*>(speed_buf.data()), speed_buf.size(), tmp.data(), tmp.size(), 1);
        auto t0 = std::chrono::steady_clock::now();
        size_t n_tok = 0;
        for (int r = 0; r < 3; ++r) {
            n_tok = prism_tok.encode_into(reinterpret_cast<const uint8_t*>(speed_buf.data()), speed_buf.size(), tmp.data(), tmp.size(), 1);
        }
        auto t1 = std::chrono::steady_clock::now();
        m_prism.cpu1_mbs = (speed_mb * 3) / std::chrono::duration<double>(t1 - t0).count();

        prism_tok.encode_into(reinterpret_cast<const uint8_t*>(speed_buf.data()), speed_buf.size(), tmp.data(), tmp.size(), 0);
        t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 8; ++r) {
            n_tok = prism_tok.encode_into(reinterpret_cast<const uint8_t*>(speed_buf.data()), speed_buf.size(), tmp.data(), tmp.size(), 0);
        }
        t1 = std::chrono::steady_clock::now();
        m_prism.cpumt_mbs = (speed_mb * 8) / std::chrono::duration<double>(t1 - t0).count();
        tmp.resize(n_tok);

        // Verify 100% roundtrip on entire 8 MB benchmark payload
        std::string round = prism_tok.decode(tmp.data(), tmp.size());
        if (round != speed_buf) {
            std::fprintf(stderr, "FATAL: PRISM 8MB roundtrip mismatch!\n");
            return 2;
        }

        // GPU Blackwell benchmark on larger 32 MB buffer so all 70 SMs saturate cleanly!
        auto ginfo = prism::query_gpu_device();
        if (ginfo.available) {
            std::string gpu_buf = speed_buf + speed_buf + speed_buf + speed_buf; // ~32 MB
            const double gpu_mb = static_cast<double>(gpu_buf.size()) / (1024.0 * 1024.0);

            prism_tok.save("/tmp/_prism_bench_tmp.prsm");
            PrismTokenizer* c_tok = prism_load("/tmp/_prism_bench_tmp.prsm");
            PrismGpuContext* c_gpu = prism_gpu_create(c_tok);

            double enc_ms = 0.0;
            size_t g_toks = prism_gpu_benchmark_vram_encode(
                c_gpu,
                reinterpret_cast<const uint8_t*>(gpu_buf.data()),
                gpu_buf.size(),
                15,
                &enc_ms
            );

            std::vector<uint32_t> g_ids(gpu_buf.size());
            double dummy_ms = 0.0;
            prism_gpu_encode(c_gpu, reinterpret_cast<const uint8_t*>(gpu_buf.data()), gpu_buf.size(),
                             g_ids.data(), g_ids.size(), &dummy_ms);
            g_ids.resize(g_toks);

            double dec_ms = 0.0;
            prism_gpu_benchmark_vram_decode(
                c_gpu,
                g_ids.data(),
                g_ids.size(),
                20,
                &dec_ms
            );

            m_prism.gpu_vram_enc_mbs = gpu_mb / (enc_ms / 1000.0);
            m_prism.gpu_vram_dec_mbs = gpu_mb / (dec_ms / 1000.0);

            prism_gpu_free(c_gpu);
            prism_free(c_tok);
            std::remove("/tmp/_prism_bench_tmp.prsm");
        }
    }

    auto print_row = [](const char* name, const EvalMetrics& m) {
        std::printf("%-14s | %6.3f | %6.3f | %6.3f | %6.3f | %6.3f | %6.3f | %5.3f | %5.1f%% | %5.1f%% | %5.1f%% | %5.1f%% | %7.1f | %7.1f | %8.1f | %8.1f\n",
                    name,
                    m.bpt_overall, m.bpt_prose, m.bpt_code, m.bpt_math_num, m.bpt_multiling, m.bpt_case_ood,
                    m.renyi_eff, m.active_pct, m.stem_share_pct, m.int_align_pct, m.dec_align_pct,
                    m.cpu1_mbs, m.cpumt_mbs, m.gpu_vram_enc_mbs, m.gpu_vram_dec_mbs);
    };

    std::printf("\n==================== HELD-OUT SOTA BENCHMARK (Vocab Size V = %u) ====================\n", vocab_size);
    std::printf("Model          |  All   | Prose  |  Code  |  Math  | Multi  |CaseOOD | Renyi |Active%% | Stem%%  | IntAl%% | DecAl%% | CPU-1T  | CPU-12T | GPU-Enc  | GPU-Dec\n");
    std::printf("---------------+--------+--------+--------+--------+--------+--------+-------+--------+--------+--------+--------+---------+---------+----------+----------\n");
    print_row("Byte-BPE", m_raw);
    print_row("Regex-BPE(o2k)", m_rgx);
    print_row("Unigram-LM", m_uni);
    print_row("PRISM (Ours)", m_prism);
    std::printf("-----------------------------------------------------------------------------------------------------------------------------------------------------------\n");

    if (!json_path.empty()) {
        std::ofstream jout(json_path);
        auto dump_m = [&](const char* key, const EvalMetrics& m, bool comma) {
            jout << "    \"" << key << "\": {"
                 << "\"bpt_overall\": " << m.bpt_overall << ", "
                 << "\"bpt_prose\": " << m.bpt_prose << ", "
                 << "\"bpt_code\": " << m.bpt_code << ", "
                 << "\"bpt_math\": " << m.bpt_math_num << ", "
                 << "\"bpt_multi\": " << m.bpt_multiling << ", "
                 << "\"bpt_case_ood\": " << m.bpt_case_ood << ", "
                 << "\"renyi_eff\": " << m.renyi_eff << ", "
                 << "\"active_pct\": " << m.active_pct << ", "
                 << "\"stem_share_pct\": " << m.stem_share_pct << ", "
                 << "\"int_align_pct\": " << m.int_align_pct << ", "
                 << "\"dec_align_pct\": " << m.dec_align_pct << ", "
                 << "\"cpu1_mbs\": " << m.cpu1_mbs << ", "
                 << "\"cpumt_mbs\": " << m.cpumt_mbs << ", "
                 << "\"gpu_vram_enc_mbs\": " << m.gpu_vram_enc_mbs << ", "
                 << "\"gpu_vram_dec_mbs\": " << m.gpu_vram_dec_mbs
                 << "}" << (comma ? "," : "") << "\n";
        };
        jout << "{\n  \"vocab_size\": " << vocab_size << ",\n  \"models\": {\n";
        dump_m("Byte-BPE", m_raw, true);
        dump_m("Regex-BPE", m_rgx, true);
        dump_m("Unigram-LM", m_uni, true);
        dump_m("PRISM", m_prism, false);
        jout << "  }\n}\n";
    }

    return 0;
}
