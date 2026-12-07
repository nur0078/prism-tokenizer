#pragma once

#include "prism.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace prism {

// Ultra-fast L2-resident 2-Byte Jump Table + Unique-Tail-Compressed Flat Radix Trie.
// Designed for zero-allocation forward Viterbi DP walks at >100 MB/s per core.
class FlatRadixTrie {
public:
    static constexpr uint32_t INVALID_ID = 0xFFFFFFFFu;
    static constexpr uint16_t TAIL_FLAG  = 0x8000u;

    struct alignas(16) Node {
        uint32_t tok_id     = INVALID_ID; // Valid token ID ending at this node, or INVALID_ID
        uint32_t first_edge = 0;          // Offset into edge_bytes_/edge_targets_ OR tail_entries_
        uint16_t cost_q8    = 0;          // Cached Q8 log-cost of tok_id
        uint16_t child_info = 0;          // Count of children, or (TAIL_FLAG | 1) if unique compressed tail
        uint32_t pad        = 0;
    };

    struct TailEntry {
        uint32_t pool_off;
        uint32_t leaf_id;
        uint16_t tail_len;
        uint16_t leaf_cost_q8;
    };

    std::array<uint16_t, 256>   cost_1{};
    std::array<uint32_t, 65536> jump_2{}; // 0 = no >=2-byte token starts with (b0<<8)|b1; else index into nodes_

    std::vector<Node>      nodes_;
    std::vector<uint8_t>   edge_bytes_;
    std::vector<uint32_t>  edge_targets_;
    std::vector<TailEntry> tails_;
    std::vector<uint8_t>   tail_pool_;

    // Fast exact piece lookup hash table (for trainer/inspector)
    std::unordered_map<std::string_view, uint32_t> exact_map_;

    void build(const std::vector<TokenEntry>& vocab) {
        cost_1.fill(60000);
        jump_2.fill(0);
        nodes_.clear();
        edge_bytes_.clear();
        edge_targets_.clear();
        tails_.clear();
        tail_pool_.clear();
        exact_map_.clear();
        exact_map_.reserve(vocab.size() * 2);

        // Temporary pointer/vector trie for clean construction before flattening + tail compression
        struct BuildNode {
            uint32_t tok_id = INVALID_ID;
            uint16_t cost_q8 = 0;
            uint32_t subtree_tokens = 0; // total tokens strictly below this node
            uint32_t unique_leaf_id = INVALID_ID;
            std::vector<std::pair<uint8_t, uint32_t>> children;
        };

        std::vector<BuildNode> bnodes;
        bnodes.reserve(vocab.size() * 2 + 1);
        bnodes.push_back(BuildNode{}); // dummy 0 so valid indices >= 1

        std::vector<uint32_t> root2_build(65536, 0);

        for (uint32_t id = 0; id < static_cast<uint32_t>(vocab.size()); ++id) {
            const auto& entry = vocab[id];
            if (entry.flags & (FLAG_SPECIAL | FLAG_MORPHISM)) {
                continue;
            }
            const auto& s = entry.bytes;
            if (s.empty()) continue;
            exact_map_.emplace(std::string_view(s), id);

            if (s.size() == 1) {
                uint8_t b0 = static_cast<uint8_t>(s[0]);
                cost_1[b0] = entry.cost_q8;
                continue;
            }

            uint16_t key2 = (static_cast<uint16_t>(static_cast<uint8_t>(s[0])) << 8) |
                             static_cast<uint16_t>(static_cast<uint8_t>(s[1]));
            uint32_t cur = root2_build[key2];
            if (cur == 0) {
                cur = static_cast<uint32_t>(bnodes.size());
                bnodes.push_back(BuildNode{});
                root2_build[key2] = cur;
            }

            if (s.size() == 2) {
                bnodes[cur].tok_id = id;
                bnodes[cur].cost_q8 = entry.cost_q8;
            } else {
                for (size_t d = 2; d < s.size(); ++d) {
                    bnodes[cur].subtree_tokens++;
                    bnodes[cur].unique_leaf_id = id;
                    uint8_t ch = static_cast<uint8_t>(s[d]);
                    uint32_t next = 0;
                    for (auto& kv : bnodes[cur].children) {
                        if (kv.first == ch) {
                            next = kv.second;
                            break;
                        }
                    }
                    if (next == 0) {
                        next = static_cast<uint32_t>(bnodes.size());
                        bnodes.push_back(BuildNode{});
                        bnodes[cur].children.emplace_back(ch, next);
                    }
                    cur = next;
                }
                bnodes[cur].tok_id = id;
                bnodes[cur].cost_q8 = entry.cost_q8;
            }
        }

        for (auto& bn : bnodes) {
            std::sort(bn.children.begin(), bn.children.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
        }

        // Flatten in BFS/DFS locality order with single-leaf tail compression!
        nodes_.reserve(bnodes.size());
        nodes_.push_back(Node{}); // dummy index 0

        auto flatten = [&](auto& self, uint32_t b_idx, uint32_t depth) -> uint32_t {
            const auto& bn = bnodes[b_idx];
            uint32_t f_idx = static_cast<uint32_t>(nodes_.size());
            nodes_.push_back(Node{});
            nodes_[f_idx].tok_id = bn.tok_id;
            nodes_[f_idx].cost_q8 = bn.cost_q8;

            if (bn.children.empty()) {
                nodes_[f_idx].child_info = 0;
                nodes_[f_idx].first_edge = 0;
                return f_idx;
            }

            // If there is ONLY ONE token in the entire proper subtree below this node,
            // compress the entire remaining suffix into a single contiguous tail comparison!
            if (bn.subtree_tokens == 1 && bn.unique_leaf_id != INVALID_ID) {
                const auto& leaf_str = vocab[bn.unique_leaf_id].bytes;
                uint16_t tail_len = static_cast<uint16_t>(leaf_str.size() - depth);
                uint32_t pool_off = static_cast<uint32_t>(tail_pool_.size());
                tail_pool_.insert(
                    tail_pool_.end(),
                    reinterpret_cast<const uint8_t*>(leaf_str.data() + depth),
                    reinterpret_cast<const uint8_t*>(leaf_str.data() + leaf_str.size())
                );
                uint32_t tail_idx = static_cast<uint32_t>(tails_.size());
                tails_.push_back(TailEntry{
                    pool_off,
                    bn.unique_leaf_id,
                    tail_len,
                    vocab[bn.unique_leaf_id].cost_q8
                });
                nodes_[f_idx].child_info = TAIL_FLAG;
                nodes_[f_idx].first_edge = tail_idx;
                return f_idx;
            }

            // Reserve contiguous child edge slots right now, then recurse
            uint16_t deg = static_cast<uint16_t>(bn.children.size());
            uint32_t edge_start = static_cast<uint32_t>(edge_bytes_.size());
            edge_bytes_.resize(edge_start + deg);
            edge_targets_.resize(edge_start + deg);

            nodes_[f_idx].child_info = deg;
            nodes_[f_idx].first_edge = edge_start;

            for (uint16_t i = 0; i < deg; ++i) {
                edge_bytes_[edge_start + i] = bn.children[i].first;
            }
            for (uint16_t i = 0; i < deg; ++i) {
                uint32_t child_f = self(self, bn.children[i].second, depth + 1);
                edge_targets_[edge_start + i] = child_f;
            }
            return f_idx;
        };

        for (uint32_t k = 0; k < 65536; ++k) {
            if (root2_build[k] != 0) {
                jump_2[k] = flatten(flatten, root2_build[k], 2);
            }
        }
    }

    // Fast inline byte comparison for compressed tails (handles short 1..16 byte tails with word loads)
    static inline bool tail_equals(const uint8_t* a, const uint8_t* b, uint16_t len) noexcept {
        if (len <= 4) {
            if (len == 1) return a[0] == b[0];
            if (len == 2) {
                uint16_t va, vb;
                std::memcpy(&va, a, 2);
                std::memcpy(&vb, b, 2);
                return va == vb;
            }
            if (len == 3) {
                uint16_t va, vb;
                std::memcpy(&va, a, 2);
                std::memcpy(&vb, b, 2);
                return va == vb && a[2] == b[2];
            }
            uint32_t va, vb;
            std::memcpy(&va, a, 4);
            std::memcpy(&vb, b, 4);
            return va == vb;
        }
        if (len <= 8) {
            uint32_t va1, vb1, va2, vb2;
            std::memcpy(&va1, a, 4);
            std::memcpy(&vb1, b, 4);
            std::memcpy(&va2, a + len - 4, 4);
            std::memcpy(&vb2, b + len - 4, 4);
            return ((va1 ^ vb1) | (va2 ^ vb2)) == 0;
        }
        uint64_t va1, vb1;
        std::memcpy(&va1, a, 8);
        std::memcpy(&vb1, b, 8);
        if (va1 != vb1) return false;
        if (len <= 16) {
            uint64_t va2, vb2;
            std::memcpy(&va2, a + len - 8, 8);
            std::memcpy(&vb2, b + len - 8, 8);
            return va2 == vb2;
        }
        return std::memcmp(a + 8, b + 8, len - 8) == 0;
    }

    // Visit all matching tokens of length >= 2 starting at ptr[0..avail).
    // Calls cb(match_len, tok_id, cost_q8).
    template <typename Callback>
    inline void for_each_match_ge2(const uint8_t* ptr, size_t avail, Callback&& cb) const noexcept {
        if (avail < 2) return;
        uint16_t key2 = (static_cast<uint16_t>(ptr[0]) << 8) | static_cast<uint16_t>(ptr[1]);
        uint32_t cur = jump_2[key2];
        if (cur == 0) return;

        size_t len = 2;
        while (true) {
            const Node& node = nodes_[cur];
            if (node.tok_id != INVALID_ID) {
                cb(len, node.tok_id, node.cost_q8);
            }
            uint16_t ci = node.child_info;
            if (ci == 0) return;
            if (ci == TAIL_FLAG) {
                const TailEntry& te = tails_[node.first_edge];
                if (len + te.tail_len <= avail &&
                    tail_equals(ptr + len, tail_pool_.data() + te.pool_off, te.tail_len)) {
                    cb(len + te.tail_len, te.leaf_id, te.leaf_cost_q8);
                }
                return;
            }
            if (len >= avail) return;

            uint8_t target_ch = ptr[len];
            const uint8_t* eb = edge_bytes_.data() + node.first_edge;
            uint32_t next_node = 0;

            if (ci <= 12) {
                // Branch-predictable tight linear scan over contiguous bytes in 1 cache line
                for (uint16_t k = 0; k < ci; ++k) {
                    if (eb[k] == target_ch) {
                        next_node = edge_targets_[node.first_edge + k];
                        break;
                    }
                }
            } else {
                // Binary search for wider nodes
                uint16_t lo = 0, hi = ci;
                while (lo < hi) {
                    uint16_t mid = (lo + hi) >> 1;
                    uint8_t mv = eb[mid];
                    if (mv < target_ch) {
                        lo = mid + 1;
                    } else if (mv > target_ch) {
                        hi = mid;
                    } else {
                        next_node = edge_targets_[node.first_edge + mid];
                        break;
                    }
                }
            }

            if (next_node == 0) return;
            cur = next_node;
            ++len;
        }
    }
};

} // namespace prism
