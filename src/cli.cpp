#include "prism.hpp"
#include "prism_c.h"
#include "prism_gpu.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::string read_all_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "Error: cannot open input file '%s'\n", path.c_str());
        std::exit(1);
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::string escape_piece(std::string_view s) {
    std::string out;
    for (unsigned char c : s) {
        if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c >= 32 && c < 127) out.push_back(static_cast<char>(c));
        else {
            char hex[8];
            std::snprintf(hex, sizeof(hex), "\\x%02x", c);
            out += hex;
        }
    }
    return out;
}

std::string token_display(const prism::Tokenizer& tok, uint32_t id) {
    switch (id) {
        case PRISM_TOK_PAD:     return "<|pad|>";
        case PRISM_TOK_BOS:     return "<|bos|>";
        case PRISM_TOK_EOS:     return "<|eos|>";
        case PRISM_TOK_EOT:     return "<|eot|>";
        case PRISM_TOK_FIM_PRE: return "<|fim_pre|>";
        case PRISM_TOK_FIM_SUF: return "<|fim_suf|>";
        case PRISM_TOK_CAP:     return "<|cap|>";
        case PRISM_TOK_UPPER:   return "<|upper|>";
        default:
            return "\"" + escape_piece(tok.token(id).bytes) + "\"";
    }
}

void print_usage() {
    std::printf(
        "PRISM Tokenizer CLI (C++23 AVX-512 + CUDA Blackwell GPU)\n"
        "Usage:\n"
        "  prism train   <corpus_file> <out_model.prsm> [vocab_size=16384]\n"
        "  prism inspect <model.prsm>  <text_or_@file>\n"
        "  prism bench   <model.prsm>  <corpus_file>\n"
    );
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 1;
    }

    std::string cmd = argv[1];
    if (cmd == "train") {
        if (argc < 4) {
            print_usage();
            return 1;
        }
        std::string corpus_path = argv[2];
        std::string model_path  = argv[3];
        uint32_t vocab_size     = (argc >= 5) ? static_cast<uint32_t>(std::stoul(argv[4])) : 16384u;

        std::string corpus = read_all_file(corpus_path);
        PrismTrainConfig cfg;
        prism_default_train_config(&cfg);
        cfg.vocab_size = vocab_size;

        auto t0 = std::chrono::steady_clock::now();
        auto tok = prism::Tokenizer::train(corpus, cfg);
        auto t1 = std::chrono::steady_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();

        if (!tok.save(model_path)) {
            std::fprintf(stderr, "Error: failed to save model to '%s'\n", model_path.c_str());
            return 1;
        }

        auto ids = tok.encode(corpus, 0);
        double bpt = ids.empty() ? 0.0 : static_cast<double>(corpus.size()) / static_cast<double>(ids.size());
        std::printf("Trained PRISM model -> %s\n", model_path.c_str());
        std::printf("  Vocab size      : %u (max token len: %u bytes)\n", tok.vocab_size(), tok.max_token_bytes());
        std::printf("  Train wall time : %.3f s (%.2f MB/s)\n", sec, (corpus.size() / (1024.0 * 1024.0)) / sec);
        std::printf("  Corpus ratio    : %.3f bytes/token (%zu bytes -> %zu tokens)\n",
                    bpt, corpus.size(), ids.size());
        return 0;
    }

    if (cmd == "inspect") {
        if (argc < 4) {
            print_usage();
            return 1;
        }
        auto tok = prism::Tokenizer::load(argv[2]);
        std::string arg = argv[3];
        std::string text = (!arg.empty() && arg[0] == '@') ? read_all_file(arg.substr(1)) : arg;

        auto ids = tok.encode(text, 1);
        std::string decoded = tok.decode(ids.data(), ids.size());

        std::printf("Input bytes : %zu\n", text.size());
        std::printf("Tokens      : %zu (%.3f bytes/tok) | Exact roundtrip: %s\n",
                    ids.size(),
                    ids.empty() ? 0.0 : static_cast<double>(text.size()) / ids.size(),
                    (decoded == text) ? "PASS" : "FAIL");
        for (size_t i = 0; i < ids.size(); ++i) {
            std::printf("  [%3zu] id=%-6u cost=%-.2fb  %s\n",
                        i, ids[i], tok.token(ids[i]).cost_q8 / 256.0,
                        token_display(tok, ids[i]).c_str());
        }
        return 0;
    }

    if (cmd == "bench") {
        if (argc < 4) {
            print_usage();
            return 1;
        }
        auto tok = prism::Tokenizer::load(argv[2]);
        std::string data = read_all_file(argv[3]);
        if (data.empty()) {
            std::printf("Empty input.\n");
            return 0;
        }

        const double mb = static_cast<double>(data.size()) / (1024.0 * 1024.0);
        std::vector<uint32_t> ids(data.size());

        // CPU 1-thread
        tok.encode_into(reinterpret_cast<const uint8_t*>(data.data()), data.size(), ids.data(), ids.size(), 1);
        auto t0 = std::chrono::steady_clock::now();
        int iters = 5;
        size_t n_tok = 0;
        for (int i = 0; i < iters; ++i) {
            n_tok = tok.encode_into(reinterpret_cast<const uint8_t*>(data.data()), data.size(), ids.data(), ids.size(), 1);
        }
        auto t1 = std::chrono::steady_clock::now();
        double cpu1_mbs = (mb * iters) / std::chrono::duration<double>(t1 - t0).count();

        // CPU multi-thread
        tok.encode_into(reinterpret_cast<const uint8_t*>(data.data()), data.size(), ids.data(), ids.size(), 0);
        t0 = std::chrono::steady_clock::now();
        int mt_iters = 10;
        for (int i = 0; i < mt_iters; ++i) {
            n_tok = tok.encode_into(reinterpret_cast<const uint8_t*>(data.data()), data.size(), ids.data(), ids.size(), 0);
        }
        t1 = std::chrono::steady_clock::now();
        double cpumt_mbs = (mb * mt_iters) / std::chrono::duration<double>(t1 - t0).count();

        ids.resize(n_tok);
        std::string dec = tok.decode(ids.data(), ids.size());
        t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 20; ++i) {
            tok.decode_into(ids.data(), ids.size(), reinterpret_cast<uint8_t*>(dec.data()), dec.size());
        }
        t1 = std::chrono::steady_clock::now();
        double cpudec_mbs = (mb * 20) / std::chrono::duration<double>(t1 - t0).count();

        std::printf("=== PRISM Throughput Benchmark (%.2f MB, V=%u) ===\n", mb, tok.vocab_size());
        std::printf("  Compression           : %.3f bytes/token (%zu tokens) | Roundtrip: %s\n",
                    static_cast<double>(data.size()) / n_tok, n_tok, (dec == data) ? "EXACT" : "MISMATCH");
        std::printf("  CPU Encode (1-thread) : %8.2f MB/s\n", cpu1_mbs);
        std::printf("  CPU Encode (all-core) : %8.2f MB/s\n", cpumt_mbs);
        std::printf("  CPU Decode (1-thread) : %8.2f MB/s\n", cpudec_mbs);

        auto ginfo = prism::query_gpu_device();
        if (ginfo.available) {
            prism::GpuContext gctx(tok);
            std::vector<uint32_t> gpu_ids(data.size());
            double h2d_kernel_ms = 0.0;
            size_t gn = gctx.encode_host(
                reinterpret_cast<const uint8_t*>(data.data()),
                data.size(),
                gpu_ids.data(),
                gpu_ids.size(),
                &h2d_kernel_ms
            );
            gpu_ids.resize(gn);
            bool bit_exact = (gpu_ids == ids);

            // VRAM resident kernel benchmark via C-ABI / GpuContext
            PrismTokenizer* c_tok = prism_load(argv[2]);
            PrismGpuContext* c_gpu = prism_gpu_create(c_tok);
            double avg_enc_ms = 0.0, avg_dec_ms = 0.0;
            prism_gpu_benchmark_vram_encode(
                c_gpu,
                reinterpret_cast<const uint8_t*>(data.data()),
                data.size(),
                20,
                &avg_enc_ms
            );
            prism_gpu_benchmark_vram_decode(
                c_gpu,
                ids.data(),
                ids.size(),
                20,
                &avg_dec_ms
            );
            prism_gpu_free(c_gpu);
            prism_free(c_tok);

            std::printf("  GPU Device            : %s (SM %d.%d, %d SMs)\n",
                        ginfo.name.c_str(), ginfo.major, ginfo.minor, ginfo.sm_count);
            std::printf("  GPU vs CPU Parity     : %s\n", bit_exact ? "100% BIT-IDENTICAL" : "DIFF");
            std::printf("  GPU VRAM Encode       : %8.2f MB/s (%.3f ms kernel)\n",
                        mb / (avg_enc_ms / 1000.0), avg_enc_ms);
            std::printf("  GPU VRAM Decode       : %8.2f MB/s (%.3f ms kernel)\n",
                        mb / (avg_dec_ms / 1000.0), avg_dec_ms);
        }
        return 0;
    }

    print_usage();
    return 1;
}
