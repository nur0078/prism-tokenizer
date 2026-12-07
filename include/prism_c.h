#pragma once

#include <cstddef>
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

// Opaque handle for PRISM tokenizer instance
typedef struct PrismTokenizer PrismTokenizer;

// Opaque handle for stateful streaming UTF-8 + Morphism decoder
typedef struct PrismStreamDecoder PrismStreamDecoder;

// Reserved base & control token IDs
enum PrismReservedId : uint32_t {
    // 0..255 are raw literal byte tokens 0x00..0xFF
    PRISM_TOK_PAD     = 256,
    PRISM_TOK_BOS     = 257,
    PRISM_TOK_EOS     = 258,
    PRISM_TOK_EOT     = 259,
    PRISM_TOK_FIM_PRE = 260,
    PRISM_TOK_FIM_SUF = 261,
    PRISM_TOK_CAP     = 262, // Morphism: capitalize first ASCII letter of next token
    PRISM_TOK_UPPER   = 263, // Morphism: uppercase all ASCII letters of next token
    PRISM_NUM_RESERVED = 264
};

typedef struct PrismTrainConfig {
    uint32_t vocab_size;              // Target total vocabulary size (>= 264)
    uint32_t min_pair_freq;           // Minimum frequency for subword candidates (default: 2)
    uint32_t em_iterations;           // Lattice EM + MDL pruning rounds (default: 5)
    float    pmi_threshold;           // Min PMI (bits) for cross-boundary superwords (default: 3.5)
    float    Candidate_oversample;    // Initial candidate pool multiplier (default: 1.65)
    int      enable_case_morphism;    // Enable <|cap|> and <|upper|> lattice morphisms (default: 1)
    int      enable_numeric_alignment;// Enable decimal-anchored radix-1000 & hex-byte alignment (default: 1)
    int      enable_superwords;       // Enable PMI-gated cross-boundary superword tokens (default: 1)
    uint32_t num_threads;             // 0 = hardware concurrency
} PrismTrainConfig;

typedef struct PrismStats {
    uint32_t vocab_size;
    uint32_t max_token_bytes;
    uint32_t num_superwords;
    uint32_t num_numeric_tokens;
    int      enable_case_morphism;
    int      enable_numeric_alignment;
} PrismStats;

// Populate default training configuration
void prism_default_train_config(PrismTrainConfig* cfg);

// Train a new PRISM tokenizer on an in-memory UTF-8/byte corpus
PrismTokenizer* prism_train_from_bytes(
    const uint8_t* data,
    size_t len,
    const PrismTrainConfig* cfg
);

// Train a new PRISM tokenizer by streaming a large (>= 1 GB) corpus file from disk
PrismTokenizer* prism_train_from_file(
    const char* path,
    const PrismTrainConfig* cfg
);

// Load/save compact zero-copy-ready binary .prsm model
PrismTokenizer* prism_load(const char* path);
int prism_save(const PrismTokenizer* tok, const char* path);
void prism_free(PrismTokenizer* tok);

// Query metadata
void prism_get_stats(const PrismTokenizer* tok, PrismStats* out_stats);
uint32_t prism_vocab_size(const PrismTokenizer* tok);
uint16_t prism_token_cost(const PrismTokenizer* tok, uint32_t id);
int prism_token_bytes(const PrismTokenizer* tok, uint32_t id, const uint8_t** out_ptr, uint32_t* out_len);
int64_t prism_Piece_to_id(const PrismTokenizer* tok, const uint8_t* bytes, uint32_t len);

// Encode bytes -> token IDs.
// Returns number of tokens written, or required capacity if out_cap < needed (when out_ids == NULL or too small, returns needed count).
// Actually: worst-case token count for N bytes is N tokens (since single-byte path always exists and never costs more than N single bytes!).
size_t prism_encode(
    const PrismTokenizer* tok,
    const uint8_t* data,
    size_t len,
    uint32_t* out_ids,
    size_t out_cap,
    uint32_t num_threads
);

// Batch encode multiple texts in parallel.
// offsets_out must have size num_texts + 1. Total tokens written to flat_ids_out (if flat_cap >= total).
// Returns total tokens across batch.
size_t prism_encode_batch(
    const PrismTokenizer* tok,
    const uint8_t* const* texts,
    const size_t* lens,
    size_t num_texts,
    uint32_t* flat_ids_out,
    size_t flat_cap,
    size_t* offsets_out,
    uint32_t num_threads
);

// Decode token IDs -> exact bytes.
// If out_bytes == NULL or out_cap < needed, computes and returns exact byte length needed.
size_t prism_decode(
    const PrismTokenizer* tok,
    const uint32_t* ids,
    size_t num_ids,
    uint8_t* out_bytes,
    size_t out_cap
);

// Stateful streaming decoder (handles both <|cap|>/<|upper|> morphism state and multi-byte UTF-8 boundaries)
PrismStreamDecoder* prism_stream_decoder_create(const PrismTokenizer* tok);
void prism_stream_decoder_reset(PrismStreamDecoder* dec);
void prism_stream_decoder_free(PrismStreamDecoder* dec);

// Push one generated token ID; writes ready valid UTF-8 (or raw flushed) bytes into out_buf.
// Returns number of bytes written to out_buf (up to out_cap).
size_t prism_stream_decoder_push(
    PrismStreamDecoder* dec,
    uint32_t token_id,
    uint8_t* out_buf,
    size_t out_cap
);

// Flush any remaining buffered incomplete UTF-8 bytes at end of stream
size_t prism_stream_decoder_flush(
    PrismStreamDecoder* dec,
    uint8_t* out_buf,
    size_t out_cap
);

// ============================================================================
// CUDA GPU Acceleration API (Blackwell / Ampere / Hopper / Ada)
// ============================================================================
typedef struct PrismGpuContext PrismGpuContext;

int prism_gpu_available(void);
int prism_gpu_device_name(char* out_name, size_t cap);

PrismGpuContext* prism_gpu_create(const PrismTokenizer* tok);
void prism_gpu_free(PrismGpuContext* ctx);

// Host-to-GPU-to-Host exact lattice encode (100% bit-identical to prism_encode!)
size_t prism_gpu_encode(
    PrismGpuContext* ctx,
    const uint8_t* data,
    size_t len,
    uint32_t* out_ids,
    size_t out_cap,
    double* out_kernel_ms
);

// Pure VRAM device-resident benchmark helper (pre-stages data in GDDR7 and measures pure GPU kernel speed)
size_t prism_gpu_benchmark_vram_encode(
    PrismGpuContext* ctx,
    const uint8_t* host_data,
    size_t len,
    uint32_t iterations,
    double* out_avg_kernel_ms
);

// Host-to-GPU-to-Host massively parallel O(1)-lookback decode
size_t prism_gpu_decode(
    PrismGpuContext* ctx,
    const uint32_t* ids,
    size_t num_ids,
    uint8_t* out_bytes,
    size_t out_cap,
    double* out_kernel_ms
);

// Pure VRAM device-resident parallel GPU decode benchmark helper
size_t prism_gpu_benchmark_vram_decode(
    PrismGpuContext* ctx,
    const uint32_t* host_ids,
    size_t num_ids,
    uint32_t iterations,
    double* out_avg_kernel_ms
);

#ifdef __cplusplus
}
#endif
