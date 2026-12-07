#pragma once

#include "prism.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace prism {

struct GpuDeviceInfo {
    bool available = false;
    std::string name;
    int major = 0;
    int minor = 0;
    int sm_count = 0;
    size_t global_mem_bytes = 0;
};

GpuDeviceInfo query_gpu_device();

class GpuContext {
public:
    explicit GpuContext(const Tokenizer& tok);
    ~GpuContext();

    GpuContext(const GpuContext&) = delete;
    GpuContext& operator=(const GpuContext&) = delete;

    // Encode host byte buffer on GPU -> writes token IDs to out_ids (if out_cap >= needed)
    // Guaranteed 100% bit-identical to CPU Tokenizer::encode_into!
    size_t encode_host(
        const uint8_t* data,
        size_t len,
        uint32_t* out_ids,
        size_t out_cap,
        double* out_kernel_ms = nullptr
    );

    // Encode when input bytes and canonical chunk offsets are already in GPU VRAM (zero PCIe bottleneck!)
    // Writes compacted token IDs directly to d_out_ids in VRAM and returns total token count.
    size_t encode_device(
        const uint8_t* d_data,
        size_t len,
        const size_t* h_or_d_offsets,
        size_t num_chunks,
        bool offsets_on_device,
        uint32_t* d_out_ids,
        double* out_kernel_ms = nullptr
    );

    // Massively parallel O(1)-lookback GPU decoder (host -> GPU -> host)
    size_t decode_host(
        const uint32_t* ids,
        size_t num_ids,
        uint8_t* out_bytes,
        size_t out_cap,
        double* out_kernel_ms = nullptr
    );

    // Pure VRAM device-to-device parallel GPU decode benchmark / LLM pipeline entrypoint
    size_t decode_device(
        const uint32_t* d_ids,
        size_t num_ids,
        uint8_t* d_out_bytes,
        double* out_kernel_ms = nullptr
    );

    // Access internal reusable device buffers for zero-copy VRAM benchmarking
    uint8_t*  ensure_device_text_buf(size_t bytes);
    uint32_t* ensure_device_ids_buf(size_t num_ids);
    size_t*   ensure_device_offsets_buf(size_t count);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace prism
