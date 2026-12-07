#pragma once

#include <cstddef>
#include <cstdint>

#ifdef __CUDACC__
#define PRISM_HD __host__ __device__
#else
#define PRISM_HD
#endif

namespace prism {

PRISM_HD inline bool is_ascii_digit(uint8_t c) noexcept {
    return static_cast<uint8_t>(c - '0') < 10u;
}

PRISM_HD inline bool is_ascii_lower(uint8_t c) noexcept {
    return static_cast<uint8_t>(c - 'a') < 26u;
}

PRISM_HD inline bool is_ascii_upper(uint8_t c) noexcept {
    return static_cast<uint8_t>(c - 'A') < 26u;
}

PRISM_HD inline bool is_ascii_alpha(uint8_t c) noexcept {
    return static_cast<uint8_t>((c | 0x20u) - 'a') < 26u;
}

PRISM_HD inline bool is_hex_digit(uint8_t c) noexcept {
    return is_ascii_digit(c) || (static_cast<uint8_t>((c | 0x20u) - 'a') < 6u);
}

PRISM_HD inline bool is_ident_char(uint8_t c) noexcept {
    return is_ascii_alpha(c) || is_ascii_digit(c) || c == '_';
}

// Compute per-position maximum allowed token byte span `max_span[0..len)`
// enforcing Decimal-Anchored Radix-1000 & Hex-Byte Alignment.
// `fence_buf` is scratch space of size `len + 1` bytes.
PRISM_HD inline void compute_numeric_max_span(
    const uint8_t* raw,
    size_t len,
    uint8_t* fence_buf,
    uint8_t* max_span
) noexcept {
    if (len == 0) return;
    for (size_t i = 0; i <= len; ++i) {
        fence_buf[i] = 0;
    }
    fence_buf[len] = 1;

    size_t i = 0;
    while (i < len) {
        // Check for 0x / 0X hexadecimal literal
        if (raw[i] == '0' && (i + 2 < len) &&
            (raw[i + 1] == 'x' || raw[i + 1] == 'X') &&
            is_hex_digit(raw[i + 2]) &&
            (i == 0 || !is_ident_char(raw[i - 1]))) {
            size_t a = i + 2;
            size_t h = a;
            while (h < len && is_hex_digit(raw[h])) {
                ++h;
            }
            size_t lh = h - a;
            fence_buf[i] = 1; // before '0x'
            fence_buf[a] = 1; // right after '0x'
            fence_buf[h] = 1; // after hex literal
            size_t r = (lh & 1u) ? 1u : 2u;
            for (size_t p = a + r; p < h; p += 2) {
                fence_buf[p] = 1;
            }
            i = h;
            continue;
        }

        // Check for decimal digit run
        if (is_ascii_digit(raw[i])) {
            size_t a = i;
            size_t b = a + 1;
            while (b < len && is_ascii_digit(raw[b])) {
                ++b;
            }
            size_t l = b - a;

            // Allow short identifier numeric suffixes like uint32_t, int64, sha256, utf8, v2
            bool is_ident_suffix = (a > 0) &&
                                   (is_ascii_alpha(raw[a - 1]) || raw[a - 1] == '_') &&
                                   (l <= 3);
            if (!is_ident_suffix) {
                fence_buf[a] = 1;
                fence_buf[b] = 1;

                bool is_fraction = (a >= 2) && (raw[a - 1] == '.') && is_ascii_digit(raw[a - 2]);
                if (is_fraction) {
                    // Fractional digits left-align from decimal point: 10^-1..10^-3, 10^-4..10^-6
                    for (size_t p = a + 3; p < b; p += 3) {
                        fence_buf[p] = 1;
                    }
                } else {
                    // Integer digits right-align to unit position: ..., 10^6, 10^3, 10^0
                    size_t r = l % 3;
                    if (r == 0) r = 3;
                    for (size_t p = a + r; p < b; p += 3) {
                        fence_buf[p] = 1;
                    }
                }
            }
            i = b;
            continue;
        }

        ++i;
    }

    size_t next_fence = len;
    for (size_t pos = len; pos-- > 0;) {
        if (fence_buf[pos + 1]) {
            next_fence = pos + 1;
        }
        size_t dist = next_fence - pos;
        max_span[pos] = (dist > 255u) ? 255u : static_cast<uint8_t>(dist);
    }
}

} // namespace prism
