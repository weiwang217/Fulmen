// SPDX-License-Identifier: Apache-2.0
// fp8_block.h - e4m3 weights with one fp32 scale per 128 x 128 block (WFmt::FP8B), host side:
// the encoder and the block quantiser the executor applies at load (and the selftest, so both
// see the same bytes). The scales are stored k-block major, [ceil(cols/128)][ceil(rows/128)]:
// CUTLASS's MN-major scale layout for the B operand of the sm90 blockwise GEMM, read directly.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#include "backend.h"
#include "fulmen_kernels.h"

namespace fulmen {

constexpr int64_t kFp8Block = 128;
inline int64_t fp8b_blocks(int64_t n) { return (n + kFp8Block - 1) / kFp8Block; }
// scales of a [rows][cols] FP8B matrix
inline int64_t fp8b_scales(int64_t rows, int64_t cols) { return fp8b_blocks(rows) * fp8b_blocks(cols); }
// the scale of element (r, c)
inline int64_t fp8b_scale_index(int64_t rows, int64_t r, int64_t c) {
    return (c / kFp8Block) * fp8b_blocks(rows) + r / kFp8Block;
}

// float -> e4m3 ("fn": no infinities, NaN 0x7F / 0xFF, largest 448), round to nearest even,
// saturating to +-448 (as the GPU's satfinite conversion).
inline uint8_t f32_to_e4m3(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint8_t sign = static_cast<uint8_t>((u >> 24) & 0x80u);
    const float a = std::fabs(f);
    if (a != a) return sign | 0x7Fu;
    if (a >= 448.0f) return sign | 0x7Eu;
    if (a < 0.015625f) {  // below the smallest normal 2^-6: subnormals step 2^-9 (8 of them -> 2^-6)
        const int m = static_cast<int>(std::nearbyint(a * 512.0f));
        return sign | static_cast<uint8_t>(m);  // m = 8 is exponent 1, mantissa 0: 2^-6
    }
    int e = 0;
    const float fr = std::frexp(a, &e);  // a = fr * 2^e, fr in [0.5, 1): exponent field e + 6
    int q = static_cast<int>(std::nearbyint(fr * 16.0f));  // 8 .. 16: the implicit 1 and 3 bits
    int E = e + 6;
    if (q == 16) q = 8, ++E;
    if (E > 15 || (E == 15 && q - 8 == 7)) return sign | 0x7Eu;  // 464 would be the NaN pattern
    return sign | static_cast<uint8_t>((E << 3) | (q - 8));
}

inline float bf16_bits_f32(uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// w: bf16 [rows][cols]. Per 128 x 128 block: s = amax / 448 (1 for an all-zero block),
// q = e4m3(w / s), scale[fp8b_scale_index(rows, r, c)] = s. Row blocks on parallel threads; the
// result does not depend on the thread count.
inline void quantize_fp8_blocks(const uint16_t *w, int64_t rows, int64_t cols, uint8_t *q, float *scale) {
    const int64_t nrb = fp8b_blocks(rows), ncb = fp8b_blocks(cols);
    auto row_block = [&](int64_t rb) {
        const int64_t r0 = rb * kFp8Block, r1 = std::min(rows, r0 + kFp8Block);
        for (int64_t cb = 0; cb < ncb; ++cb) {
            const int64_t c0 = cb * kFp8Block, c1 = std::min(cols, c0 + kFp8Block);
            float amax = 0.0f;
            for (int64_t r = r0; r < r1; ++r)
                for (int64_t c = c0; c < c1; ++c) amax = std::max(amax, std::fabs(bf16_bits_f32(w[r * cols + c])));
            const float s = amax > 0.0f ? amax / 448.0f : 1.0f;
            for (int64_t r = r0; r < r1; ++r)
                for (int64_t c = c0; c < c1; ++c) q[r * cols + c] = f32_to_e4m3(bf16_bits_f32(w[r * cols + c]) / s);
            scale[cb * nrb + rb] = s;
        }
    };
    const int64_t T = std::min<int64_t>(nrb, std::max(1u, std::thread::hardware_concurrency()));
    if (T <= 1) {
        for (int64_t rb = 0; rb < nrb; ++rb) row_block(rb);
        return;
    }
    std::vector<std::thread> th;
    for (int64_t t = 0; t < T; ++t)
        th.emplace_back([&, t] {
            for (int64_t rb = t; rb < nrb; rb += T) row_block(rb);
        });
    for (auto &x : th) x.join();
}

// ---- WFmt::FP8G (backend.h): e4m3 with one e4m3 scale per row per 16 columns and a factor.
// w: bf16 [rows][cols], cols a multiple of 16; out: fp8g_bytes(rows, cols) bytes. Per 16 values:
// the scale is e4m3(amax / factor / 6) (1 for zeros), a value e4m3(w / factor / scale): the form an
// NVFP4 or MXFP8 checkpoint unpacks to, with rounding (the checkpoints' own codes unpack exactly).
inline void quantize_fp8_groups(const uint16_t *w, int64_t rows, int64_t cols, uint8_t *out, float factor) {
    const int64_t kp = (cols + 255) / 256 * 256;
    std::memset(out, 0, static_cast<size_t>(rows * kp / 16 * 17 + 16));
    const float *t = sk_fp8_e4m3_table();
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t g = 0; g < cols / 16; ++g) {
            float amax = 0.0f;
            for (int64_t c = 16 * g; c < 16 * g + 16; ++c) amax = std::max(amax, std::fabs(bf16_bits_f32(w[r * cols + c])));
            const uint8_t sc = amax > 0.0f ? std::max<uint8_t>(1, f32_to_e4m3(amax / factor / 6.0f)) : f32_to_e4m3(1.0f);
            for (int64_t c = 16 * g; c < 16 * g + 16; ++c)
                out[r * kp + c] = f32_to_e4m3(bf16_bits_f32(w[r * cols + c]) / factor / t[sc]);
            const int64_t q4t = g % 16;  // the group's place in its 256 columns: 4 q + t
            out[rows * kp + r * (kp / 16) + g / 16 * 16 + (q4t % 4) * 4 + q4t / 4] = sc;
        }
    std::memcpy(out + rows * kp / 16 * 17, &factor, 4);
}

// ---- WFmt::FP4G (backend.h): E2M1 codes with one e4m3 scale per row per 16 columns and a factor.
// w: bf16 [rows][cols], rows % 16 == 0, cols % 128 == 0; out: fp4g_bytes(rows, cols) bytes. Per 16
// values the scale is e4m3(amax / factor / 6) (1 for zeros), a code the nearest E2M1 value of
// w / factor / scale: NVFP4's form (its checkpoints' codes are packed as they are).
inline void quantize_fp4_groups(const uint16_t *w, int64_t rows, int64_t cols, uint8_t *out, float factor) {
    static const float e2m1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    std::memset(out, 0, static_cast<size_t>(fp4g_bytes(rows, cols)));
    const float *t = sk_fp8_e4m3_table();
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t g = 0; g < cols / 16; ++g) {
            float amax = 0.0f;
            for (int64_t c = 16 * g; c < 16 * g + 16; ++c) amax = std::max(amax, std::fabs(bf16_bits_f32(w[r * cols + c])));
            const uint8_t sc = amax > 0.0f ? std::max<uint8_t>(1, f32_to_e4m3(amax / factor / 6.0f)) : f32_to_e4m3(1.0f);
            for (int64_t c = 16 * g; c < 16 * g + 16; ++c) {
                const float v = bf16_bits_f32(w[r * cols + c]) / factor / t[sc], a = std::fabs(v);
                uint32_t code = 0;
                for (uint32_t i = 1; i < 8; ++i)
                    if (std::fabs(a - e2m1[i]) < std::fabs(a - e2m1[code])) code = i;
                if (v < 0.0f) code |= 8u;
                uint32_t word;
                std::memcpy(&word, out + fp4g_word(cols, r, c), 4);
                word |= fp4g_place(code, r & 1, static_cast<int>(c % 4));
                std::memcpy(out + fp4g_word(cols, r, c), &word, 4);
            }
            out[fp4g_scale(rows, cols, r, 16 * g)] = sc;
        }
    std::memcpy(out + fp4g_factor(rows, cols), &factor, 4);
}

}  // namespace fulmen
