// SPDX-License-Identifier: Apache-2.0
// kernels/formats.cuh - the weight formats as the kernels read them (WT), the int4 unpacking,
// 16-byte decodes.
//
// Part of cuda_backend.cu's translation unit, included there after the CUDA and standard
// headers, in the order common, formats, gemv, convert, router, elementwise, copy, kimi, mla,
// attention, sampling, moe (each file uses only those before it). Kernels and their device
// helpers: no state.
#pragma once

namespace fulmen {
namespace {

// ------------------------------------------------------------------ weight formats

template <int WF>
struct WT;
template <>
struct WT<0> {  // F32
    static constexpr int kElem = 4;
    __device__ static float at(const void *p, int64_t i) { return __ldg(static_cast<const float *>(p) + i); }
};
template <>
struct WT<1> {  // BF16
    static constexpr int kElem = 2;
    __device__ static float at(const void *p, int64_t i) {
        return bf2f(__ldg(static_cast<const unsigned short *>(p) + i));
    }
};
template <>
struct WT<2> {  // INT8
    static constexpr int kElem = 1;
    __device__ static float at(const void *p, int64_t i) {
        return static_cast<float>(__ldg(static_cast<const signed char *>(p) + i));
    }
};
template <>
struct WT<3> {  // FP8 E4M3
    static constexpr int kElem = 1;
    __device__ static float at(const void *p, int64_t i) {
        return fp8f(__ldg(static_cast<const unsigned char *>(p) + i));
    }
};
template <>
struct WT<4> {  // FP8B: E4M3 with block scales (only the tensor-core tiles apply them)
    static constexpr int kElem = 1;
    __device__ static float at(const void *p, int64_t i) {
        return fp8f(__ldg(static_cast<const unsigned char *>(p) + i));
    }
};
template <>
struct WT<5> {  // INT4G: two per byte (int4_group.h); only the tensor-core tiles read it
    static constexpr int kElem = 1;  // not used for it: tc_tile counts its bytes itself
};
template <>
struct WT<7> {  // F16
    static constexpr int kElem = 2;
    __device__ static float at(const void *p, int64_t i) {
        return __half2float(__ushort_as_half(__ldg(static_cast<const unsigned short *>(p) + i)));
    }
};
template <>
struct WT<6> {  // FP8G: E4M3 with a scale per row per 16 columns (backend.h); only the tensor-core tiles read it
    static constexpr int kElem = 1;
};
template <>
struct WT<9> {  // INT8 read with fp16 activations (the backend's set_half_int8): the codes as INT8's
    static constexpr int kElem = 1;
    __device__ static float at(const void *p, int64_t i) {
        return static_cast<float>(__ldg(static_cast<const signed char *>(p) + i));
    }
};
template <>
struct WT<8> {  // FP4G: E2M1 codes, two per byte (backend.h); only the tensor-core tiles read it
    static constexpr int kElem = 1;  // not used for it: tc_tile_f4 counts its bytes itself
};

// int8: a word's four codes as two f16x2 registers (bytes 0, 1 and 2, 3): each code + 128 under
// fp16 1024 (exact), minus 1152
__device__ __forceinline__ void i8x4_f16x2(uint32_t w, uint32_t &lo, uint32_t &hi) {
    const uint32_t u = w ^ 0x80808080u;
    const __half2 k1152 = __halves2half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480));
    uint32_t a = __byte_perm(u, 0x64646464u, 0x5140), b = __byte_perm(u, 0x64646464u, 0x7362);
    const __half2 ha = __hsub2(*reinterpret_cast<__half2 *>(&a), k1152), hb = __hsub2(*reinterpret_cast<__half2 *>(&b), k1152);
    lo = *reinterpret_cast<const uint32_t *>(&ha), hi = *reinterpret_cast<const uint32_t *>(&hb);
}

// FP4G: one word of E2M1 codes to its eight values as four f16x2 registers, in the order of
// int4x8_f16x2 below (backend.h places each code where these masks find it). A code's magnitude
// bits (e1 e0 m) land on fp16's exponent bits 1-0 and mantissa bit 9, its sign on the sign bit:
// the fp16 value is the code's value times 2^-14 exactly (0.5 becomes the subnormal 2^-15), so the
// caller multiplies the sums by 2^14. One to four integer ops a register.
__device__ __forceinline__ void e2m1x8_f16x2(uint32_t w, uint32_t (&h)[4]) {
    h[0] = w & 0x8E008E00u;
    h[1] = (w << 3) & 0x8E008E00u;
    h[2] = ((w << 9) & 0x0E000E00u) | ((w << 2) & 0x80008000u);
    h[3] = ((w << 6) & 0x0E000E00u) | ((w << 1) & 0x80008000u);
}

// INT4G: one packed 32-bit word to its 8 values as four f16x2 registers, nibbles (0,4) (1,5)
// (2,6) (3,7) (int4_group.h places them so these are an MMA's A fragment): masked nibbles under
// fp16 1024 (exact), minus 1032; the high nibbles sit 4 bits up, so times 1/16, minus 72. Four
// LOP3s, a shift, four half2 ops. The magic-number dequantization of Marlin (IST-DASLab) and
// FasterTransformer (NVIDIA), both Apache-2.0 (NOTICE).
__device__ __forceinline__ uint32_t lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));  // (a & b) | c
    return d;
}
__device__ __forceinline__ void int4x8_f16x2(uint32_t w, uint32_t (&h)[4]) {
    const uint32_t lo0 = lop3_and_or(w, 0x000F000Fu, 0x64006400u), hi0 = lop3_and_or(w, 0x00F000F0u, 0x64006400u);
    const uint32_t w8 = w >> 8;
    const uint32_t lo1 = lop3_and_or(w8, 0x000F000Fu, 0x64006400u), hi1 = lop3_and_or(w8, 0x00F000F0u, 0x64006400u);
    const __half2 k1032 = __halves2half2(__ushort_as_half(0x6408), __ushort_as_half(0x6408));
    const __half2 k16th = __halves2half2(__ushort_as_half(0x2C00), __ushort_as_half(0x2C00));
    const __half2 km72 = __halves2half2(__ushort_as_half(0xD480), __ushort_as_half(0xD480));
    auto u2h = [](uint32_t u) { return *reinterpret_cast<__half2 *>(&u); };
    auto h2u = [](__half2 v) { return *reinterpret_cast<uint32_t *>(&v); };
    h[0] = h2u(__hsub2(u2h(lo0), k1032));
    h[1] = h2u(__hfma2(u2h(hi0), k16th, km72));
    h[2] = h2u(__hsub2(u2h(lo1), k1032));
    h[3] = h2u(__hfma2(u2h(hi1), k16th, km72));
}

// Decode one 16-byte chunk; element 0 is the lowest address (little-endian).
template <int WF>
__device__ __forceinline__ void decode16(const uint4 r, float *w) {
    const uint32_t u[4] = {r.x, r.y, r.z, r.w};
    if (WF == 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) w[i] = __uint_as_float(u[i]);
    } else if (WF == 7) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(*reinterpret_cast<const __half2 *>(&u[i]));
            w[2 * i] = f.x, w[2 * i + 1] = f.y;
        }
    } else if (WF == 1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            w[2 * i] = __uint_as_float(u[i] << 16);
            w[2 * i + 1] = __uint_as_float(u[i] & 0xFFFF0000u);
        }
    } else if (WF == 2 || WF == 9) {
        // exact int8 -> f32 in full-rate ops: 1.5 * 2^23 + b has b in the low mantissa bits
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int b = 0; b < 4; ++b)
                w[4 * i + b] = __int_as_float(0x4B400000 + static_cast<int8_t>((u[i] >> (8 * b)) & 0xFFu)) -
                               12582912.0f;
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int b = 0; b < 4; ++b) w[4 * i + b] = fp8f((u[i] >> (8 * b)) & 0xFFu);
    }
}

}  // namespace
}  // namespace fulmen
