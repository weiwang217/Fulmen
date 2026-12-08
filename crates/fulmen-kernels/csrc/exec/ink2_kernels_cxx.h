// SPDX-License-Identifier: Apache-2.0
// ink2_kernels_cxx.h - ink2_kernels.inc as C++: for CUDA (cuda/ink2_cuda.cu) and for the host
// (ink2_emu.cpp).
//
// The kernels are written in Metal's shading language (ink2_kernels.inc). Here its vector types
// and built-in functions get C++ definitions, the source is included once per tile size, and
// ink2k::call<&kernel> runs one thread of a kernel from (parameters, buffers, place in the grid),
// taking each buffer as the type the kernel declares.
//
// Activations and cache elements are f32 here (Metal's default is half: Apple GPUs multiply
// halves faster; the two agree to the rounding of a half).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>

#include "ink2_kernel_names.h"

#ifdef __CUDACC__
#define INK2_DEV __device__
#define INK2_TABLE __device__ const
#else
#define INK2_DEV
#define INK2_TABLE static const
#endif

namespace fulmen {
namespace ink2k {

typedef unsigned int uint;
typedef unsigned short ushort;
typedef unsigned char uchar;

struct uint2 {
    uint x, y;
};
struct uint3 {
    uint x, y, z;
};
struct uint4 {
    uint x, y, z, w;
    INK2_DEV uint4() : x(0), y(0), z(0), w(0) {}
    INK2_DEV uint4(uint a, uint b, uint c, uint d) : x(a), y(b), z(c), w(d) {}
};
struct char4 {
    signed char x, y, z, w;
};
struct float4 {
    float x, y, z, w;
    INK2_DEV float4() : x(0), y(0), z(0), w(0) {}
    INK2_DEV explicit float4(float s) : x(s), y(s), z(s), w(s) {}
    INK2_DEV float4(float a, float b, float c, float d) : x(a), y(b), z(c), w(d) {}
    INK2_DEV explicit float4(char4 c) : x(float(c.x)), y(float(c.y)), z(float(c.z)), w(float(c.w)) {}
    INK2_DEV float4 &operator+=(float4 o) {
        x += o.x, y += o.y, z += o.z, w += o.w;
        return *this;
    }
    INK2_DEV float4 &operator+=(float s) {
        x += s, y += s, z += s, w += s;
        return *this;
    }
    INK2_DEV float4 &operator*=(float4 o) {
        x *= o.x, y *= o.y, z *= o.z, w *= o.w;
        return *this;
    }
    INK2_DEV float4 &operator*=(float s) {
        x *= s, y *= s, z *= s, w *= s;
        return *this;
    }
};
INK2_DEV inline float4 operator+(float4 a, float4 b) { return float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
INK2_DEV inline float4 operator-(float4 a, float4 b) { return float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w); }
INK2_DEV inline float4 operator*(float4 a, float4 b) { return float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w); }
INK2_DEV inline float4 operator/(float4 a, float4 b) { return float4(a.x / b.x, a.y / b.y, a.z / b.z, a.w / b.w); }
INK2_DEV inline float4 operator-(float4 a) { return float4(-a.x, -a.y, -a.z, -a.w); }
INK2_DEV inline float4 operator+(float4 a, float s) { return a + float4(s); }
INK2_DEV inline float4 operator+(float s, float4 a) { return float4(s) + a; }
INK2_DEV inline float4 operator-(float4 a, float s) { return a - float4(s); }
INK2_DEV inline float4 operator-(float s, float4 a) { return float4(s) - a; }
INK2_DEV inline float4 operator*(float4 a, float s) { return a * float4(s); }
INK2_DEV inline float4 operator*(float s, float4 a) { return float4(s) * a; }
INK2_DEV inline float4 operator/(float4 a, float s) { return a / float4(s); }
INK2_DEV inline float4 operator/(float s, float4 a) { return float4(s) / a; }
#ifdef __CUDACC__
// a cache element of the CUDA device's 16-bit pools (KV4 below): four halves, made from and read as float4
struct half4 {
    __half2 a, b;
    INK2_DEV half4() {}
    INK2_DEV explicit half4(float4 v) : a(__floats2half2_rn(v.x, v.y)), b(__floats2half2_rn(v.z, v.w)) {}
    INK2_DEV operator float4() const {
        const ::float2 x = __half22float2(a), y = __half22float2(b);
        return float4(x.x, x.y, y.x, y.y);
    }
};
#endif

// MSL's built-ins, as the kernels use them
template <class T, class U>
INK2_DEV inline T as_type(const U &u) {
    static_assert(sizeof(T) == sizeof(U), "as_type between types of different sizes");
    T t;
    memcpy(static_cast<void *>(&t), static_cast<const void *>(&u), sizeof(T));
    return t;
}
INK2_DEV inline uint min(uint a, uint b) { return a < b ? a : b; }
INK2_DEV inline uint max(uint a, uint b) { return a > b ? a : b; }
INK2_DEV inline float min(float a, float b) { return a < b ? a : b; }
INK2_DEV inline float max(float a, float b) { return a > b ? a : b; }
INK2_DEV inline float exp(float x) { return ::expf(x); }
INK2_DEV inline float exp2(float x) { return ::exp2f(x); }
INK2_DEV inline float log(float x) { return ::logf(x); }
INK2_DEV inline float tanh(float x) { return ::tanhf(x); }
INK2_DEV inline float sqrt(float x) { return ::sqrtf(x); }
INK2_DEV inline float rsqrt(float x) { return 1.0f / ::sqrtf(x); }
INK2_DEV inline float sin(float x) { return ::sinf(x); }
INK2_DEV inline float cos(float x) { return ::cosf(x); }
INK2_DEV inline float4 exp(float4 v) { return float4(::expf(v.x), ::expf(v.y), ::expf(v.z), ::expf(v.w)); }
INK2_DEV inline float4 tanh(float4 v) { return float4(::tanhf(v.x), ::tanhf(v.y), ::tanhf(v.z), ::tanhf(v.w)); }
INK2_DEV inline float dot(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }

#define KERNEL [[maybe_unused]] static inline INK2_DEV
#define FN [[maybe_unused]] static inline INK2_DEV
#define BUF(n)
#define TPG
#define TABLE INK2_TABLE
#define constant const
#define DEVICE
#define ACT float
#define ACT4 float4
#define KV float
#define KV4 float4

#define TT 16
namespace t16 {
#include "ink2_kernels.inc"
}
#undef TT
#define TT 12
namespace t12 {
#include "ink2_kernels.inc"
}
#undef TT
#define TT 8
namespace t8 {
#include "ink2_kernels.inc"
}
#undef TT
#define TT 4
namespace t4 {
#include "ink2_kernels.inc"
}
#undef TT
#define TT 2
namespace t2 {
#include "ink2_kernels.inc"
}
#undef TT
#define TT 1
namespace t1 {
#include "ink2_kernels.inc"
}
#undef TT
#ifdef __CUDACC__
// with the cache as half (the CUDA device's 16-bit pools): the kernels that touch the pools, from
// these (kvstore, attn_qk at 16 and 4, kv_gather, pv1, normrope_k, kvcopy)
#undef KV
#undef KV4
#define KV __half
#define KV4 half4
#define TT 16
namespace h16 {
#include "ink2_kernels.inc"
}
#undef TT
#define TT 4
namespace h4 {
#include "ink2_kernels.inc"
}
#undef TT
#endif

#undef KERNEL
#undef FN
#undef BUF
#undef TPG
#undef TABLE
#undef constant
#undef DEVICE
#undef ACT
#undef ACT4
#undef KV
#undef KV4
#undef W2F
#undef PICK
#undef NORMROPE
#undef XHEAD
#undef XARGS

// A kernel's parameter from the dispatch: buffer i as the pointer type it declares, or the
// thread's place in the grid (1, 2 or 3 coordinates).
template <class T>
struct Tag {};
template <class T>
INK2_DEV inline T *get(Tag<T *>, void *const *b, int i, uint, uint, uint) {
    return static_cast<T *>(b[i]);
}
INK2_DEV inline uint get(Tag<uint>, void *const *, int, uint x, uint, uint) { return x; }
INK2_DEV inline uint2 get(Tag<uint2>, void *const *, int, uint x, uint y, uint) { return uint2{x, y}; }
INK2_DEV inline uint3 get(Tag<uint3>, void *const *, int, uint x, uint y, uint z) { return uint3{x, y, z}; }

template <auto F, class PT, class... A, size_t... I>
INK2_DEV inline void call_(void (*)(const PT &, A...), const void *p, void *const *b, uint x, uint y, uint z,
                           std::index_sequence<I...>) {
    F(*static_cast<const PT *>(p), get(Tag<A>{}, b, int(I), x, y, z)...);
}
template <auto F, class PT, class... A>
INK2_DEV inline void call1(void (*f)(const PT &, A...), const void *p, void *const *b, uint x, uint y, uint z) {
    call_<F>(f, p, b, x, y, z, std::index_sequence_for<A...>{});
}
// Thread (x, y, z) of kernel F: p its parameters (the kernels' P), b its buffers in order.
template <auto F>
INK2_DEV inline void call(const void *p, void *const *b, uint x, uint y, uint z) {
    call1<F>(F, p, b, x, y, z);
}

}  // namespace ink2k
}  // namespace fulmen
