// SPDX-License-Identifier: Apache-2.0
// ink2_cuda.cu - ink2_gpu.h's device on CUDA. The graph is ink2_graph.cpp's.
//
// The matrix products run on the main CUDA backend's kernels (cuda_backend.cu, created here; its
// stream is this device's): the dense matrices on its grouped tensor-core tiles up to 16 rows
// (f32 activations), above that on fp16 copies through cublasGemmEx; the experts, NVFP4 kept at 4
// bits (the backend's FP4G: the checkpoint's codes and scales, moved) and MXFP8 unpacked to its FP8G
// (exactly: backend.h), on its moe_experts (routing lists, gate/up, GLU and down in one persistent
// kernel) and moe_reduce. Around them, two sets of kernels:
// every kernel of ink2_kernels.inc compiled as C++ (ink2_kernels_cxx.h), one __global__ function a
// kernel and tile size, a grid thread a CUDA thread; and small kernels of this device's own for
// what the graph asks about with has() (norm, gatecat, ares, aresn, route, headclip, kvput,
// histsave, attn12, gatedn, gateup, sconvh), where a thread takes 4 elements and the sums
// meet in the block (the shared kernels walk a thread over 256: 10 to 30 us here, against 2 to 4),
// and several of the graph's steps are one kernel (a gate's five in two, a convolution and its
// history's three in one, the bias, scores and softmax in one). A sequence's scores and values of
// long runs go through cuBLAS.
//
// A dispatch is a launch on the one stream, in the order encoded, as a programmatic dependent
// launch (pdl_enter); wait is the stream's synchronisation.
// The stream is non-blocking: every copy and fill of this device is on it too (h2d, d2h).
// Activations and the cache are f32.
//
// Memory. alloc hands out managed (unified) memory: the executor loads the matrices through plain
// pointers, the pages move to the device when a kernel first reads them and stay there. What the
// executor changes later in such memory (a new sequence's histories, a rejected draft's rows, a
// cached page's) it asks the device to do (copy_floats, zero_bytes): a host write would move the
// pages to the host and back under the next step's kernels. Everything the graph itself makes
// (scratch, arena, the copies of small host vectors, the experts) is device memory.

#include <cublas_v2.h>
#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include "backend.h"
#include "fulmen_kernels.h"
#include "ink2_gpu.h"
#include "ink2_kernels_cxx.h"
#include "int4_gemm.h"
#include "thin8.h"

namespace fulmen {

namespace {

constexpr int kMaxBufs = 24;
constexpr int kMaxBe = 8;  // dense products a launch of the backend takes
constexpr unsigned kBlock = 128;

struct KB {
    void *p[kMaxBufs];
};

// Every launch of the graph's kernels is a programmatic dependent launch: a kernel's blocks are
// placed while the one before finishes and wait for it here before they touch memory (it has
// completed, its writes visible), then let the next one be placed. (The backend's kernels do the
// same, so a step's launches follow one another without the launch's gap. FULMEN_INK2_CUDA_PDL=0:
// plain launches.)
__device__ __forceinline__ void pdl_enter() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
bool g_pdl = true;
template <typename... KArgs, typename... Args>
void launch_dep_smem(void (*kernel)(KArgs...), unsigned grid, unsigned block, size_t smem, cudaStream_t s, Args... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid), cfg.blockDim = dim3(block), cfg.dynamicSmemBytes = smem, cfg.stream = s;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr, cfg.numAttrs = g_pdl ? 1 : 0;
    cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...);
}
template <typename... KArgs, typename... Args>
void launch_dep(void (*kernel)(KArgs...), unsigned grid, unsigned block, cudaStream_t s, Args... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid), cfg.blockDim = dim3(block), cfg.dynamicSmemBytes = 0, cfg.stream = s;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr, cfg.numAttrs = g_pdl ? 1 : 0;
    cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...);
}

// Thread (x, y, z) of kernel F's grid [X][Y][Z] is the launch's thread x + X (y + Y z).
template <auto F>
__global__ void kmain(Ink2Gpu::PC p, KB b, unsigned X, unsigned Y, unsigned Z) {
    pdl_enter();
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x, xy = size_t(X) * Y;
    if (i >= xy * Z) return;
    if (xy * Z <= 0xffffffffull) {  // (64-bit divisions cost a thread more than a small kernel's work)
        const unsigned j = unsigned(i), q = j / X;
        ink2k::call<F>(&p, b.p, j - q * X, q % Y, q / Y);
    } else {
        ink2k::call<F>(&p, b.p, unsigned(i % X), unsigned(i / X % Y), unsigned(i / xy));
    }
}

// y = tanh(y / cap) cap over n floats (the output head's logits)
__global__ void softcap_k(float *y, size_t n, float cap) {
    pdl_enter();
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = tanhf(y[i] / cap) * cap;
}
// A dense matrix (bf16, or int8 codes times their row's scale) as fp16, clamped to its range: the
// copy steps of many rows multiply on tensor cores (8 values a thread)
template <bool W8>
__global__ void w16_k(const void *w, const float *sc, __half *out, size_t rows, size_t cols) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x, n8 = rows * cols / 8;
    if (i >= n8) return;
    float v[8];
    if constexpr (W8) {
        const ::uint2 u = reinterpret_cast<const ::uint2 *>(w)[i];
        const float s = sc[i * 8 / cols];
        for (int k = 0; k < 4; ++k) v[k] = float(int8_t(u.x >> (8 * k))) * s, v[4 + k] = float(int8_t(u.y >> (8 * k))) * s;
    } else {
        const ::uint4 u = reinterpret_cast<const ::uint4 *>(w)[i];
        const unsigned a[4] = {u.x, u.y, u.z, u.w};
        for (int k = 0; k < 4; ++k) v[2 * k] = __uint_as_float(a[k] << 16), v[2 * k + 1] = __uint_as_float(a[k] & 0xFFFF0000u);
    }
    __half2 *o = reinterpret_cast<__half2 *>(out + i * 8);
    for (int k = 0; k < 4; ++k)
        o[k] = __floats2half2_rn(fminf(fmaxf(v[2 * k], -65504.0f), 65504.0f), fminf(fmaxf(v[2 * k + 1], -65504.0f), 65504.0f));
}
// activations [n] as fp16, clamped (4 a thread)
__global__ void x16_k(const float *x, __half *out, size_t n4) {
    pdl_enter();
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const ::float4 v = reinterpret_cast<const ::float4 *>(x)[i];
    __half2 *o = reinterpret_cast<__half2 *>(out + i * 4);
    o[0] = __floats2half2_rn(fminf(fmaxf(v.x, -65504.0f), 65504.0f), fminf(fmaxf(v.y, -65504.0f), 65504.0f));
    o[1] = __floats2half2_rn(fminf(fmaxf(v.z, -65504.0f), 65504.0f), fminf(fmaxf(v.w, -65504.0f), 65504.0f));
}

// the segments of fused products' rows [n][total] into their own outputs [n][width_i] (4 floats a
// thread; every width a multiple of 4): up to kMaxCatGroups products in a launch, product k's
// threads [start[k], start[k + 1])
struct CatSplit {
    const float *src;
    float *dst[8];
    unsigned off[9];  // the segments' first columns, then total
    unsigned count, n;
};
constexpr int kMaxCatGroups = 4;
struct CatSplits {
    CatSplit g[kMaxCatGroups];
    unsigned start[kMaxCatGroups + 1];
    int ng;
};
// a batched GEMM's pointer arrays into device memory, in stream order (A..., B..., C...)
struct PtrSet {
    const void *p[48];
    unsigned n;
};
__global__ void k_ptrs(const __grid_constant__ PtrSet ps, const void **dst) {
    pdl_enter();
    for (unsigned i = threadIdx.x; i < ps.n; i += blockDim.x) dst[i] = ps.p[i];
}
__global__ void cat_splits_k(const __grid_constant__ CatSplits cs) {
    pdl_enter();
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cs.start[cs.ng]) return;
    int k = 0;
    while (k + 1 < cs.ng && i >= cs.start[k + 1]) ++k;
    const CatSplit &c = cs.g[k];
    const unsigned total = c.off[c.count], t4 = total / 4, e = i - cs.start[k];
    const unsigned row = e / t4, col = (e % t4) * 4;
    unsigned sg = 0;
    while (col >= c.off[sg + 1]) ++sg;
    const unsigned w = c.off[sg + 1] - c.off[sg];
    *reinterpret_cast<::float4 *>(c.dst[sg] + size_t(row) * w + (col - c.off[sg])) =
        *reinterpret_cast<const ::float4 *>(c.src + size_t(row) * total + col);
}

// ---- small kernels, a block to a row (Ink2Gpu::has) -------------------------------------------
// (Each is a function of (parameters, buffers, block): own_main runs up to 8 independent
// dispatches of one of them in a launch.)
// What the graph otherwise does as a kernel of partial sums over chunks and one that adds them up
// (a thread of this device takes microseconds to walk 256 elements): here a thread takes 4
// elements, and the sums meet in the block.
template <class T>
__device__ __forceinline__ T *bp(const KB &b, int i) {
    return static_cast<T *>(b.p[i]);
}
__device__ __forceinline__ float dot4(::float4 a, ::float4 b) { return (a.x * b.x + a.y * b.y) + (a.z * b.z + a.w * b.w); }
__device__ __forceinline__ ::float4 scaled(::float4 a, float s) { return make_float4(a.x * s, a.y * s, a.z * s, a.w * s); }
__device__ __forceinline__ ::float4 times(::float4 a, ::float4 b) { return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w); }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
// v as the 4 halves of element i4 of an fp16 row buffer, rounded as x16m_k rounds a GEMM's x (clamped to
// +-65504, nearest even): the producers of a prompt chunk's GEMM inputs write them so (Buf::h16)
__device__ __forceinline__ void st_h4(void *base, size_t i4, ::float4 v) {
    const __half2 a = __floats2half2_rn(fminf(fmaxf(v.x, -65504.0f), 65504.0f), fminf(fmaxf(v.y, -65504.0f), 65504.0f));
    const __half2 c = __floats2half2_rn(fminf(fmaxf(v.z, -65504.0f), 65504.0f), fminf(fmaxf(v.w, -65504.0f), 65504.0f));
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t *>(&a), u.y = *reinterpret_cast<const uint32_t *>(&c);
    reinterpret_cast<uint2 *>(base)[i4] = u;
}
// every thread's v[0 .. NV) summed over the block into tot (part: [32][NV]); NV <= the block
template <int NV>
__device__ __forceinline__ void bsum(const float *v, float *part, float *tot) {
    const unsigned lane = threadIdx.x & 31, wb = threadIdx.x / 32, nw = blockDim.x / 32;
    for (int k = 0; k < NV; ++k) {
        float x = v[k];
        for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
        if (lane == 0) part[wb * NV + k] = x;
    }
    __syncthreads();
    if (threadIdx.x < NV) {
        float t = 0.0f;
        for (unsigned w = 0; w < nw; ++w) t += part[w * NV + threadIdx.x];
        tot[threadIdx.x] = t;
    }
    __syncthreads();
}

// FULMEN_INK2_RANGE (a debugging aid): the largest |x| of n floats into out[slot] (atomicMax of the bits: |x| >= 0).
// {x, out}; a: n, slot. Grid-stride.
__device__ __forceinline__ void k_absmax(const Ink2Gpu::PC &p, const KB &b, const unsigned blk) {
    const float *x = bp<const float>(b, 0);
    float m = 0.0f;
    for (size_t i = size_t(blk) * blockDim.x + threadIdx.x; i < p.a[0]; i += size_t(gridDim.x) * blockDim.x) m = fmaxf(m, fabsf(x[i]));
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) atomicMax(bp<unsigned>(b, 1) + p.a[1], __float_as_uint(m));
}

// y = x * rsqrt(mean(x^2) + eps) * w. {x, w, y}; a: H, y as fp16 (st_h4); f0: eps
__device__ __forceinline__ void k_norm(const Ink2Gpu::PC &p, const KB &b, const unsigned blk) {
    __shared__ float part[32], tot[1];
    const unsigned H4 = p.a[0] / 4;
    const ::float4 *x = bp<const ::float4>(b, 0) + size_t(blk) * H4, *w = bp<const ::float4>(b, 1);
    float ss = 0.0f;
    for (unsigned j = threadIdx.x; j < H4; j += blockDim.x) ss += dot4(x[j], x[j]);
    bsum<1>(&ss, part, tot);
    const float s = rsqrtf(tot[0] / float(p.a[0]) + p.f[0]);
    if (p.a[1]) {
        for (unsigned j = threadIdx.x; j < H4; j += blockDim.x) st_h4(b.p[2], size_t(blk) * H4 + j, times(scaled(x[j], s), w[j]));
        return;
    }
    ::float4 *y = bp<::float4>(b, 2) + size_t(blk) * H4;
    for (unsigned j = threadIdx.x; j < H4; j += blockDim.x) y[j] = times(scaled(x[j], s), w[j]);
}

// The step's embeddings, normalised: y[row] = e * rsqrt(mean(e^2) + eps) * w, e the table's row
// ids[row] (bf16, or f32 when a[1]), read twice (the sums, then the outputs). {table, ids, w, y}; a:
// H, f32 table; f0: eps
__device__ __forceinline__ ::float4 emb4(const void *t, size_t i4, bool f32) {
    if (f32) return static_cast<const ::float4 *>(t)[i4];
    const uint2 u = static_cast<const uint2 *>(t)[i4];
    return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u), __uint_as_float(u.y << 16),
                       __uint_as_float(u.y & 0xffff0000u));
}
__device__ __forceinline__ void k_embnorm(const Ink2Gpu::PC &p, const KB &b, const unsigned blk) {
    __shared__ float part[32], tot[1];
    const unsigned H4 = p.a[0] / 4;
    const bool f32 = p.a[1] != 0;
    const size_t r0 = size_t(bp<const int32_t>(b, 1)[blk]) * H4;
    const ::float4 *w = bp<const ::float4>(b, 2);
    float ss = 0.0f;
    for (unsigned j = threadIdx.x; j < H4; j += blockDim.x) {
        const ::float4 e = emb4(b.p[0], r0 + j, f32);
        ss += dot4(e, e);
    }
    bsum<1>(&ss, part, tot);
    const float s = rsqrtf(tot[0] / float(p.a[0]) + p.f[0]);
    ::float4 *y = bp<::float4>(b, 3) + size_t(blk) * H4;
    for (unsigned j = threadIdx.x; j < H4; j += blockDim.x) y[j] = times(scaled(emb4(b.p[0], r0 + j, f32), s), w[j]);
}

// cat[row] = [norm(h) | norm(msg)]. {h, msg, cat}; a: H, -, cat as fp16 (st_h4); f0: eps
__device__ __forceinline__ void k_gatecat(const Ink2Gpu::PC &p, const KB &b, const unsigned blk) {
    __shared__ float part[32 * 2], tot[2];
    const unsigned H4 = p.a[0] / 4;
    const ::float4 *h = bp<const ::float4>(b, 0) + size_t(blk) * H4, *g = bp<const ::float4>(b, 1) + size_t(blk) * H4;
    float ss[2] = {0.0f, 0.0f};
    for (unsigned j = threadIdx.x; j < H4; j += blockDim.x) ss[0] += dot4(h[j], h[j]), ss[1] += dot4(g[j], g[j]);
    bsum<2>(ss, part, tot);
    const float sh = rsqrtf(tot[0] / float(p.a[0]) + p.f[0]), sg = rsqrtf(tot[1] / float(p.a[0]) + p.f[0]);
    if (p.a[2]) {
        const size_t r0 = size_t(blk) * 2 * H4;
        for (unsigned j = threadIdx.x; j < H4; j += blockDim.x) st_h4(b.p[2], r0 + j, scaled(h[j], sh)), st_h4(b.p[2], r0 + H4 + j, scaled(g[j], sg));
        return;
    }
    ::float4 *cat = bp<::float4>(b, 2) + size_t(blk) * 2 * H4;
    for (unsigned j = threadIdx.x; j < H4; j += blockDim.x) cat[j] = scaled(h[j], sh), cat[H4 + j] = scaled(g[j], sg);
}

// ares_part, ares_wts and ares_mix (ink2_kernels.inc): a cluster of kAresCl blocks to a row, a
// block to a quarter of its columns and a thread to one group of 4 of them. The blocks' partial sums
// meet through distributed shared memory, added in rank order in every block (the same bits in
// each); each block then mixes its own columns from the sources it still holds. The outputs as they
// are, or (NORM) each RMS-normalised with its gain (the sums of squares met the same way). (A block
// to a row: 7.8 / 8.4 us at 8 rows, on 8 SMs.) {queries, 6 sources, 4 outputs[, 4 gains]}; a: H,
// n, nq; f0: scale[, f1: eps]. Launched as clusters (launch_own_cluster), H / 4 <= kAresCl * 1024.
constexpr unsigned kAresCl = 4;
template <bool NORM>
__device__ __forceinline__ void ares_cl(const Ink2Gpu::PC &p, const KB &b, const unsigned blk) {
    namespace cg = cooperative_groups;
    __shared__ float part[32 * 30], loc[32], tot[32], wsm[4 * 8], sq[4];
    cg::cluster_group cl = cg::this_cluster();
    const unsigned rank = cl.block_rank(), row = blk / kAresCl;
    const unsigned H4 = p.a[0] / 4, n = p.a[1], nq = p.a[2], per = (H4 + kAresCl - 1) / kAresCl, j = rank * per + threadIdx.x;
    const bool live = threadIdx.x < per && j < H4;
    const unsigned lane = threadIdx.x & 31, wb = threadIdx.x / 32, nw = (blockDim.x + 31) / 32;
    const ::float4 *qv = bp<const ::float4>(b, 0);
    ::float4 v[6];
    float a[30];
#pragma unroll
    for (int k = 0; k < 30; ++k) a[k] = 0.0f;
    if (live) {
        ::float4 qq[4];
#pragma unroll
        for (unsigned q = 0; q < 4; ++q) qq[q] = qv[size_t(min(q, nq - 1)) * H4 + j];
#pragma unroll
        for (unsigned i = 0; i < 6; ++i) {
            if (i >= n) continue;
            v[i] = bp<const ::float4>(b, 1 + i)[size_t(row) * H4 + j];
            a[i * 5] = dot4(v[i], v[i]);
#pragma unroll
            for (unsigned q = 0; q < 4; ++q) a[i * 5 + 1 + q] = dot4(v[i], qq[q]);
        }
    }
    // the block's sums of the used values: source i < n, its square and its dots with queries q < nq
#pragma unroll
    for (int k = 0; k < 30; ++k) {
        if (unsigned(k / 5) >= n || unsigned(k % 5) > nq) continue;
        float x = a[k];
        for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
        if (lane == 0) part[wb * 30 + k] = x;
    }
    __syncthreads();
    if (threadIdx.x < 30) {
        float t = 0.0f;
        for (unsigned w = 0; w < nw; ++w) t += part[w * 30 + threadIdx.x];
        loc[threadIdx.x] = t;
    }
    cl.sync();  // every block's sums written
    if (threadIdx.x < 30) {
        float t = 0.0f;
        for (unsigned r = 0; r < kAresCl; ++r) t += cl.map_shared_rank(loc, r)[threadIdx.x];
        tot[threadIdx.x] = t;
    }
    __syncthreads();
    if (threadIdx.x < nq) {
        float lg[6], rm[6], mx = -INFINITY, sum = 0.0f;
        for (unsigned i = 0; i < n; ++i) {
            rm[i] = rsqrtf(tot[i * 5] / float(p.a[0]) + 1e-6f);
            lg[i] = tot[i * 5 + 1 + threadIdx.x] * rm[i] * p.f[0];
            mx = fmaxf(mx, lg[i]);
        }
        for (unsigned i = 0; i < n; ++i) lg[i] = expf(lg[i] - mx), sum += lg[i];
        for (unsigned i = 0; i < n; ++i) wsm[threadIdx.x * 8 + i] = lg[i] / sum * rm[i];
    }
    __syncthreads();
    ::float4 o[4];
#pragma unroll
    for (unsigned q = 0; q < 4; ++q) o[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (live) {
#pragma unroll
        for (unsigned i = 0; i < 6; ++i) {
            if (i >= n) continue;
#pragma unroll
            for (unsigned q = 0; q < 4; ++q) {
                const float w = wsm[min(q, nq - 1) * 8 + i];
                o[q].x += w * v[i].x, o[q].y += w * v[i].y, o[q].z += w * v[i].z, o[q].w += w * v[i].w;
            }
        }
    }
    if constexpr (NORM) {  // the sums of squares, met as above
        float ss[4];
#pragma unroll
        for (unsigned q = 0; q < 4; ++q) ss[q] = dot4(o[q], o[q]);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            float x = ss[q];
            for (int s = 16; s > 0; s >>= 1) x += __shfl_xor_sync(0xffffffffu, x, s);
            if (lane == 0) part[wb * 30 + q] = x;  // (part is free: its sums are in loc)
        }
        __syncthreads();
        if (threadIdx.x < 4) {
            float t = 0.0f;
            for (unsigned w = 0; w < nw; ++w) t += part[w * 30 + threadIdx.x];
            sq[threadIdx.x] = t;
        }
        cl.sync();
        float r[4];
#pragma unroll
        for (unsigned q = 0; q < 4; ++q) {
            float t = 0.0f;
            for (unsigned k = 0; k < kAresCl; ++k) t += cl.map_shared_rank(sq, k)[q];
            r[q] = rsqrtf(t / float(p.a[0]) + p.f[1]);
        }
#pragma unroll
        for (unsigned q = 0; q < 4; ++q) o[q] = times(scaled(o[q], r[q]), live ? bp<const ::float4>(b, 11 + min(q, nq - 1))[j] : o[q]);
    }
    cl.sync();  // the other blocks are done reading this one's shared memory (the stores after it: a
                // cluster barrier's release waits for the stores before it)
    if (live)
        for (unsigned q = 0; q < nq; ++q) {
            if (NORM && p.a[4]) st_h4(b.p[7 + q], size_t(row) * H4 + j, o[q]);  // (a[4]: the normalised outputs as fp16)
            else bp<::float4>(b, 7 + q)[size_t(row) * H4 + j] = o[q];
        }
}
// The hidden stream's short conv fused with the next AttnRes mix (sconvh, then ares / aresn), as
// vLLM's conv_mix: a cluster of kAresCl blocks to a segment, a block to a quarter of the columns and a
// thread to 4 of them, which convolves the segment's rows in turn (sconvh's window in registers: x,
// the optional add, the history, a rejected draft's rows, the tails of pages the step ends), and after
// each row mixes [blocks..., the row just made] with the queries as ares_cl does (the sums met through
// distributed shared memory, in rank order). {x, y, taps, add, hist, segs, undo, ends, tails,
// queries, blocks 0-4, outputs 0-2, gains 0-2}; a: H, K (<= 4), slot stride, state offset, add, save,
// undo stride, undo offset, U, kx, ends, blocks (<= 5), nq (<= 3), norm, the normalised mixes as fp16
// (st_h4); f0: the conv's norm, f1: the mix's scale, f2: eps
// v[0 .. 32) of every lane: lane l returns the warp's sum of v[l] (31 shuffles, not 32 x 5)
__device__ __forceinline__ float wsum32(float (&v)[32]) {
    const unsigned lane = threadIdx.x & 31;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const bool up = lane & o;
#pragma unroll
        for (int i = 0; i < o; ++i) {
            const float send = up ? v[i] : v[i + o], keep = up ? v[i + o] : v[i];
            v[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
        }
    }
    return v[0];
}
// GRAM (one query): the sources' pairwise dots join the first sums, so the mix's norm is w^T G w and
// needs no second cluster barrier; the block's sums by wsum32
template <unsigned NQ, unsigned CL = kAresCl, bool GRAM = false>  // queries: 1, or 3 (a[12] <= NQ); blocks a cluster
__device__ __forceinline__ void convmix_q(const Ink2Gpu::PC &p, const KB &b, const unsigned blk) {
    namespace cg = cooperative_groups;
    static_assert(!GRAM || NQ == 1, "the Gram sums: one query");
    constexpr unsigned KM = 4, NS = 6, NV = GRAM ? 32 : NS * (1 + NQ);  // window rows at most (the graph checks K); sources; sums a row (a square and NQ dots each[, the pairs' dots])
    __shared__ float part[32 * NV], loc[NV], tots[NV], wsm[NQ * 8], sq[NQ];
    cg::cluster_group cl = cg::this_cluster();
    const unsigned rank = cl.block_rank(), seg = blk / CL;
    const unsigned H = p.a[0], H4 = H / 4, per = (H4 + CL - 1) / CL, c4 = rank * per + threadIdx.x;
    const bool live = threadIdx.x < per && c4 < H4;
    const unsigned K = p.a[1], K1 = K - 1, nb = p.a[11], nq = p.a[12], ns = nb + 1;
    const unsigned lane = threadIdx.x & 31, wb = threadIdx.x / 32, nw = (blockDim.x + 31) / 32;
    const unsigned *sg = bp<const unsigned>(b, 5) + 4 * size_t(seg);
    const unsigned slot = sg[0], first = sg[1], n = sg[2];
    const ::float4 *x = bp<const ::float4>(b, 0), *taps = bp<const ::float4>(b, 2), *add = bp<const ::float4>(b, 3);
    ::float4 *y = bp<::float4>(b, 1), *hist = bp<::float4>(b, 4) + (size_t(slot) * p.a[2] + p.a[3]) / 4;
    const bool ad = p.a[4] != 0, save = p.a[5] != 0 && n >= 2, norm = p.a[13] != 0;
    const unsigned kx = p.a[9], ne = p.a[10];
    ::float4 tp[KM], win[KM], qq[NQ];
    ::float4 *undo = nullptr;
    unsigned m = 0, r0 = 0, et[4], ep[4], nt = 0;
    if (live) {
#pragma unroll
        for (unsigned j = 0; j < KM; ++j) {
            tp[j] = j < K ? taps[j * H4 + c4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            win[j] = j < K1 ? hist[j * H4 + c4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
#pragma unroll
        for (unsigned q = 0; q < NQ; ++q) qq[q] = bp<const ::float4>(b, 9)[size_t(min(q, nq - 1)) * H4 + c4];
        if (save) {
            undo = bp<::float4>(b, 6) + (size_t(slot) * p.a[6] + p.a[7]) / 4;
            m = min(n, p.a[8]) + K1, r0 = n + K1 - m;
#pragma unroll
            for (unsigned j = 0; j < KM; ++j)
                if (j < K1 && j >= r0) undo[(j - r0) * H4 + c4] = win[j];
        }
        for (unsigned e = 0; e < ne && nt < 4; ++e) {
            const unsigned *en = bp<const unsigned>(b, 7) + 4 * size_t(e);
            if (en[0] == slot && en[1] == first) et[nt] = en[2] - first, ep[nt] = en[3], ++nt;
        }
    }
    for (unsigned t = 0; t < n; ++t) {
        const size_t row = first + t;
        ::float4 v[NS];  // the row's sources: the blocks, then the conv's output
        ::float4 yo = make_float4(0.0f, 0.0f, 0.0f, 0.0f), oq[NQ];  // the row's stores, after its last cluster barrier
        float a[NV];
#pragma unroll
        for (unsigned k = 0; k < NV; ++k) a[k] = 0.0f;
        if (live) {
            // the row's loads issued together (the experts' kx rows, add, the blocks), then used
            ::float4 xr[8], av = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const unsigned nx = kx ? kx : 1;
#pragma unroll
            for (unsigned j = 0; j < 8; ++j)
                if (j < nx) xr[j] = x[(kx ? row * kx + j : row) * H4 + c4];
            if (ad) av = add[row * H4 + c4];
#pragma unroll
            for (unsigned i = 0; i < NS - 1; ++i)
                if (i < nb) v[i] = bp<const ::float4>(b, 10 + i)[row * H4 + c4];
            ::float4 xv = xr[0];
            if (kx) {  // summed in order from zero, as moe_reduce sums them (the same bits)
                xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
                for (unsigned j = 0; j < 8; ++j)
                    if (j < kx) xv.x = xv.x + xr[j].x, xv.y = xv.y + xr[j].y, xv.z = xv.z + xr[j].z, xv.w = xv.w + xr[j].w;
            }
#pragma unroll
            for (unsigned j = 0; j < KM; ++j)
                if (j == K1) win[j] = xv;
            ::float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (unsigned j = 0; j < KM; ++j) {
                if (j >= K) continue;
                const ::float4 u = win[j], w = tp[j];
                o.x += w.x * u.x, o.y += w.y * u.y, o.z += w.z * u.z, o.w += w.w * u.w;
            }
            o.x = (o.x + xv.x) * p.f[0], o.y = (o.y + xv.y) * p.f[0], o.z = (o.z + xv.z) * p.f[0], o.w = (o.w + xv.w) * p.f[0];
            if (ad) o.x += av.x, o.y += av.y, o.z += av.z, o.w += av.w;
            yo = o;  // (stored after the row's last cluster barrier: a barrier's release waits for stores)
            if (save && K1 + t >= r0) undo[(K1 + t - r0) * H4 + c4] = xv;
#pragma unroll
            for (unsigned j = 0; j + 1 < KM; ++j)
                if (j < K1) win[j] = win[j + 1];
            for (unsigned e = 0; e < nt; ++e)
                if (et[e] == t) {
                    ::float4 *tl = bp<::float4>(b, 8) + (size_t(ep[e]) * p.a[2] + p.a[3]) / 4;
#pragma unroll
                    for (unsigned j = 0; j < KM; ++j)
                        if (j < K1) tl[j * H4 + c4] = win[j];
                }
#pragma unroll
            for (unsigned i = 0; i < NS; ++i) {
                if (i > nb) continue;
                if (i == nb) v[i] = o;
                a[i * (1 + NQ)] = dot4(v[i], v[i]);
#pragma unroll
                for (unsigned q = 0; q < NQ; ++q) a[i * (1 + NQ) + 1 + q] = dot4(v[i], qq[q]);
            }
            if constexpr (GRAM) {  // pair (i, j), i < j: index NS (1 + NQ) + its rank
                unsigned k = NS * (1 + NQ);
#pragma unroll
                for (unsigned i = 0; i < NS; ++i)
#pragma unroll
                    for (unsigned j = i + 1; j < NS; ++j, ++k)
                        if (j <= nb) a[k] = dot4(v[i], v[j]);
            }
        }
        // the block's sums of the used values, then the cluster's (rank order)
        if constexpr (GRAM) {
            part[wb * NV + lane] = wsum32(a);
        } else {
#pragma unroll
            for (unsigned k = 0; k < NV; ++k) {
                if (k / (1 + NQ) >= ns || k % (1 + NQ) > nq) continue;
                float s = a[k];
                for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
                if (lane == 0) part[wb * NV + k] = s;
            }
        }
        __syncthreads();
        if (threadIdx.x < NV) {
            float s = 0.0f;
            for (unsigned w = 0; w < nw; ++w) s += part[w * NV + threadIdx.x];
            loc[threadIdx.x] = s;
        }
        cl.sync();
        if (threadIdx.x < NV) {
            float s = 0.0f;
            for (unsigned r = 0; r < CL; ++r) s += cl.map_shared_rank(loc, r)[threadIdx.x];
            tots[threadIdx.x] = s;
        }
        __syncthreads();
        if (threadIdx.x < nq) {
            float lg[NS], rm[NS], mx = -INFINITY, sum = 0.0f;  // (loops unrolled: the arrays stay in registers)
#pragma unroll
            for (unsigned i = 0; i < NS; ++i) {
                if (i >= ns) continue;
                rm[i] = rsqrtf(tots[i * (1 + NQ)] / float(H) + 1e-6f);
                lg[i] = tots[i * (1 + NQ) + 1 + threadIdx.x] * rm[i] * p.f[1];
                mx = fmaxf(mx, lg[i]);
            }
#pragma unroll
            for (unsigned i = 0; i < NS; ++i)
                if (i < ns) lg[i] = expf(lg[i] - mx), sum += lg[i];
#pragma unroll
            for (unsigned i = 0; i < NS; ++i)
                if (i < ns) wsm[threadIdx.x * 8 + i] = lg[i] / sum * rm[i];
            if constexpr (GRAM) {  // |sum_i w_i v_i|^2 = sum_ij w_i w_j <v_i, v_j>
                float w[NS], s2 = 0.0f;
#pragma unroll
                for (unsigned i = 0; i < NS; ++i) w[i] = i < ns ? lg[i] / sum * rm[i] : 0.0f;
                unsigned k = NS * (1 + NQ);
#pragma unroll
                for (unsigned i = 0; i < NS; ++i) {
                    if (i < ns) s2 += w[i] * w[i] * tots[i * (1 + NQ)];
#pragma unroll
                    for (unsigned j = i + 1; j < NS; ++j, ++k)
                        if (j < ns) s2 += 2.0f * w[i] * w[j] * tots[k];
                }
                sq[0] = rsqrtf(fmaxf(s2, 0.0f) / float(H) + p.f[2]);
            }
        }
        __syncthreads();
        ::float4 o[NQ];
#pragma unroll
        for (unsigned q = 0; q < NQ; ++q) o[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (live) {
#pragma unroll
            for (unsigned i = 0; i < NS; ++i) {
                if (i > nb) continue;
#pragma unroll
                for (unsigned q = 0; q < NQ; ++q) {
                    const float w = wsm[min(q, nq - 1) * 8 + i];
                    o[q].x += w * v[i].x, o[q].y += w * v[i].y, o[q].z += w * v[i].z, o[q].w += w * v[i].w;
                }
            }
        }
        if (GRAM && norm) {
            if (live) oq[0] = times(scaled(o[0], sq[0]), bp<const ::float4>(b, 18)[c4]);
        } else if (norm) {
            float ss[NQ];
#pragma unroll
            for (unsigned q = 0; q < NQ; ++q) ss[q] = dot4(o[q], o[q]);
            __syncthreads();  // (part is reused)
#pragma unroll
            for (unsigned q = 0; q < NQ; ++q) {
                float s = ss[q];
                for (int sh = 16; sh > 0; sh >>= 1) s += __shfl_xor_sync(0xffffffffu, s, sh);
                if (lane == 0) part[wb * NV + q] = s;
            }
            __syncthreads();
            if (threadIdx.x < NQ) {
                float s = 0.0f;
                for (unsigned w = 0; w < nw; ++w) s += part[w * NV + threadIdx.x];
                sq[threadIdx.x] = s;
            }
            cl.sync();
            float r[NQ];
#pragma unroll
            for (unsigned q = 0; q < NQ; ++q) {
                float s = 0.0f;
                for (unsigned k = 0; k < CL; ++k) s += cl.map_shared_rank(sq, k)[q];
                r[q] = rsqrtf(s / float(H) + p.f[2]);
            }
            if (live)
#pragma unroll
                for (unsigned q = 0; q < NQ; ++q) oq[q] = times(scaled(o[q], r[q]), bp<const ::float4>(b, 18 + min(q, nq - 1))[c4]);
        } else {
#pragma unroll
            for (unsigned q = 0; q < NQ; ++q) oq[q] = o[q];
        }
        cl.sync();  // the other blocks are done with this one's sums before the next row's
        if (live) {
            y[row * H4 + c4] = yo;
#pragma unroll
            for (unsigned q = 0; q < NQ; ++q) {
                if (q >= nq) continue;
                if (norm && p.a[14]) st_h4(b.p[15 + q], size_t(row) * H4 + c4, oq[q]);  // (a[14]: the normalised mixes as fp16)
                else bp<::float4>(b, 15 + q)[row * H4 + c4] = oq[q];
            }
        }
    }
    if (live)
#pragma unroll
        for (unsigned j = 0; j < KM; ++j)
            if (j < K1) hist[j * H4 + c4] = win[j];
}
__device__ __forceinline__ void k_convmix1(const Ink2Gpu::PC &p, const KB &b, const unsigned blk) { convmix_q<1>(p, b, blk); }
__device__ __forceinline__ void k_convmix1g(const Ink2Gpu::PC &p, const KB &b, const unsigned blk) { convmix_q<1, kAresCl, true>(p, b, blk); }
__device__ __forceinline__ void k_convmix3(const Ink2Gpu::PC &p, const KB &b, const unsigned blk) { convmix_q<3>(p, b, blk); }
__device__ __forceinline__ void k_ares(const Ink2Gpu::PC &p, const KB &b, const unsigned blk) { ares_cl<false>(p, b, blk); }
__device__ __forceinline__ void k_aresn(const Ink2Gpu::PC &p, const KB &b, const unsigned blk) { ares_cl<true>(p, b, blk); }
// ares / aresn a warp to a row (aresb, aresnb: steps of many rows, prompt chunks), 8 rows a block of 256: the
// row's sums over the lanes' columns (each source's square, its dots with the queries, and with NORM its dots
// with the other sources), met by shuffles; the weights as ares_cl makes them; with NORM each output's norm
// from those sums (|sum_i w_i v_i|^2 = sum_ij w_i w_j <v_i, v_j>, as convmix1g); then the mix, the row's
// sources read a second time. (A block of H / 4 threads to a row held ~1 block an SM: latency-bound at ~4x
// its bytes.) Buffers and parameters as ares_cl's, a[3]: the rows, a[4] (NORM): the outputs as fp16 (st_h4).
__host__ __device__ constexpr int ares_g(int i, int k) { return i * 6 - i * (i + 1) / 2 + (k - i - 1); }  // (i < k < 6)
template <bool NORM>
__device__ __forceinline__ void ares_w(const Ink2Gpu::PC &p, const KB &b, const unsigned blk) {
    constexpr int NS = 6, NQ = 4, NG = NS * (NS - 1) / 2;
    const unsigned lane = threadIdx.x & 31, row = blk * (blockDim.x / 32) + (threadIdx.x >> 5);
    const unsigned H4 = p.a[0] / 4, n = p.a[1], nq = p.a[2];
    if (row >= p.a[3]) return;
    const ::float4 *qv = bp<const ::float4>(b, 0);
    float ss[NS], dq[NQ][NS], gm[NG];
#pragma unroll
    for (int i = 0; i < NS; ++i) {
        ss[i] = 0.0f;
#pragma unroll
        for (int q = 0; q < NQ; ++q) dq[q][i] = 0.0f;
    }
#pragma unroll
    for (int k = 0; k < NG; ++k) gm[k] = 0.0f;
    for (unsigned j = lane; j < H4; j += 32) {
        ::float4 v[NS];
#pragma unroll
        for (int i = 0; i < NS; ++i)
            if (unsigned(i) < n) v[i] = bp<const ::float4>(b, 1 + i)[size_t(row) * H4 + j];
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            if (unsigned(q) >= nq) continue;
            const ::float4 qq = qv[size_t(q) * H4 + j];
#pragma unroll
            for (int i = 0; i < NS; ++i)
                if (unsigned(i) < n) dq[q][i] += dot4(v[i], qq);
        }
#pragma unroll
        for (int i = 0; i < NS; ++i) {
            if (unsigned(i) >= n) continue;
            ss[i] += dot4(v[i], v[i]);
            if constexpr (NORM) {
#pragma unroll
                for (int k = i + 1; k < NS; ++k)
                    if (unsigned(k) < n) gm[ares_g(i, k)] += dot4(v[i], v[k]);
            }
        }
    }
    auto red = [](float &x) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    };
#pragma unroll
    for (int i = 0; i < NS; ++i) {
        if (unsigned(i) >= n) continue;
        red(ss[i]);
#pragma unroll
        for (int q = 0; q < NQ; ++q)
            if (unsigned(q) < nq) red(dq[q][i]);
        if constexpr (NORM) {
#pragma unroll
            for (int k = i + 1; k < NS; ++k)
                if (unsigned(k) < n) red(gm[ares_g(i, k)]);
        }
    }
    float w[NQ][NS], r[NQ];
    float rm[NS];
#pragma unroll
    for (int i = 0; i < NS; ++i) rm[i] = unsigned(i) < n ? rsqrtf(ss[i] / float(p.a[0]) + 1e-6f) : 0.0f;
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        float lg[NS], mx = -INFINITY, sum = 0.0f;
#pragma unroll
        for (int i = 0; i < NS; ++i) {
            lg[i] = unsigned(i) < n ? dq[q][i] * rm[i] * p.f[0] : -INFINITY;
            mx = fmaxf(mx, lg[i]);
        }
#pragma unroll
        for (int i = 0; i < NS; ++i)
            if (unsigned(i) < n) lg[i] = expf(lg[i] - mx), sum += lg[i];
#pragma unroll
        for (int i = 0; i < NS; ++i) w[q][i] = unsigned(i) < n ? lg[i] / sum * rm[i] : 0.0f;
        r[q] = 1.0f;
        if constexpr (NORM) {
            float s2 = 0.0f;
#pragma unroll
            for (int i = 0; i < NS; ++i) {
                if (unsigned(i) >= n) continue;
                s2 += w[q][i] * w[q][i] * ss[i];
#pragma unroll
                for (int k = i + 1; k < NS; ++k)
                    if (unsigned(k) < n) s2 += 2.0f * w[q][i] * w[q][k] * gm[ares_g(i, k)];
            }
            r[q] = rsqrtf(fmaxf(s2, 0.0f) / float(p.a[0]) + p.f[1]);
        }
    }
    for (unsigned j = lane; j < H4; j += 32) {
        ::float4 v[NS];
#pragma unroll
        for (int i = 0; i < NS; ++i)
            if (unsigned(i) < n) v[i] = bp<const ::float4>(b, 1 + i)[size_t(row) * H4 + j];
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            if (unsigned(q) >= nq) continue;
            ::float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int i = 0; i < NS; ++i)
                if (unsigned(i) < n) o.x += w[q][i] * v[i].x, o.y += w[q][i] * v[i].y, o.z += w[q][i] * v[i].z, o.w += w[q][i] * v[i].w;
            if constexpr (NORM) o = times(scaled(o, r[q]), bp<const ::float4>(b, 11 + q)[j]);
            if (NORM && p.a[4]) st_h4(b.p[7 + q], size_t(row) * H4 + j, o);  // (a[4]: the normalised outputs as fp16)
            else bp<::float4>(b, 7 + q)[size_t(row) * H4 + j] = o;
        }
    }
}
__device__ __forceinline__ void k_aresb(const Ink2Gpu::PC &p, const KB &b, const unsigned blk) { ares_w<false>(p, b, blk); }
__device__ __forceinline__ void k_aresnb(const Ink2Gpu::PC &p, const KB &b, const unsigned blk) { ares_w<true>(p, b, blk); }

// route_rank, route_wt and pairs (ink2_kernels.inc). {logits, bias, idx, wt, ita, itb}; a: E, k,
// with the pairs; f0: scale. A thread an expert (E <= 1024, k <= 32).
__device__ __forceinline__ void k_route(const Ink2Gpu::PC &p, const KB &b, const unsigned blk) {
    __shared__ float sc[1024], ch[32];
    const unsigned E = p.a[0], k = p.a[1], row = blk, e = threadIdx.x;
    const float *lg = bp<const float>(b, 0) + size_t(row) * E, *bias = bp<const float>(b, 1);
    float mine = 0.0f;
    if (e < E) mine = sigm(lg[e]), sc[e] = mine + bias[e];
    __syncthreads();
    if (e < E) {
        const float me = sc[e];
        unsigned rank = 0;
        for (unsigned o = 0; o < E; ++o) {
            const float so = sc[o];
            rank += (so > me || (so == me && o < e)) ? 1u : 0u;
        }
        if (rank < k) {
            const unsigned g = row * k + rank;
            bp<unsigned>(b, 2)[g] = e, ch[rank] = mine;
            if (p.a[2] != 0) {
                unsigned *ita = bp<unsigned>(b, 4) + 4 * size_t(g), *itb = bp<unsigned>(b, 5) + 4 * size_t(g);
                ita[0] = e, ita[1] = row, ita[2] = g, ita[3] = 1;
                itb[0] = e, itb[1] = g, itb[2] = g, itb[3] = 1;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < k) {
        float sum = 1e-20f;
        for (unsigned j = 0; j < k; ++j) sum += ch[j];
        bp<float>(b, 3)[row * k + threadIdx.x] = ch[threadIdx.x] / sum * p.f[0];
    }
}

// qpost and relpost (ink2_kernels.inc): a head's elements times their scales, clipped to norm f0,
// grown with the position. {in, scales, tau, out}; a: W (a head's width), G, Hq, N, use tau, in
// place. A thread to 4 elements (Hq W / 4 <= 1024).
__device__ __forceinline__ void k_headclip(const Ink2Gpu::PC &p, const KB &b, const unsigned blk) {
    __shared__ float sm[1024];
    const unsigned W4 = p.a[0] / 4, G = p.a[1], Hq = p.a[2], N = p.a[3], row = blk;
    const unsigned hq = threadIdx.x / W4, i = threadIdx.x % W4;
    const bool live = hq < Hq;
    const size_t base = (size_t(row) * Hq + hq) * W4;
    ::float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (live) {
        v = times(bp<const ::float4>(b, 0)[base + i], bp<const ::float4>(b, 1)[hq * W4 + i]);
        sm[threadIdx.x] = dot4(v, v);
    }
    __syncthreads();
    if (!live) return;
    float ss = 0.0f;
    for (unsigned j = 0; j < W4; ++j) ss += sm[hq * W4 + j];
    float s = fminf(1.0f, p.f[0] / (sqrtf(ss) + 1e-6f));
    if (p.a[4] != 0) s *= bp<const float>(b, 2)[row];
    const size_t ob = p.a[5] != 0 ? base : (size_t(hq / G) * N * G + size_t(row) * G + hq % G) * W4;
    bp<::float4>(b, 3)[ob + i] = scaled(v, s);
}

// kvstore (ink2_kernels.inc). {src, pool, rowinfo, pt}; a: D, Hk, page, maxp, mode; f0. A thread
// to 4 elements (Hk D / 4 <= 1024).
// a cache pool's 4-element vector i, as float4: f32 pools, or half (the 16-bit pools)
__device__ __forceinline__ ::float4 kv_ld4(const float *p, size_t i) { return reinterpret_cast<const ::float4 *>(p)[i]; }
__device__ __forceinline__ ::float4 kv_ld4(const __half *p, size_t i) {
    const ::uint2 u = reinterpret_cast<const ::uint2 *>(p)[i];
    const ::float2 a = __half22float2(*reinterpret_cast<const __half2 *>(&u.x)), c = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
    return make_float4(a.x, a.y, c.x, c.y);
}
__device__ __forceinline__ void kv_st4(float *p, size_t i, ::float4 v) { reinterpret_cast<::float4 *>(p)[i] = v; }
__device__ __forceinline__ void kv_st4(__half *p, size_t i, ::float4 v) {
    const __half2 a = __floats2half2_rn(v.x, v.y), c = __floats2half2_rn(v.z, v.w);
    reinterpret_cast<::uint2 *>(p)[i] = make_uint2(*reinterpret_cast<const unsigned *>(&a), *reinterpret_cast<const unsigned *>(&c));
}
template <class KVT>
__device__ __forceinline__ void k_kvput(const Ink2Gpu::PC &p, const KB &b, const unsigned blk) {
    __shared__ float sm[1024];
    const unsigned D4 = p.a[0] / 4, Hk = p.a[1], row = blk, kh = threadIdx.x / D4, i = threadIdx.x % D4;
    const bool live = kh < Hk;
    ::float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (live) {
        v = bp<const ::float4>(b, 0)[(size_t(row) * Hk + kh) * D4 + i];
        sm[threadIdx.x] = dot4(v, v);
    }
    __syncthreads();
    if (!live) return;
    float ss = 0.0f;
    for (unsigned j = 0; j < D4; ++j) ss += sm[kh * D4 + j];
    const float s = p.a[4] == 0 ? fminf(1.0f, p.f[0] / (sqrtf(ss) + 1e-6f)) : rsqrtf(ss / float(p.a[0]) + p.f[0]);
    const unsigned *ri = bp<const unsigned>(b, 2) + 4 * size_t(row);
    const unsigned slot = ri[0], pos = ri[1], page = p.a[2];
    const size_t ob = ((size_t(unsigned(bp<const int>(b, 3)[slot * p.a[3] + pos / page])) * Hk + kh) * page + pos % page) * D4;
    kv_st4(bp<KVT>(b, 1), ob + i, scaled(v, s));
}

// hist_save (ink2_kernels.inc), a block to (segment, saved row): {x, hist, segs, undo}; a: C, K,
// slot stride, state offset, undo stride, undo offset, U
__device__ __forceinline__ void k_histsave(const Ink2Gpu::PC &p, const KB &b, const unsigned blk) {
    const unsigned C4 = p.a[0] / 4, K1 = p.a[1] - 1, M = p.a[6] + K1, seg = blk / M, j = blk % M;
    const unsigned *sg = bp<const unsigned>(b, 2) + 4 * size_t(seg);
    const unsigned first = sg[1], n = sg[2];
    if (n < 2) return;
    const unsigned m = min(n, p.a[6]) + K1, row = n + K1 - m + j;
    if (j >= m) return;
    const size_t hb = (size_t(sg[0]) * p.a[2] + p.a[3]) / 4, ub = (size_t(sg[0]) * p.a[4] + p.a[5]) / 4;
    const ::float4 *src = row >= K1 ? bp<const ::float4>(b, 0) + size_t(first + row - K1) * C4 : bp<const ::float4>(b, 1) + hb + size_t(row) * C4;
    ::float4 *dst = bp<::float4>(b, 3) + ub + size_t(j) * C4;
    for (unsigned c = threadIdx.x; c < C4; c += blockDim.x) dst[c] = src[c];
}

// every thread's v[0 .. nv) summed over the block into tot, nv <= 64 known only at run time
// (part: [32][64])
__device__ __forceinline__ void bsum_n(const float (&v)[64], unsigned nv, float *part, float *tot) {
    const unsigned lane = threadIdx.x & 31, wb = threadIdx.x / 32, nw = blockDim.x / 32;
#pragma unroll
    for (unsigned k = 0; k < 64; ++k) {
        if (k >= nv) break;
        float x = v[k];
        for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
        if (lane == 0) part[wb * 64 + k] = x;
    }
    __syncthreads();
    if (threadIdx.x < nv) {
        float t = 0.0f;
        for (unsigned w = 0; w < nw; ++w) t += part[w * 64 + threadIdx.x];
        tot[threadIdx.x] = t;
    }
    __syncthreads();
}
__device__ __forceinline__ ::float4 bf4(::uint2 u) {
    return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xFFFF0000u), __uint_as_float(u.y << 16),
                       __uint_as_float(u.y & 0xFFFF0000u));
}

// ---- a gate in two kernels (steps of up to 16 rows) ----------------------------------------------
// The graph's five (gate_cat, the down matrix, toact, the forget and gain matrices, gate_fin), each
// a few microseconds of launch for a few of work; gates of a layer visit are independent, so their
// two kernels each go in one launch.
// g[row][r] = c_down[r] . [norm(h[row]) | norm(msg[row])]: a block to r, the matrix row (bf16, 2H
// values) read once for the step's rows, the norms from the same pass over h and msg. (On tensor
// cores, a block to 256 columns met by a count: 21.6 us at 8 rows against 11.9; a block to 4 matrix
// rows: slower, fewer blocks; H / 4 threads a block: more registers than a launch of them gets.)
// {h, msg, c_down, g}; a: H, R, N (<= 16); f0: eps
__device__ __forceinline__ void k_gatedn(const Ink2Gpu::PC &p, const KB &b, const unsigned blk) {
    __shared__ float part[32 * 64], tot[64];
    const unsigned H = p.a[0], H4 = H / 4, R = p.a[1], N = p.a[2], r = blk;
    const ::float4 *h = bp<const ::float4>(b, 0), *m = bp<const ::float4>(b, 1);
    const ::uint2 *w = bp<const ::uint2>(b, 2) + size_t(r) * 2 * H4;
    float a[64];  // per row: h . w_h, msg . w_m, h . h, msg . msg
#pragma unroll
    for (int k = 0; k < 64; ++k) a[k] = 0.0f;
    for (unsigned j = threadIdx.x; j < H4; j += blockDim.x) {
        const ::float4 fh = bf4(w[j]), fm = bf4(w[H4 + j]);
        // the rows in batches of 8, each batch's loads issued before any is used (one load waited
        // for at a time was ~half the kernel: ncu long-scoreboard stalls 10 an instruction)
#pragma unroll
        for (unsigned n0 = 0; n0 < 16; n0 += 8) {
            if (n0 >= N) break;
            ::float4 hv[8], mv[8];
#pragma unroll
            for (unsigned q = 0; q < 8; ++q)
                if (n0 + q < N) hv[q] = h[size_t(n0 + q) * H4 + j], mv[q] = m[size_t(n0 + q) * H4 + j];
#pragma unroll
            for (unsigned q = 0; q < 8; ++q) {
                if (n0 + q >= N) continue;
                const unsigned n = n0 + q;
                a[4 * n] += dot4(fh, hv[q]), a[4 * n + 1] += dot4(fm, mv[q]), a[4 * n + 2] += dot4(hv[q], hv[q]), a[4 * n + 3] += dot4(mv[q], mv[q]);
            }
        }
    }
    bsum_n(a, 4 * N, part, tot);
    if (threadIdx.x < N) {
        const unsigned n = threadIdx.x;
        const float sh = rsqrtf(tot[4 * n + 2] / float(H) + p.f[0]), sm = rsqrtf(tot[4 * n + 3] / float(H) + p.f[0]);
        bp<float>(b, 3)[size_t(n) * R + r] = sh * tot[4 * n] + sm * tot[4 * n + 1];
    }
}
// out = (1 - tanh(c_forget g)) h + tanh(c_gain g) msg (c_forget, c_gain [H][R] bf16, R <= 64 and a
// multiple of 8): a thread to a matrix row, its R values of both matrices in loads of eight, the
// step's rows' g from shared memory (every thread reading the same word). (A warp to 8 rows and a
// lane to 2 of a row's R values, the dots met by shuffles: 15.3 us at 8 rows.) {g, c_forget,
// c_gain, h, msg, out}; a: H, R, N (<= 16)
__device__ __forceinline__ void k_gateup(const Ink2Gpu::PC &p, const KB &b, const unsigned blk) {
    __shared__ __align__(16) float gs[16 * 64];
    const unsigned H = p.a[0], R = p.a[1], N = p.a[2];
    const float *g = bp<const float>(b, 0), *h = bp<const float>(b, 3), *m = bp<const float>(b, 4);
    for (unsigned i = threadIdx.x; i < N * R; i += blockDim.x) gs[i] = g[i];
    __syncthreads();
    const unsigned i = blk * blockDim.x + threadIdx.x;
    if (i >= H) return;
    const ::uint4 *wf = bp<const ::uint4>(b, 1) + size_t(i) * (R / 8), *wg = bp<const ::uint4>(b, 2) + size_t(i) * (R / 8);
    // every load issued before any is used: the row's weights, then h and msg at it (one at a time
    // they were the kernel's stalls)
    ::uint4 wfv[8], wgv[8];
#pragma unroll
    for (unsigned c = 0; c < 8; ++c)
        if (c < R / 8) wfv[c] = wf[c], wgv[c] = wg[c];
    float hv[16], mv[16];
#pragma unroll
    for (unsigned n = 0; n < 16; ++n)
        if (n < N) hv[n] = h[size_t(n) * H + i], mv[n] = m[size_t(n) * H + i];
    float pf[16], pg[16];
#pragma unroll
    for (int n = 0; n < 16; ++n) pf[n] = pg[n] = 0.0f;
#pragma unroll
    for (unsigned c = 0; c < 8; ++c) {
        if (c >= R / 8) break;
        const ::uint4 u = wfv[c], v = wgv[c];
        const unsigned uu[4] = {u.x, u.y, u.z, u.w}, vv[4] = {v.x, v.y, v.z, v.w};
        float f[8], q[8];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            f[2 * k] = __uint_as_float(uu[k] << 16), f[2 * k + 1] = __uint_as_float(uu[k] & 0xFFFF0000u);
            q[2 * k] = __uint_as_float(vv[k] << 16), q[2 * k + 1] = __uint_as_float(vv[k] & 0xFFFF0000u);
        }
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            if (n >= int(N)) break;
            const ::float4 x0 = *reinterpret_cast<const ::float4 *>(gs + n * R + 8 * c), x1 = *reinterpret_cast<const ::float4 *>(gs + n * R + 8 * c + 4);
            pf[n] += (f[0] * x0.x + f[1] * x0.y) + (f[2] * x0.z + f[3] * x0.w) + (f[4] * x1.x + f[5] * x1.y) + (f[6] * x1.z + f[7] * x1.w);
            pg[n] += (q[0] * x0.x + q[1] * x0.y) + (q[2] * x0.z + q[3] * x0.w) + (q[4] * x1.x + q[5] * x1.y) + (q[6] * x1.z + q[7] * x1.w);
        }
    }
#pragma unroll
    for (int n = 0; n < 16; ++n) {
        if (n >= int(N)) break;
        bp<float>(b, 5)[size_t(n) * H + i] = (1.0f - tanhf(pf[n])) * hv[n] + tanhf(pg[n]) * mv[n];
    }
}

// gate_fin and the RMS norm after it in one (as vLLM's blend_rms_norm): out = norm((1 - tanh(f)) h +
// tanh(gn) msg) * gain, a block a row, a thread to 4 columns. {f, gn, h, msg, gain, out}; a: H; f0: eps
__device__ __forceinline__ void k_gatefn(const Ink2Gpu::PC &p, const KB &b, const unsigned blk) {
    __shared__ float part[32], tot[1];
    const unsigned H4 = p.a[0] / 4, row = blk, j = threadIdx.x;
    const size_t at = size_t(row) * H4 + j;
    ::float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (j < H4) {
        const ::float4 f = bp<const ::float4>(b, 0)[at], g = bp<const ::float4>(b, 1)[at];
        const ::float4 h = bp<const ::float4>(b, 2)[at], m = bp<const ::float4>(b, 3)[at];
        o.x = (1.0f - tanhf(f.x)) * h.x + tanhf(g.x) * m.x, o.y = (1.0f - tanhf(f.y)) * h.y + tanhf(g.y) * m.y;
        o.z = (1.0f - tanhf(f.z)) * h.z + tanhf(g.z) * m.z, o.w = (1.0f - tanhf(f.w)) * h.w + tanhf(g.w) * m.w;
    }
    float ss = dot4(o, o);
    bsum<1>(&ss, part, tot);
    if (j >= H4) return;
    const ::float4 y = times(scaled(o, rsqrtf(tot[0] / float(p.a[0]) + p.f[0])), bp<const ::float4>(b, 4)[j]);
    if (p.a[1]) st_h4(b.p[5], at, y);  // (a[1]: the output as fp16)
    else bp<::float4>(b, 5)[at] = y;
}

// sconv, hist_save and hist_update (ink2_kernels.inc) in one, for steps whose sequences have few
// rows: a thread to 4 channels of one sequence, which takes its rows in turn with the window of K
// context rows in registers, then writes the history (no other thread reads it). A block to 128 x 4
// channels of a segment. {x, y, taps, dyn, add, hist, segs, undo[, pool, rowinfo, pt]}; a: C, K (<= 8),
// dynamic, heads, slot stride, state offset, add, save, undo stride, undo offset, U, kx, pool mode,
// page, pages a sequence, Hk; f0: norm, f1: clip or eps. kx > 0: x holds kx rows a row (the experts'
// weighted outputs), summed in order as moe_reduce sums them (the same bits). Pool mode 1 (keys) or
// 2 (values): each row's heads also into the half cache as kvput puts them (a warp is a head of
// 128: its norm by shuffles), the attention's kvput in this kernel. f2 > 0: the step's f2 ends
// (buffer 11, [slot, first row, row, page]) and the tails (12): after a row that ends a page, the K -
// 1 rows of [hist, x] up to it into the page's tail (tail_save, in this kernel)
__device__ __forceinline__ void k_sconvh(const Ink2Gpu::PC &p, const KB &b, const unsigned blk) {
    constexpr unsigned KM = 8;
    const unsigned C4 = p.a[0] / 4, K = p.a[1], K1 = K - 1, nch = (C4 + blockDim.x - 1) / blockDim.x;
    const unsigned seg = blk / nch, c4 = (blk % nch) * blockDim.x + threadIdx.x;
    if (c4 >= C4 || K > KM || K < 1) return;
    const unsigned *sg = bp<const unsigned>(b, 6) + 4 * size_t(seg);
    const unsigned slot = sg[0], first = sg[1], n = sg[2];
    const ::float4 *x = bp<const ::float4>(b, 0), *taps = bp<const ::float4>(b, 2), *add = bp<const ::float4>(b, 4);
    const float *dyn = bp<const float>(b, 3);
    ::float4 *y = bp<::float4>(b, 1), *hist = bp<::float4>(b, 5) + (size_t(slot) * p.a[4] + p.a[5]) / 4;
    const bool dy = p.a[2] != 0, ad = p.a[6] != 0, save = p.a[7] != 0 && n >= 2;
    const unsigned hd = dy ? (c4 * 4) / (p.a[0] / p.a[3]) : 0;
    ::float4 tp[KM], win[KM];  // win[j]: context row t + j for the row t being computed
#pragma unroll
    for (unsigned j = 0; j < KM; ++j) {
        tp[j] = j < K ? taps[j * C4 + c4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        win[j] = j < K1 ? hist[j * C4 + c4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    // a rejected draft's rows: the last m = min(n, U) + K - 1 context rows, from row r0
    ::float4 *undo = save ? bp<::float4>(b, 7) + (size_t(slot) * p.a[8] + p.a[9]) / 4 : nullptr;
    const unsigned m = save ? min(n, p.a[10]) + K1 : 0, r0 = n + K1 - m;
    if (save)
#pragma unroll
        for (unsigned j = 0; j < KM; ++j)
            if (j < K1 && j >= r0) undo[(j - r0) * C4 + c4] = win[j];
    const unsigned kx = p.a[11], pm = p.a[12], ne = unsigned(p.f[2]);
    // this segment's rows that end a page (at most 4 a step: a segment of up to 32 rows, pages of >= 8)
    unsigned et[4], ep[4], nt = 0;
    for (unsigned e = 0; e < ne && nt < 4; ++e) {
        const unsigned *en = bp<const unsigned>(b, 11) + 4 * size_t(e);
        if (en[0] == slot && en[1] == first) et[nt] = en[2] - first, ep[nt] = en[3], ++nt;
    }
    for (unsigned t = 0; t < n; ++t) {
        const size_t row = first + t;
        ::float4 xv;
        if (kx && kx <= 8) {  // the kx rows' loads issued together, summed in order
            ::float4 xr[8];
#pragma unroll
            for (unsigned j = 0; j < 8; ++j)
                if (j < kx) xr[j] = x[(row * kx + j) * C4 + c4];
            xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (unsigned j = 0; j < 8; ++j)
                if (j < kx) xv.x = xv.x + xr[j].x, xv.y = xv.y + xr[j].y, xv.z = xv.z + xr[j].z, xv.w = xv.w + xr[j].w;
        } else if (kx) {
            xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (unsigned j = 0; j < kx; ++j) {
                const ::float4 v = x[(row * kx + j) * C4 + c4];
                xv.x = xv.x + v.x, xv.y = xv.y + v.y, xv.z = xv.z + v.z, xv.w = xv.w + v.w;
            }
        } else {
            xv = x[row * C4 + c4];
        }
        ::float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (unsigned j = 0; j < KM; ++j)
            if (j == K1) win[j] = xv;
#pragma unroll
        for (unsigned j = 0; j < KM; ++j) {
            if (j >= K) continue;
            ::float4 v = win[0];
#pragma unroll
            for (unsigned q = 0; q < KM; ++q)
                if (q == (dy ? K1 - j : j)) v = win[q];
            ::float4 w = tp[j];
            if (dy) {
                const float dv = dyn[(row * p.a[3] + hd) * K + j];
                w.x += dv, w.y += dv, w.z += dv, w.w += dv;
            }
            o.x += w.x * v.x, o.y += w.y * v.y, o.z += w.z * v.z, o.w += w.w * v.w;
        }
        o.x = (o.x + xv.x) * p.f[0], o.y = (o.y + xv.y) * p.f[0], o.z = (o.z + xv.z) * p.f[0], o.w = (o.w + xv.w) * p.f[0];
        if (ad) {
            const ::float4 av = add[row * C4 + c4];
            o.x += av.x, o.y += av.y, o.z += av.z, o.w += av.w;
        }
        y[row * C4 + c4] = o;
        if (pm) {  // kvput: clipped keys, normalised values, into the cache
            float ss = dot4(o, o);
            for (int sh = 16; sh > 0; sh >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, sh);
            const float sc = pm == 1 ? fminf(1.0f, p.f[1] / (sqrtf(ss) + 1e-6f)) : rsqrtf(ss / 128.0f + p.f[1]);
            const unsigned *ri = bp<const unsigned>(b, 9) + 4 * row;
            const unsigned pos = ri[1], page = p.a[13];
            const size_t ob = ((size_t(unsigned(bp<const int>(b, 10)[ri[0] * p.a[14] + pos / page])) * p.a[15] + c4 / 32) * page + pos % page) * 32;
            kv_st4(bp<__half>(b, 8), ob + c4 % 32, scaled(o, sc));
        }
        if (save && K1 + t >= r0) undo[(K1 + t - r0) * C4 + c4] = xv;
#pragma unroll
        for (unsigned j = 0; j + 1 < KM; ++j)
            if (j < K1) win[j] = win[j + 1];
        for (unsigned e = 0; e < nt; ++e)
            if (et[e] == t) {  // the window now: the K - 1 rows up to t
                ::float4 *tl = bp<::float4>(b, 12) + (size_t(ep[e]) * p.a[4] + p.a[5]) / 4;
#pragma unroll
                for (unsigned j = 0; j < KM; ++j)
                    if (j < K1) tl[j * C4 + c4] = win[j];
            }
    }
#pragma unroll
    for (unsigned j = 0; j < KM; ++j)
        if (j < K1) hist[j * C4 + c4] = win[j];
}

// ---- a sequence's rows against its keys, in three -----------------------------------------------
// (attn_qk, sm_a, sm_b, sm_den, pv1 and pv2 of ink2_kernels.inc: the same parameters, a[10] the
// chunks: the keys in a[10] runs of ck = ceil(nk / a[10]).) A block is (chunk, query, kv head); a
// warp takes a key at a time, a lane 4 of its elements (D <= 128): a key's or a value's row is one
// load.
struct Att {
    unsigned G, nk, ldT, ext, Hq, ldB, first, nch, nG, D4, slot, page, maxp, Hk, NG, k0, ck;
    unsigned c, i, kh, r, hq, lo, hi;  // the block's chunk, query, kv head; the query's row, head and keys [lo, hi]
};
__device__ __forceinline__ Att att(const Ink2Gpu::PC &p, bool chunked, unsigned blk) {
    Att a;
    a.G = p.a[0], a.nk = p.a[1], a.ldT = p.a[2], a.ext = p.a[3], a.k0 = p.a[6], a.Hq = p.a[7], a.ldB = p.a[8], a.first = p.a[9];
    a.nch = p.a[10], a.nG = p.a[11], a.D4 = p.a[12] / 4, a.slot = p.a[13], a.page = p.a[14], a.maxp = p.a[15];
    a.Hk = unsigned(p.f[1]), a.NG = unsigned(p.f[2]);
    a.ck = (a.nk + a.nch - 1) / a.nch;
    unsigned bi = blk;
    a.c = 0;
    if (chunked) a.c = bi % a.nch, bi /= a.nch;
    a.i = bi % a.nG, a.kh = bi / a.nG, a.r = a.i / a.G, a.hq = a.kh * a.G + a.i % a.G;
    const unsigned pos = p.a[5] + a.r, window = p.a[4];
    a.hi = pos - a.k0, a.lo = (window > 0 && pos + 1 > window + a.k0) ? pos + 1 - window - a.k0 : 0;
    return a;
}
__device__ __forceinline__ size_t att_row(const Att &a, const int *pt, unsigned t) {
    const unsigned pos = a.k0 + t;
    return ((size_t(unsigned(pt[a.slot * a.maxp + pos / a.page])) * a.Hk + a.kh) * a.page + pos % a.page) * a.D4;
}
// xo = the chunks' sums / (the sink's share + the sum of exp) * sigmoid(og), each chunk's taken from
// its own maximum to the largest (sm_den and pv2 of ink2_kernels.inc): threads < D / 4, a thread 4
// elements. The chunks were written by other blocks of the kernel: read past L1.
__device__ __forceinline__ void att_combine(const Att &a, const KB &b) {
    if (threadIdx.x >= a.D4) return;
    const size_t ci = (size_t(a.kh) * a.nG + a.i) * a.nch;
    const float *cm = bp<const float>(b, 7) + ci, *cs = bp<const float>(b, 8) + ci;
    const ::float4 *part = bp<const ::float4>(b, 9) + ci * a.D4;
    const float sk = bp<const float>(b, 10)[size_t(a.first + a.r) * a.Hq + a.hq];
    float mx = sk, sum = 0.0f;
    for (unsigned c = 0; c < a.nch; ++c) mx = fmaxf(mx, __ldcg(cm + c));
    ::float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (unsigned c = 0; c < a.nch; ++c) {
        const float m = __ldcg(cm + c);
        if (m == -INFINITY) continue;  // (no key of the row in the chunk)
        const float f = expf(m - mx);
        sum += __ldcg(cs + c) * f;
        const ::float4 v = __ldcg(part + size_t(c) * a.D4 + threadIdx.x);
        acc.x += f * v.x, acc.y += f * v.y, acc.z += f * v.z, acc.w += f * v.w;
    }
    const float den = 1.0f / (expf(sk - mx) + sum);
    const size_t at = (size_t(a.first + a.r) * a.Hq + a.hq) * a.D4 + threadIdx.x;
    const ::float4 g = bp<const ::float4>(b, 11)[at];
    bp<::float4>(b, 12)[at] = make_float4(acc.x * den * sigm(g.x), acc.y * den * sigm(g.y), acc.z * den * sigm(g.z), acc.w * den * sigm(g.w));
}
// A chunk of keys for (query, kv head): the scores (scaled, the bias by distance added), then
// with the chunk's own maximum M its sum of exp(score - M) into cs, M into cm, and the values they
// weigh into part [query][chunk][D] (each warp keeps a running maximum and rescales, the warps meet
// at the end); the last of the (query, kv head)'s chunk blocks to finish (a count per pair, back to
// zero after) then combines them (att_combine: the third kernel that was). {keys' pool, qh, B, values'
// pool, pt, rel, rel_proj, cm, cs, part, sink, og, xo, counts}. f3 > 0 (d_rel, <= 32): the bias made
// here from the row's relative state and the projection (relbias's sum; a[8] is then the
// projection's row length), else read from B.
template <class KVT>
__device__ __forceinline__ void k_attn12(const Ink2Gpu::PC &p, const KB &b, const unsigned blk) {
    __shared__ ::float4 q[32], pa[(1024 / 32) * 32];
    __shared__ float wm[32], ws[32];
    const Att a = att(p, true, blk);
    const unsigned lane = threadIdx.x & 31, w = threadIdx.x / 32, nw = blockDim.x / 32;
    if (threadIdx.x < a.D4) q[threadIdx.x] = bp<const ::float4>(b, 1)[(size_t(a.kh) * a.NG + a.first * a.G + a.i) * a.D4 + threadIdx.x];
    __syncthreads();
    const KVT *kpool = bp<const KVT>(b, 0), *vpool = bp<const KVT>(b, 3);
    const unsigned dr = unsigned(p.f[3]);
    const float *B = dr ? nullptr : bp<const float>(b, 2) + (size_t(a.first + a.r) * a.Hq + a.hq) * a.ldB;
    const float relv = dr && lane < dr ? bp<const float>(b, 5)[(size_t(a.first + a.r) * a.Hq + a.hq) * dr + lane] : 0.0f;
    const float *proj = dr ? bp<const float>(b, 6) + size_t(lane < dr ? lane : 0) * a.ldB : nullptr;
    const int *pt = bp<const int>(b, 4);
    float mx = -INFINITY, sum = 0.0f;
    ::float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (unsigned t = a.c * a.ck + w, t1 = min(a.nk, a.c * a.ck + a.ck); t < t1; t += nw) {
        if (t < a.lo || t > a.hi) continue;
        const unsigned dist = a.hi - t;
        const size_t row = att_row(a, pt, t);
        float d = lane < a.D4 ? dot4(kv_ld4(kpool, row + lane), q[lane]) * p.f[0] : 0.0f;
        if (dr && lane < dr && dist < a.ext) d += relv * proj[dist];
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        if (!dr && dist < a.ext) d += B[dist];
        if (d > mx) {  // (the same in every lane)
            const float f = expf(mx - d);
            sum *= f, acc.x *= f, acc.y *= f, acc.z *= f, acc.w *= f, mx = d;
        }
        const float e = expf(d - mx);
        sum += e;
        if (lane < a.D4) {
            const ::float4 v = kv_ld4(vpool, row + lane);
            acc.x += e * v.x, acc.y += e * v.y, acc.z += e * v.z, acc.w += e * v.w;
        }
    }
    pa[w * 32 + lane] = acc;
    if (lane == 0) wm[w] = mx, ws[w] = sum;
    __syncthreads();
    float M = -INFINITY;
    for (unsigned k = 0; k < nw; ++k) M = fmaxf(M, wm[k]);
    const size_t ci = (size_t(a.kh) * a.nG + a.i) * a.nch + a.c;
    if (threadIdx.x < a.D4) {
        ::float4 t = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (unsigned k = 0; k < nw; ++k) {
            if (wm[k] == -INFINITY) continue;
            const float f = expf(wm[k] - M);
            const ::float4 o = pa[k * 32 + threadIdx.x];
            t.x += f * o.x, t.y += f * o.y, t.z += f * o.z, t.w += f * o.w;
        }
        bp<::float4>(b, 9)[ci * a.D4 + threadIdx.x] = t;
    }
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (unsigned k = 0; k < nw; ++k)
            if (wm[k] != -INFINITY) s += ws[k] * expf(wm[k] - M);
        bp<float>(b, 7)[ci] = M, bp<float>(b, 8)[ci] = s;
    }
    __shared__ unsigned last;
    __threadfence();  // this block's chunk, visible before its count
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned *cnt = bp<unsigned>(b, 13) + size_t(a.kh) * a.nG + a.i;
        last = a.nch == 1 || atomicAdd(cnt, 1u) == a.nch - 1;
        if (last && a.nch > 1) *cnt = 0u;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    att_combine(a, b);
}

// ---- decode attention on tensor cores (attntc) ------------------------------------------------
// attn12's arithmetic for every segment of a step in one launch, with m16n8k16 MMAs (fp16 inputs,
// f32 sums). A block (4 warps) is (segment, kv head, query tile, split): a tile holds RT = 16 / G
// of the segment's rows with their G heads (query qi: row qi / G, head qi % G), the A rows of the
// MMAs; split s of S takes a contiguous run of the tile's visible keys, a warp 16 of them at a time,
// each step's keys and values copied ahead (cp.async) into a ring of the warp's own and read as
// fragments by ldmatrix. Scores are in log2 units (the queries and the relative states scaled by
// log2 e): q k scale plus the bias by distance, rel . proj[:, dist] for dist < ext (an MMA per row
// of the tile and 8 keys: proj's columns at that row's distances), over each query's visible keys.
// A warp keeps a running maximum and sum per query and rescales its sums; the warps meet in shared
// memory; with S > 1 the splits write partials and the last of a tile's to finish combines them (a
// count per tile, back to zero after). xo = the sum / (the sum of exp + exp(sink)) * sigmoid(og).
// D = 128, d_rel = 16, the cache as half (the 16-bit pools); kAtcSmem bytes of dynamic shared
// memory. The queries and relative states come raw from their matrices (headclip's scales, clip and
// tau are applied here). {keys' pool, q, values' pool, pt, rel, rel_proj, sink, og, xo, segs,
// rowinfo, partials (maxima and sums, then sums), q_scale, rel_scale, tau, counts}; a: G, Hq,
// Hk, N G, page, pages a sequence, window (0: full), ext, S, MT (tiles a segment), RT, units (segments
// x Hk x MT), tau (full layers), xo as fp16 (st_h4); f0: 1 / sqrt(D), f1: the queries' clip, f2: the relative states'
__device__ __forceinline__ unsigned h2pack(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const unsigned *>(&h);
}
__device__ __forceinline__ void mma16816(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp_async16(void *dst, const void *src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(unsigned(__cvta_generic_to_shared(dst))), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4(unsigned addr, unsigned &r0, unsigned &r1, unsigned &r2, unsigned &r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ldsm4t(unsigned addr, unsigned &r0, unsigned &r1, unsigned &r2, unsigned &r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
// The shared memory of attntc: a ring of kAtcStages tiles a warp (a tile: 16 keys' K then V, 256 bytes
// a row, its 16-byte chunks swizzled by the row: chunk c of key k at c ^ (k & 7)), the warps' sums
// laid over it after the keys
constexpr unsigned kAtcStages = 3, kAtcWarps = 4, kAtcTile = 2 * 16 * 256;
constexpr unsigned kAtcSmem = kAtcWarps * kAtcStages * kAtcTile;
static_assert(kAtcSmem >= kAtcWarps * 16 * (128 + 4) * 4, "the warps' sums fit over the ring");
__device__ __forceinline__ void k_attntc(const Ink2Gpu::PC &p, const KB &b, const unsigned blk) {
    constexpr unsigned D = 128, NW = kAtcWarps, NS = kAtcStages, OS = D + 4;
    constexpr float L2E = 1.4426950408889634f;
    extern __shared__ __align__(16) unsigned char atc_smem[];
    __shared__ float sm_m[NW][16], sm_l[NW][16];
    __shared__ unsigned last;
    const unsigned G = p.a[0], Hq = p.a[1], Hk = p.a[2], NG = p.a[3], PG = p.a[4], MAXP = p.a[5], WIN = p.a[6], EXT = p.a[7];
    const unsigned S = p.a[8], MT = p.a[9], RT = p.a[10];
    unsigned bi = blk;
    const unsigned s = bi % S;
    bi /= S;
    const unsigned mt = bi % MT;
    bi /= MT;
    const unsigned kh = bi % Hk, seg = bi / Hk;
    const unsigned *sg = bp<const unsigned>(b, 9) + 4 * size_t(seg);
    const unsigned slot = sg[0], first = sg[1], n = sg[2], r0 = mt * RT;
    if (r0 >= n) return;  // (every block of the tile alike)
    const unsigned nr = min(RT, n - r0), nq = nr * G;
    const unsigned pos0 = bp<const unsigned>(b, 10)[4 * size_t(first) + 1] + r0, pl = pos0 + nr - 1;  // the tile's positions
    const unsigned lo = WIN && pos0 + 1 > WIN ? pos0 + 1 - WIN : 0;
    const unsigned chunk = ((pl + 1 - lo + S - 1) / S + 15) / 16 * 16;
    const unsigned c0 = lo + s * chunk, c1 = min(c0 + chunk, pl + 1);  // (c0 >= c1: no keys)
    const unsigned lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int *pt = bp<const int>(b, 3) + size_t(slot) * MAXP;
    const __half *kpool = bp<const __half>(b, 0), *vpool = bp<const __half>(b, 2);
    const float *proj = bp<const float>(b, 5);
    // the lane's two queries (A rows g, g + 8): row in the tile, position, first visible key
    unsigned qr[2], qp[2], ql[2];
    bool qv[2];
    unsigned qa[8][4], ra[2][2];
    // the query's and the relative state's rows as they come from their matrices: times their
    // scales, clipped to their norms (the quad's 4 lanes hold a row: its norm by two shuffles) and,
    // in full layers, grown with the position (tau): headclip's work, here
    const float *qsc = bp<const float>(b, 12), *rsc = bp<const float>(b, 13), *tau = bp<const float>(b, 14);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const unsigned qi = g + 8 * h;
        qv[h] = qi < nq;
        qr[h] = qv[h] ? qi / G : 0, qp[h] = pos0 + qr[h], ql[h] = WIN && qp[h] + 1 > WIN ? qp[h] + 1 - WIN : 0;
        const unsigned hq = kh * G + qi % G;
        const size_t row = first + r0 + qr[h], hrow = row * Hq + hq;
        const float *q = bp<const float>(b, 1) + hrow * D, *qs = qsc + size_t(hq) * D;
        const float *rl = bp<const float>(b, 4) + hrow * 16, *rs = rsc + size_t(hq) * 16;
        ::float2 x0[8], x1[8];
        float ss = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            x0[k] = x1[k] = make_float2(0.0f, 0.0f);
            if (qv[h]) {
                const ::float2 a = *reinterpret_cast<const ::float2 *>(q + 16 * k + 2 * t), c = *reinterpret_cast<const ::float2 *>(q + 16 * k + 2 * t + 8);
                const ::float2 sa = *reinterpret_cast<const ::float2 *>(qs + 16 * k + 2 * t), sc = *reinterpret_cast<const ::float2 *>(qs + 16 * k + 2 * t + 8);
                x0[k] = make_float2(a.x * sa.x, a.y * sa.y), x1[k] = make_float2(c.x * sc.x, c.y * sc.y);
            }
            ss += x0[k].x * x0[k].x + x0[k].y * x0[k].y + x1[k].x * x1[k].x + x1[k].y * x1[k].y;
        }
        ::float2 y0 = make_float2(0.0f, 0.0f), y1 = y0;
        if (qv[h]) {
            const ::float2 a = *reinterpret_cast<const ::float2 *>(rl + 2 * t), c = *reinterpret_cast<const ::float2 *>(rl + 2 * t + 8);
            const ::float2 sa = *reinterpret_cast<const ::float2 *>(rs + 2 * t), sc = *reinterpret_cast<const ::float2 *>(rs + 2 * t + 8);
            y0 = make_float2(a.x * sa.x, a.y * sa.y), y1 = make_float2(c.x * sc.x, c.y * sc.y);
        }
        float sr = y0.x * y0.x + y0.y * y0.y + y1.x * y1.x + y1.y * y1.y;
        ss += __shfl_xor_sync(0xffffffffu, ss, 1), ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        sr += __shfl_xor_sync(0xffffffffu, sr, 1), sr += __shfl_xor_sync(0xffffffffu, sr, 2);
        const float tu = p.a[12] && qv[h] ? tau[row] : 1.0f;
        const float fq = fminf(1.0f, p.f[1] / (sqrtf(ss) + 1e-6f)) * tu * p.f[0] * L2E, fr = fminf(1.0f, p.f[2] / (sqrtf(sr) + 1e-6f)) * tu * L2E;
#pragma unroll
        for (int k = 0; k < 8; ++k) qa[k][h] = h2pack(x0[k].x * fq, x0[k].y * fq), qa[k][2 + h] = h2pack(x1[k].x * fq, x1[k].y * fq);
        ra[h][0] = h2pack(y0.x * fr, y0.y * fr), ra[h][1] = h2pack(y1.x * fr, y1.y * fr);
    }
    // the warp's steps: 16 keys at kb = c0 + 16 (w + NW i); stage i % NS of its ring
    unsigned char *ring = atc_smem + w * NS * kAtcTile;
    const unsigned nsteps = c1 > c0 + 16 * w ? (c1 - c0 - 16 * w + 16 * NW - 1) / (16 * NW) : 0;
    auto issue = [&](unsigned i) {  // step i's keys and values into its stage (keys past the tile's last: an address only)
        if (i < nsteps) {
            unsigned char *kd = ring + (i % NS) * kAtcTile, *vd = kd + 16 * 256;
            const unsigned kb = c0 + 16 * (w + NW * i), part = lane & 15;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const unsigned key = (lane >> 4) + 2 * j, k = min(kb + key, pl);
                const size_t row = ((size_t(unsigned(pt[k / PG])) * Hk + kh) * PG + k % PG) * D + part * 8;
                const unsigned at = key * 256 + ((part ^ (key & 7)) << 4);
                cp_async16(kd + at, kpool + row), cp_async16(vd + at, vpool + row);
            }
        }
        cp_async_commit();
    };
#pragma unroll
    for (unsigned i = 0; i + 1 < NS; ++i) issue(i);
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    float acc[16][4];
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) acc[nb][0] = acc[nb][1] = acc[nb][2] = acc[nb][3] = 0.0f;
    const unsigned mi = lane >> 3, mr = lane & 7;  // ldmatrix: the lane's matrix and row
    for (unsigned i = 0; i < nsteps; ++i) {
        cp_async_wait<NS - 2>();
        __syncwarp();
        issue(i + NS - 1);  // (into the stage the step before read)
        const unsigned kb = c0 + 16 * (w + NW * i);
        const unsigned kd = unsigned(__cvta_generic_to_shared(ring + (i % NS) * kAtcTile)), vd = kd + 16 * 256;
        float sc[2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j) sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
        // S = Q K^T: B[dim][key] from K's rows; x4 of matrices (keys 0-7 | 8-15) x (chunk 2 k | 2 k + 1)
        {
            const unsigned key = mr + 8 * (mi >> 1);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                unsigned b0, b1, b2, b3;
                ldsm4(kd + key * 256 + (((2 * k + (mi & 1)) ^ (key & 7)) << 4), b0, b1, b2, b3);
                mma16816(sc[0], qa[k][0], qa[k][1], qa[k][2], qa[k][3], b0, b1);
                mma16816(sc[1], qa[k][0], qa[k][1], qa[k][2], qa[k][3], b2, b3);
            }
        }
        // the bias of row r's queries: B[d_rel][key] = proj[i][r's position - key]
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const unsigned key = kb + 8 * j + g;
            for (unsigned r = 0; r < nr; ++r) {
                const unsigned pr = pos0 + r;
                float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                if (key <= pr && pr - key < EXT) {
                    const float *pc = proj + (pr - key);
                    p0 = pc[size_t(2 * t) * EXT], p1 = pc[size_t(2 * t + 1) * EXT], p2 = pc[size_t(2 * t + 8) * EXT], p3 = pc[size_t(2 * t + 9) * EXT];
                }
                const bool a = qv[0] && qr[0] == r, c = qv[1] && qr[1] == r;
                mma16816(sc[j], a ? ra[0][0] : 0u, c ? ra[1][0] : 0u, a ? ra[0][1] : 0u, c ? ra[1][1] : 0u, h2pack(p0, p1), h2pack(p2, p3));
            }
        }
        // C: e 0, 1 query g, e 2, 3 query g + 8; keys kb + 8 j + 2 t + (e & 1)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int h = e >> 1;
                const unsigned key = kb + 8 * j + 2 * t + (e & 1);
                if (!qv[h] || key >= c1 || key > qp[h] || key < ql[h]) sc[j][e] = -INFINITY;
            }
        unsigned pa[4];
        float al[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float x = fmaxf(fmaxf(sc[0][2 * h], sc[0][2 * h + 1]), fmaxf(sc[1][2 * h], sc[1][2 * h + 1]));
            x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 1));
            x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 2));
            const float mn = fmaxf(m[h], x), ms = mn == -INFINITY ? 0.0f : mn;
            al[h] = exp2f(m[h] - ms), m[h] = mn;
            const float e00 = exp2f(sc[0][2 * h] - ms), e01 = exp2f(sc[0][2 * h + 1] - ms);
            const float e10 = exp2f(sc[1][2 * h] - ms), e11 = exp2f(sc[1][2 * h + 1] - ms);
            l[h] = l[h] * al[h] + ((e00 + e01) + (e10 + e11));
            pa[h] = h2pack(e00, e01), pa[2 + h] = h2pack(e10, e11);  // A: keys 2 t (a0, a1), 8 + 2 t (a2, a3)
        }
        // O += P V: B[key][dim] from V's rows, transposed; x4 of (keys 0-7 | 8-15) x (chunk 2 q | 2 q + 1)
        {
            const unsigned key = mr + 8 * (mi & 1);
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                unsigned b0, b1, b2, b3;
                ldsm4t(vd + key * 256 + (((2 * q + (mi >> 1)) ^ (key & 7)) << 4), b0, b1, b2, b3);
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    float *o = acc[2 * q + u];
                    o[0] *= al[0], o[1] *= al[0], o[2] *= al[1], o[3] *= al[1];
                }
                mma16816(acc[2 * q], pa[0], pa[1], pa[2], pa[3], b0, b1);
                mma16816(acc[2 * q + 1], pa[0], pa[1], pa[2], pa[3], b2, b3);
            }
        }
    }
    cp_async_wait<0>();
#pragma unroll
    for (int h = 0; h < 2; ++h) l[h] += __shfl_xor_sync(0xffffffffu, l[h], 1), l[h] += __shfl_xor_sync(0xffffffffu, l[h], 2);
    __syncthreads();  // every warp is done with its ring: the sums go over it
    float(*sm_o)[16][OS] = reinterpret_cast<float(*)[16][OS]>(atc_smem);
    if (t == 0) sm_m[w][g] = m[0], sm_m[w][g + 8] = m[1], sm_l[w][g] = l[0], sm_l[w][g + 8] = l[1];
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
        *reinterpret_cast<::float2 *>(&sm_o[w][g][8 * nb + 2 * t]) = make_float2(acc[nb][0], acc[nb][1]);
        *reinterpret_cast<::float2 *>(&sm_o[w][g + 8][8 * nb + 2 * t]) = make_float2(acc[nb][2], acc[nb][3]);
    }
    __syncthreads();
    // a thread: query q, dims d0 .. d0 + 16
    const unsigned q = threadIdx.x >> 3, d0 = (threadIdx.x & 7) * 16;
    float M = -INFINITY, L = 0.0f, o[16];
#pragma unroll
    for (unsigned k = 0; k < NW; ++k) M = fmaxf(M, sm_m[k][q]);
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i] = 0.0f;
#pragma unroll
    for (unsigned k = 0; k < NW; ++k) {
        const float f = sm_m[k][q] == -INFINITY ? 0.0f : exp2f(sm_m[k][q] - M);
        L += f * sm_l[k][q];
#pragma unroll
        for (int i = 0; i < 16; ++i) o[i] += f * sm_o[k][q][d0 + i];
    }
    if (S > 1) {
        const size_t unit = (size_t(seg) * Hk + kh) * MT + mt, at = unit * S + s, units = p.a[11];
        float *pml = bp<float>(b, 11), *po = pml + units * S * 32;
        if ((threadIdx.x & 7) == 0) pml[at * 32 + q] = M, pml[at * 32 + 16 + q] = L;
#pragma unroll
        for (int i = 0; i < 16; i += 4) *reinterpret_cast<::float4 *>(po + (at * 16 + q) * D + d0 + i) = make_float4(o[i], o[i + 1], o[i + 2], o[i + 3]);
        __threadfence();  // this split's partials, visible before its count
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned *cnt = bp<unsigned>(b, 15) + unit;
            last = atomicAdd(cnt, 1u) == S - 1;
            if (last) *cnt = 0u;
        }
        __syncthreads();
        if (!last) return;
        __threadfence();
        M = -INFINITY, L = 0.0f;
        for (unsigned k = 0; k < S; ++k) M = fmaxf(M, __ldcg(pml + (unit * S + k) * 32 + q));
#pragma unroll
        for (int i = 0; i < 16; ++i) o[i] = 0.0f;
        for (unsigned k = 0; k < S; ++k) {
            const float mk = __ldcg(pml + (unit * S + k) * 32 + q);
            if (mk == -INFINITY) continue;
            const float f = exp2f(mk - M);
            L += f * __ldcg(pml + (unit * S + k) * 32 + 16 + q);
            const float *pk = po + ((unit * S + k) * 16 + q) * D + d0;
#pragma unroll
            for (int i = 0; i < 16; i += 4) {
                const ::float4 v = __ldcg(reinterpret_cast<const ::float4 *>(pk + i));
                o[i] += f * v.x, o[i + 1] += f * v.y, o[i + 2] += f * v.z, o[i + 3] += f * v.w;
            }
        }
    }
    if (q >= nq) return;
    const size_t hrow = size_t(first + r0 + q / G) * Hq + kh * G + q % G;
    const float sk = bp<const float>(b, 6)[hrow] * L2E, mx = fmaxf(M, sk), fm = exp2f(M - mx);
    const float den = 1.0f / (L * fm + exp2f(sk - mx));
    const ::float4 *og = bp<const ::float4>(b, 7) + (hrow * D + d0) / 4;
    ::float4 *xo = bp<::float4>(b, 8) + (hrow * D + d0) / 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const ::float4 gv = og[i];
        const float f = fm * den;
        const ::float4 y = make_float4(o[4 * i] * f * sigm(gv.x), o[4 * i + 1] * f * sigm(gv.y), o[4 * i + 2] * f * sigm(gv.z), o[4 * i + 3] * f * sigm(gv.w));
        if (p.a[13]) st_h4(b.p[8], (hrow * D + d0) / 4 + i, y);  // (a[13]: xo as fp16, a prompt chunk's o input)
        else xo[i] = y;
    }
}

// ---- prompt chunks' attention on tensor cores (attnpf) ---------------------------------------
// attntc's arithmetic for the long segments of a step (prompt chunks): a block (4 warps) to one query
// head and 64 consecutive rows of a segment, a warp 16 of them (its MMA rows are positions, so the bias
// by distance is one product a step and a gather), every visible key in steps of 64 through a two-stage
// ring of the block's (keys and values, swizzled as attntc's), read by ldmatrix. (attntc's tile is
// 16 / G rows of a segment with their G heads: every key read again per 5 rows at G = 3; a 1700-row
// chunk took ~500 us a layer.) The bias: T[i][c] = rel_i . proj[:, d0 + c] for the warp's rows i and
// the step's 79 distances (d0 = the warp's first position - the step's first key - 63), ten MMAs into
// the warp's shared memory, then score (i, j) += T[i][i - j + 63]; the bias columns come with the keys
// (ncu: from global, 40 loads a lane a step, they were the kernel's main stall). No splits. Buffers as
// attntc's, but 11: the fp16 table of the bias columns by distance; a[] as attntc's (a[9]: MT, blocks
// of 64 rows a segment). 128 threads.
// A stage: the 64 keys, their values, then the step's 128 distances' bias columns as fp16 (a[11]'s table:
// [distance][16] halves, 32 bytes a distance), 48 bytes apart (no bank conflicts in the B fragments' loads).
constexpr unsigned kApK = 64, kApStg = 2, kApSlOff = 2 * kApK * 256, kApTile = kApSlOff + 128 * 48, kApTw = 16 * 80;
constexpr unsigned kApSmem = kApStg * kApTile + 4 * kApTw * 4;
__device__ __forceinline__ void st_h2(void *base, size_t i2, float a, float c) {
    reinterpret_cast<__half2 *>(base)[i2] = __floats2half2_rn(fminf(fmaxf(a, -65504.0f), 65504.0f), fminf(fmaxf(c, -65504.0f), 65504.0f));
}
__device__ __forceinline__ void k_attnpf(const Ink2Gpu::PC &p, const KB &b, const unsigned blk) {
    constexpr unsigned D = 128;
    constexpr float L2E = 1.4426950408889634f;
    extern __shared__ __align__(16) unsigned char ap_smem[];
    const unsigned G = p.a[0], Hq = p.a[1], Hk = p.a[2], PG = p.a[4], MAXP = p.a[5], WIN = p.a[6], EXT = p.a[7], MT = p.a[9];
    unsigned bi = blk;
    const unsigned qb = bi % MT;
    bi /= MT;
    const unsigned hq = bi % Hq, seg = bi / Hq, kh = hq / G;
    const unsigned *sg = bp<const unsigned>(b, 9) + 4 * size_t(seg);
    const unsigned slot = sg[0], first = sg[1], n = sg[2], r0 = qb * 64;
    if (r0 >= n) return;  // (the whole block)
    const unsigned nr = min(64u, n - r0);
    const unsigned pos0 = bp<const unsigned>(b, 10)[4 * size_t(first) + 1] + r0, pl = pos0 + nr - 1;
    const unsigned lo = WIN && pos0 + 1 > WIN ? pos0 + 1 - WIN : 0;
    const unsigned nsteps = (pl + 1 - lo + kApK - 1) / kApK;
    const unsigned lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int *pt = bp<const int>(b, 3) + size_t(slot) * MAXP;
    const __half *kpool = bp<const __half>(b, 0), *vpool = bp<const __half>(b, 2);
    const __half *ptab = bp<const __half>(b, 11);  // the bias columns by distance, fp16 [EXT][16]
    const unsigned wr0 = 16 * w, wp0 = pos0 + wr0;  // the warp's first row in the block, and its position
    bool qv[2];
    unsigned qp[2], ql[2];
    unsigned qa[8][4], ra[2][2];
    // the queries and relative states as attntc prepares them (scales, clips, tau, log2 e)
    const float *qsc = bp<const float>(b, 12), *rsc = bp<const float>(b, 13), *tau = bp<const float>(b, 14);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const unsigned rr = wr0 + g + 8 * h;
        qv[h] = rr < nr;
        qp[h] = pos0 + rr, ql[h] = WIN && qp[h] + 1 > WIN ? qp[h] + 1 - WIN : 0;
        const size_t row = first + r0 + (qv[h] ? rr : 0), hrow = row * Hq + hq;
        const float *q = bp<const float>(b, 1) + hrow * D, *qs = qsc + size_t(hq) * D;
        const float *rl = bp<const float>(b, 4) + hrow * 16, *rs = rsc + size_t(hq) * 16;
        ::float2 x0[8], x1[8];
        float ss = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            x0[k] = x1[k] = make_float2(0.0f, 0.0f);
            if (qv[h]) {
                const ::float2 a = *reinterpret_cast<const ::float2 *>(q + 16 * k + 2 * t), c = *reinterpret_cast<const ::float2 *>(q + 16 * k + 2 * t + 8);
                const ::float2 sa = *reinterpret_cast<const ::float2 *>(qs + 16 * k + 2 * t), sc = *reinterpret_cast<const ::float2 *>(qs + 16 * k + 2 * t + 8);
                x0[k] = make_float2(a.x * sa.x, a.y * sa.y), x1[k] = make_float2(c.x * sc.x, c.y * sc.y);
            }
            ss += x0[k].x * x0[k].x + x0[k].y * x0[k].y + x1[k].x * x1[k].x + x1[k].y * x1[k].y;
        }
        ::float2 y0 = make_float2(0.0f, 0.0f), y1 = y0;
        if (qv[h]) {
            const ::float2 a = *reinterpret_cast<const ::float2 *>(rl + 2 * t), c = *reinterpret_cast<const ::float2 *>(rl + 2 * t + 8);
            const ::float2 sa = *reinterpret_cast<const ::float2 *>(rs + 2 * t), sc = *reinterpret_cast<const ::float2 *>(rs + 2 * t + 8);
            y0 = make_float2(a.x * sa.x, a.y * sa.y), y1 = make_float2(c.x * sc.x, c.y * sc.y);
        }
        float sr = y0.x * y0.x + y0.y * y0.y + y1.x * y1.x + y1.y * y1.y;
        ss += __shfl_xor_sync(0xffffffffu, ss, 1), ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        sr += __shfl_xor_sync(0xffffffffu, sr, 1), sr += __shfl_xor_sync(0xffffffffu, sr, 2);
        const float tu = p.a[12] && qv[h] ? tau[row] : 1.0f;
        const float fq = fminf(1.0f, p.f[1] / (sqrtf(ss) + 1e-6f)) * tu * p.f[0] * L2E, fr = fminf(1.0f, p.f[2] / (sqrtf(sr) + 1e-6f)) * tu * L2E;
#pragma unroll
        for (int k = 0; k < 8; ++k) qa[k][h] = h2pack(x0[k].x * fq, x0[k].y * fq), qa[k][2 + h] = h2pack(x1[k].x * fq, x1[k].y * fq);
        ra[h][0] = h2pack(y0.x * fr, y0.y * fr), ra[h][1] = h2pack(y1.x * fr, y1.y * fr);
    }
    float *Tw = reinterpret_cast<float *>(ap_smem + kApStg * kApTile) + w * kApTw;
    auto issue = [&](unsigned i) {  // step i's 64 keys and values into its stage (keys past the last row's: an address only)
        if (i < nsteps) {
            unsigned char *kd = ap_smem + (i % kApStg) * kApTile, *vd = kd + kApK * 256, *sl = kd + kApSlOff;
            const unsigned kb = lo + kApK * i;
            for (unsigned c = threadIdx.x; c < kApK * 16; c += 128) {
                const unsigned key = c >> 4, part = c & 15, k = min(kb + key, pl);
                const size_t row = ((size_t(unsigned(pt[k / PG])) * Hk + kh) * PG + k % PG) * D + part * 8;
                const unsigned at = key * 256 + ((part ^ (key & 7)) << 4);
                cp_async16(kd + at, kpool + row), cp_async16(vd + at, vpool + row);
            }
            const int dlo = int(pos0) - int(kb) - 63;  // the block's distances this step: dlo .. dlo + 127
            for (unsigned c = threadIdx.x; c < 256; c += 128) {
                const unsigned di = c >> 1, hf = c & 1;
                const int d = dlo + int(di);
                unsigned char *dst = sl + di * 48 + hf * 16;
                if (d >= 0 && unsigned(d) < EXT) cp_async16(dst, ptab + size_t(d) * 16 + hf * 8);
                else *reinterpret_cast<uint4 *>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_async_commit();
    };
    issue(0);
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    float acc[16][4];
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) acc[nb][0] = acc[nb][1] = acc[nb][2] = acc[nb][3] = 0.0f;
    const unsigned mi = lane >> 3, mr = lane & 7;
    for (unsigned i = 0; i < nsteps; ++i) {
        issue(i + 1);  // (into the stage step i - 1 read: every warp passed the barrier after it)
        cp_async_wait<1>();
        __syncthreads();
        const unsigned kb = lo + kApK * i;
        const unsigned kd = unsigned(__cvta_generic_to_shared(ap_smem + (i % kApStg) * kApTile)), vd = kd + kApK * 256;
        float sc[8][4];
#pragma unroll
        for (int nb = 0; nb < 8; ++nb) sc[nb][0] = sc[nb][1] = sc[nb][2] = sc[nb][3] = 0.0f;
#pragma unroll
        for (int n2 = 0; n2 < 4; ++n2) {  // S = Q K^T, keys 16 n2 .. 16 n2 + 15
            const unsigned key = 16 * n2 + mr + 8 * (mi >> 1);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                unsigned b0, b1, b2, b3;
                ldsm4(kd + key * 256 + (((2 * k + (mi & 1)) ^ (key & 7)) << 4), b0, b1, b2, b3);
                mma16816(sc[2 * n2], qa[k][0], qa[k][1], qa[k][2], qa[k][3], b0, b1);
                mma16816(sc[2 * n2 + 1], qa[k][0], qa[k][1], qa[k][2], qa[k][3], b2, b3);
            }
        }
        const int dlo = int(pos0) - int(kb) - 63;
        if (dlo < int(EXT) && dlo + 127 >= 0) {  // the bias (some of the step's distances within the extent): T, then gathered
            const unsigned char *sl = ap_smem + (i % kApStg) * kApTile + kApSlOff;
            __syncwarp();  // (the last step's reads of T are done)
#pragma unroll
            for (int cb = 0; cb < 10; ++cb) {
                float tb[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const unsigned char *col = sl + (16 * w + 8 * cb + g) * 48 + 4 * t;  // B's column g: distance d0 + 8 cb + g
                mma16816(tb, ra[0][0], ra[1][0], ra[0][1], ra[1][1], *reinterpret_cast<const unsigned *>(col),
                         *reinterpret_cast<const unsigned *>(col + 16));
                *reinterpret_cast<::float2 *>(Tw + g * 80 + 8 * cb + 2 * t) = make_float2(tb[0], tb[1]);
                *reinterpret_cast<::float2 *>(Tw + (g + 8) * 80 + 8 * cb + 2 * t) = make_float2(tb[2], tb[3]);
            }
            __syncwarp();
#pragma unroll
            for (int nb = 0; nb < 8; ++nb)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const unsigned ri = g + 8 * (e >> 1), j = 8 * nb + 2 * t + (e & 1);
                    sc[nb][e] += Tw[ri * 80 + ri + 63 - j];
                }
        }
#pragma unroll
        for (int nb = 0; nb < 8; ++nb)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int h = e >> 1;
                const unsigned key = kb + 8 * nb + 2 * t + (e & 1);
                if (!qv[h] || key > qp[h] || key < ql[h]) sc[nb][e] = -INFINITY;
            }
        unsigned pa[4][4];
        float al[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float x = -INFINITY;
#pragma unroll
            for (int nb = 0; nb < 8; ++nb) x = fmaxf(x, fmaxf(sc[nb][2 * h], sc[nb][2 * h + 1]));
            x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 1));
            x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 2));
            const float mn = fmaxf(m[h], x), ms = mn == -INFINITY ? 0.0f : mn;
            al[h] = exp2f(m[h] - ms), m[h] = mn;
            float sum = 0.0f;
#pragma unroll
            for (int nb = 0; nb < 8; ++nb) {
                const float e0 = exp2f(sc[nb][2 * h] - ms), e1 = exp2f(sc[nb][2 * h + 1] - ms);
                sum += e0 + e1;
                pa[nb >> 1][(nb & 1) * 2 + h] = h2pack(e0, e1);  // A of key step nb / 2: keys 2 t (a0, a1), 8 + 2 t (a2, a3)
            }
            l[h] = l[h] * al[h] + sum;
        }
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) acc[nb][0] *= al[0], acc[nb][1] *= al[0], acc[nb][2] *= al[1], acc[nb][3] *= al[1];
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {  // O += P V, keys 16 ks .. 16 ks + 15
            const unsigned key = 16 * ks + mr + 8 * (mi & 1);
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                unsigned b0, b1, b2, b3;
                ldsm4t(vd + key * 256 + (((2 * q + (mi >> 1)) ^ (key & 7)) << 4), b0, b1, b2, b3);
                mma16816(acc[2 * q], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], b0, b1);
                mma16816(acc[2 * q + 1], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], b2, b3);
            }
        }
        __syncthreads();  // every warp is done with this stage
    }
    cp_async_wait<0>();
#pragma unroll
    for (int h = 0; h < 2; ++h) l[h] += __shfl_xor_sync(0xffffffffu, l[h], 1), l[h] += __shfl_xor_sync(0xffffffffu, l[h], 2);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        if (!qv[h]) continue;
        const size_t hrow = size_t(first + r0 + wr0 + g + 8 * h) * Hq + hq;
        const float sk = bp<const float>(b, 6)[hrow] * L2E, mx = fmaxf(m[h], sk), fm = exp2f(m[h] - mx);
        const float f = fm / (l[h] * fm + exp2f(sk - mx));
        const float *og = bp<const float>(b, 7) + hrow * D;
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
            const unsigned d = 8 * nb + 2 * t;
            const ::float2 gv = *reinterpret_cast<const ::float2 *>(og + d);
            const float y0 = acc[nb][2 * h] * f * sigm(gv.x), y1 = acc[nb][2 * h + 1] * f * sigm(gv.y);
            if (p.a[13]) st_h2(b.p[8], (hrow * D + d) / 2, y0, y1);
            else *reinterpret_cast<::float2 *>(bp<float>(b, 8) + hrow * D + d) = make_float2(y0, y1);
        }
    }
}

// FULMEN_INK2_ATTNPF_CHECK (a debugging aid): the largest |a - b| and |b| of n values (fp16 when a[2]) into
// out[slot], out[64 + slot] (atomicMax of the bits). {a, b, out}; a: n, slot, fp16. Grid-stride.
__device__ __forceinline__ void k_absdiff(const Ink2Gpu::PC &p, const KB &b, const unsigned blk) {
    float md = 0.0f, mb = 0.0f;
    for (size_t i = size_t(blk) * blockDim.x + threadIdx.x; i < p.a[0]; i += size_t(gridDim.x) * blockDim.x) {
        const float x = p.a[2] ? __half2float(bp<const __half>(b, 0)[i]) : bp<const float>(b, 0)[i];
        const float y = p.a[2] ? __half2float(bp<const __half>(b, 1)[i]) : bp<const float>(b, 1)[i];
        md = fmaxf(md, fabsf(x - y)), mb = fmaxf(mb, fabsf(y));
    }
    for (int o = 16; o > 0; o >>= 1) md = fmaxf(md, __shfl_xor_sync(0xffffffffu, md, o)), mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, o));
    if ((threadIdx.x & 31) == 0) atomicMax(bp<unsigned>(b, 2) + p.a[1], __float_as_uint(md)), atomicMax(bp<unsigned>(b, 2) + 64 + p.a[1], __float_as_uint(mb));
}

// ---- the draft head's attention (dattn) ------------------------------------------------------
// Each drafting sequence's block of B rows against its context in the head's pools (positions lo
// .. p0 - 1, lo = p0 - window in local layers, p0 the block's first position) and the block's own
// B keys, unmasked, with no bias and no sink: the graph's per-sequence chain (attn_qk, dblock_qk,
// sm_a, sm_b, sm_den, pv1, dpv2: 7 launches a sequence and layer, ~24 us each at 30 sequences)
// for every sequence in one launch. A block (8 warps) is (sequence, kv head, split): split s takes
// keys [s KS, (s + 1) KS) of the sequence's nk + B (the block's own last), kDaC at a time through
// shared memory, with a running maximum and sum per query (B G <= kDaQ queries: row i / G, head
// i % G). One split: xo directly; else partials (maxima, sums, unnormalised outputs) that dattn2
// combines. {qh, kb, vb, keys' pool (half), values' pool (half), pt, rowinfo, xo, partials};
// a: G, Hk, Hq, N G, B, page, pages a sequence, window (0: full), S (splits), KS; f0: 1 / sqrt(D).
// 256 threads.
constexpr unsigned kDaQ = 32, kDaC = 32, kDaD = 128;
constexpr size_t kDattnSmem = size_t(kDaQ * kDaD + kDaD * (kDaC + 1) + kDaC * (kDaD + 4) + kDaC * kDaQ + 3 * kDaQ) * 4;
__device__ __forceinline__ void da_half16(const __half *src, float (&v)[16]) {
    const uint4 a = *reinterpret_cast<const uint4 *>(src), c = *reinterpret_cast<const uint4 *>(src + 8);
    const unsigned u[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const ::float2 f = __half22float2(*reinterpret_cast<const __half2 *>(&u[i]));
        v[2 * i] = f.x, v[2 * i + 1] = f.y;
    }
}
__device__ __forceinline__ void k_dattn(const Ink2Gpu::PC &p, const KB &b, const unsigned blk) {
    constexpr unsigned D = kDaD, QM = kDaQ, KC = kDaC, KT = KC + 1, VS = D + 4;
    extern __shared__ __align__(16) unsigned char da_smem[];
    float *Qs = reinterpret_cast<float *>(da_smem);  // [QM][D]
    float *Kt = Qs + QM * D;                         // [D][KT]: the chunk's keys, transposed
    float *Vs = Kt + D * KT;                         // [KC][VS]
    float *Ps = Vs + KC * VS;                        // [KC][QM]: exp(score - running max)
    float *ms = Ps + KC * QM, *ls = ms + QM, *as = ls + QM;
    const unsigned G = p.a[0], Hk = p.a[1], Hq = p.a[2], NG = p.a[3], B = p.a[4], PG = p.a[5], MAXP = p.a[6], WIN = p.a[7];
    const unsigned S = p.a[8], KS = p.a[9];
    const unsigned s = blk % S, kh = (blk / S) % Hk, sq = blk / S / Hk, first = sq * B, nq = B * G;
    const uint4 ri = bp<const uint4>(b, 6)[first];
    const unsigned slot = ri.x, p0 = ri.y, lo = WIN && p0 > WIN ? p0 - WIN : 0, nk = p0 - lo, nt = nk + B;
    const unsigned t0 = s * KS, t1 = min(nt, t0 + KS);
    const unsigned tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const float *qh = bp<const float>(b, 0);
    for (unsigned e = tid; e < QM * D / 4; e += 256) {
        const unsigned i = e / (D / 4), d4 = e % (D / 4);
        ::float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (i < nq) v = reinterpret_cast<const ::float4 *>(qh + (size_t(kh) * NG + size_t(first) * G + i) * D)[d4];
        reinterpret_cast<::float4 *>(Qs)[e] = v;
    }
    if (tid < QM) ms[tid] = -INFINITY, ls[tid] = 0.0f;
    const int *pt = bp<const int>(b, 5) + size_t(slot) * MAXP;
    const __half *kpool = bp<const __half>(b, 3), *vpool = bp<const __half>(b, 4);
    const float *kb = bp<const float>(b, 1), *vb = bp<const float>(b, 2);
    const unsigned dq = tid % D, qb = (tid / D) * (QM / 2);  // P V: the thread's dim and first query
    float acc[QM / 2];
#pragma unroll
    for (unsigned j = 0; j < QM / 2; ++j) acc[j] = 0.0f;
    for (unsigned tc = t0; tc < t1; tc += KC) {
        __syncthreads();  // the chunk before is read (the first: the queries are in)
        {  // keys and values: lane = key, warp = 16 of its dims
            const unsigned t = tc + lane, d0 = 16 * w;
            float kv[16], vv[16];
            if (t < t1 && t < nk) {
                const unsigned pos = lo + t;
                const size_t row = ((size_t(unsigned(pt[pos / PG])) * Hk + kh) * PG + pos % PG) * D + d0;
                da_half16(kpool + row, kv), da_half16(vpool + row, vv);
            } else if (t < t1) {
                const size_t row = (size_t(first + t - nk) * Hk + kh) * D + d0;
#pragma unroll
                for (int i = 0; i < 16; i += 4) {
                    const ::float4 a = *reinterpret_cast<const ::float4 *>(kb + row + i), c = *reinterpret_cast<const ::float4 *>(vb + row + i);
                    kv[i] = a.x, kv[i + 1] = a.y, kv[i + 2] = a.z, kv[i + 3] = a.w;
                    vv[i] = c.x, vv[i + 1] = c.y, vv[i + 2] = c.z, vv[i + 3] = c.w;
                }
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) kv[i] = vv[i] = 0.0f;
            }
#pragma unroll
            for (int i = 0; i < 16; ++i) Kt[(d0 + i) * KT + lane] = kv[i];
#pragma unroll
            for (int i = 0; i < 16; i += 4) *reinterpret_cast<::float4 *>(Vs + lane * VS + d0 + i) = make_float4(vv[i], vv[i + 1], vv[i + 2], vv[i + 3]);
        }
        __syncthreads();
        {  // scores, then the softmax step: lane = key, warp w = queries w + 8 j
            float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
            for (unsigned d = 0; d < D; d += 4) {
                const float k0 = Kt[d * KT + lane], k1 = Kt[(d + 1) * KT + lane], k2 = Kt[(d + 2) * KT + lane], k3 = Kt[(d + 3) * KT + lane];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const ::float4 q = *reinterpret_cast<const ::float4 *>(Qs + (w + 8 * j) * D + d);
                    sc[j] += (q.x * k0 + q.y * k1) + (q.z * k2 + q.w * k3);
                }
            }
            const bool live = tc + lane < t1;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned q = w + 8 * j;
                const float x = live && q < nq ? sc[j] * p.f[0] : -INFINITY, mo = ms[q];
                float mx = x;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                const float mn = fmaxf(mo, mx), base = mn == -INFINITY ? 0.0f : mn;
                const float e = expf(x - base);
                float sum = e;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                Ps[lane * QM + q] = e;
                if (lane == 0) {
                    const float al = expf(mo - base);
                    as[q] = al, ls[q] = ls[q] * al + sum, ms[q] = mn;
                }
            }
        }
        __syncthreads();
        {  // O = O al + P V: thread (dim dq, queries qb ..)
#pragma unroll
            for (unsigned j = 0; j < QM / 2; ++j) acc[j] *= as[qb + j];
            const unsigned kn = min(KC, t1 - tc);
            for (unsigned k = 0; k < kn; ++k) {
                const float v = Vs[k * VS + dq];
                const float *pr = Ps + k * QM + qb;
#pragma unroll
                for (unsigned j = 0; j < QM / 2; j += 4) {
                    const ::float4 e = *reinterpret_cast<const ::float4 *>(pr + j);
                    acc[j] += e.x * v, acc[j + 1] += e.y * v, acc[j + 2] += e.z * v, acc[j + 3] += e.w * v;
                }
            }
        }
    }
    __syncthreads();
    if (S == 1) {
        float *xo = bp<float>(b, 7);
#pragma unroll
        for (unsigned j = 0; j < QM / 2; ++j) {
            const unsigned q = qb + j;
            if (q < nq) xo[(size_t(first + q / G) * Hq + kh * G + q % G) * D + dq] = acc[j] / ls[q];
        }
    } else {  // [QM] maxima, [QM] sums, [QM][D] outputs (unnormalised) of (sequence, kv head, split)
        float *pp = bp<float>(b, 8) + size_t(blk) * QM * (D + 2);
        if (tid < QM) pp[tid] = ms[tid], pp[QM + tid] = ls[tid];
#pragma unroll
        for (unsigned j = 0; j < QM / 2; ++j) pp[2 * QM + (qb + j) * D + dq] = acc[j];
    }
}
// dattn's splits combined: block (sequence, kv head), 256 threads. {partials, xo}; a as dattn's
__device__ __forceinline__ void k_dattn2(const Ink2Gpu::PC &p, const KB &b, const unsigned blk) {
    constexpr unsigned D = kDaD, QM = kDaQ, U = QM * (D + 2);
    const unsigned G = p.a[0], Hk = p.a[1], Hq = p.a[2], B = p.a[4], S = p.a[8];
    const unsigned kh = blk % Hk, first = blk / Hk * B, nq = B * G;
    const unsigned dq = threadIdx.x % D, qb = (threadIdx.x / D) * (QM / 2);
    const float *pp = bp<const float>(b, 0) + size_t(blk) * S * U;
    float *xo = bp<float>(b, 1);
    for (unsigned j = 0; j < QM / 2; ++j) {
        const unsigned q = qb + j;
        if (q >= nq) break;
        float M = -INFINITY, L = 0.0f, O = 0.0f;
        for (unsigned s = 0; s < S; ++s) M = fmaxf(M, pp[s * U + q]);
        for (unsigned s = 0; s < S; ++s) {
            const float *ps = pp + s * U;
            if (ps[q] == -INFINITY) continue;
            const float e = expf(ps[q] - M);
            L += ps[QM + q] * e, O += ps[2 * QM + q * D + dq] * e;
        }
        xo[(size_t(first + q / G) * Hq + kh * G + q % G) * D + dq] = O / L;
    }
}

// ---- the draft head's small kernels -----------------------------------------------------------
// (the shared kernels have a thread walk a matrix row or a 256-element chunk: 60-160 us each here)
// mixnorm: the taps of rows[i] mixed by al and RMS-normalised with gain w (mixpart + mixapply).
// Block i, 256 threads, H / 4 <= 768. {taps [row][4][H], al [4], rows, w, out}; a: H; f0: eps
constexpr unsigned kMixPer = 3;
__device__ __forceinline__ void k_mixnorm(const Ink2Gpu::PC &p, const KB &b, const unsigned blk) {
    __shared__ float part[32], tot[1];
    const unsigned H4 = p.a[0] / 4, row = bp<const unsigned>(b, 2)[blk];
    const ::float4 *t = bp<const ::float4>(b, 0) + size_t(row) * 4 * H4, *w = bp<const ::float4>(b, 3);
    const float *al = bp<const float>(b, 1);
    const float a0 = al[0], a1 = al[1], a2 = al[2], a3 = al[3];
    ::float4 *out = bp<::float4>(b, 4) + size_t(blk) * H4;
    ::float4 v[kMixPer];
    float ss = 0.0f;
#pragma unroll
    for (unsigned k = 0; k < kMixPer; ++k) {
        const unsigned j = threadIdx.x + 256 * k;
        if (j < H4) {
            const ::float4 x0 = t[j], x1 = t[H4 + j], x2 = t[2 * H4 + j], x3 = t[3 * H4 + j];
            v[k] = make_float4(x0.x * a0 + x1.x * a1 + x2.x * a2 + x3.x * a3, x0.y * a0 + x1.y * a1 + x2.y * a2 + x3.y * a3,
                               x0.z * a0 + x1.z * a1 + x2.z * a2 + x3.z * a3, x0.w * a0 + x1.w * a1 + x2.w * a2 + x3.w * a3);
            ss += dot4(v[k], v[k]);
        }
    }
    bsum<1>(&ss, part, tot);
    const float s = rsqrtf(tot[0] / float(p.a[0]) + p.f[0]);
#pragma unroll
    for (unsigned k = 0; k < kMixPer; ++k) {
        const unsigned j = threadIdx.x + 256 * k;
        if (j < H4) out[j] = times(scaled(v[k], s), w[j]);
    }
}
// normrope_q / normrope_k (the shared kernels': a thread walks its head's 128 values three times):
// a head's vector RMS-normalised with gain w and rotated by its row's position (RoPE, halves; the
// angle of pair i is pos theta^(-i / 64)). A warp is (row, head), a lane 4 values, pair i's other
// half 16 lanes over. D = 128. Out: qh[kh][row G + g] (mode 0), dst in src's layout (1, in place
// allowed), or the half pool's row of (slot, position) (2). 256 threads: 8 (row, head)s.
// {src, w, rowinfo, pt, dst, pool}; a: D, heads, page, pages a sequence, mode, G, N, rows x heads;
// f0: eps, f1: log(theta)
__device__ __forceinline__ void k_normrope(const Ink2Gpu::PC &p, const KB &b, const unsigned blk) {
    constexpr unsigned D = 128, HW = 64;
    const unsigned heads = p.a[1], mode = p.a[4], G = p.a[5], lane = threadIdx.x & 31;
    const unsigned u = blk * 8 + (threadIdx.x >> 5);
    if (u >= p.a[7]) return;
    const unsigned row = u / heads, hd = u % heads;
    const float *src = bp<const float>(b, 0) + (size_t(row) * heads + hd) * D;
    const ::float4 x = reinterpret_cast<const ::float4 *>(src)[lane];
    float ss = dot4(x, x);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv = rsqrtf(ss / float(D) + p.f[0]);
    const ::float4 w = reinterpret_cast<const ::float4 *>(bp<const float>(b, 1))[lane];
    const float v[4] = {x.x * inv * w.x, x.y * inv * w.y, x.z * inv * w.z, x.w * inv * w.w};
    const uint4 ri = bp<const uint4>(b, 2)[row];
    const float pos = float(ri.y);
    const bool lo = lane < 16;  // values 4 lane .. (first halves), else their pairs' second halves
    float o[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float other = __shfl_xor_sync(0xffffffffu, v[j], 16);
        const unsigned i = (4 * lane + j) % HW;
        const float ang = pos * expf(-p.f[1] * float(i) / float(HW)), c = cosf(ang), sn = sinf(ang);
        o[j] = lo ? v[j] * c - other * sn : v[j] * c + other * sn;
    }
    if (mode == 0) {
        float *qh = bp<float>(b, 4) + ((size_t(hd / G) * p.a[6] * G + size_t(row) * G + hd % G) * D);
        reinterpret_cast<::float4 *>(qh)[lane] = make_float4(o[0], o[1], o[2], o[3]);
    } else if (mode == 1) {
        reinterpret_cast<::float4 *>(bp<float>(b, 4) + (size_t(row) * heads + hd) * D)[lane] = make_float4(o[0], o[1], o[2], o[3]);
    } else {
        const int *pt = bp<const int>(b, 3);
        const size_t at = ((size_t(unsigned(pt[ri.x * p.a[3] + ri.y / p.a[2]])) * heads + hd) * p.a[2] + ri.y % p.a[2]) * D + 4 * lane;
        __half2 *pool = reinterpret_cast<__half2 *>(bp<__half>(b, 5) + at);
        pool[0] = __floats2half2_rn(o[0], o[1]), pool[1] = __floats2half2_rn(o[2], o[3]);
    }
}
// mk_step and mk_gate of draft i for every sequence: u = Ws [state | w1[prev]] + cond + bias, then
// state' = g state + (1 - g) tanh(cand), latent = tanh(out). Block (sequence, 32 r's): rows r,
// R + r and 2R + r of Ws for each, a warp 4 r's; the state is read from one buffer and written to
// the other (a sequence's blocks all read the whole of it). 256 threads, R % 32 == 0, R <= 512.
// {Ws (bf16 [3R][2R]), state in, w1 (bf16 [V][R]), prev, cond [S k][3R], bias [3R], state out,
// latent}; a: R, k, i
__device__ __forceinline__ float bf_lo(unsigned u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf_hi(unsigned u) { return __uint_as_float(u & 0xFFFF0000u); }
__device__ __forceinline__ void k_mkstep(const Ink2Gpu::PC &p, const KB &b, const unsigned blk) {
    __shared__ __align__(16) float vec[2 * 512];
    const unsigned R = p.a[0], K = p.a[1], I = p.a[2], RB = R / 32;
    const unsigned sq = blk / RB, r0 = (blk % RB) * 32 + 4 * (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const float *st = bp<const float>(b, 1) + size_t(sq) * R;
    const unsigned short *w1 = bp<const unsigned short>(b, 2) + size_t(bp<const unsigned>(b, 3)[sq]) * R;
    for (unsigned c = threadIdx.x; c < R; c += blockDim.x) vec[c] = st[c], vec[R + c] = __uint_as_float(unsigned(w1[c]) << 16);
    __syncthreads();
    const unsigned short *ws = bp<const unsigned short>(b, 0);
    float acc[12];
#pragma unroll
    for (int j = 0; j < 12; ++j) acc[j] = 0.0f;
    for (unsigned c8 = lane; c8 < 2 * R / 8; c8 += 32) {
        const ::float4 xa = *reinterpret_cast<const ::float4 *>(vec + 8 * c8), xb = *reinterpret_cast<const ::float4 *>(vec + 8 * c8 + 4);
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int g = 0; g < 3; ++g) {
                const uint4 q = *reinterpret_cast<const uint4 *>(ws + size_t(g * R + r0 + j) * 2 * R + 8 * c8);
                acc[3 * j + g] += ((bf_lo(q.x) * xa.x + bf_hi(q.x) * xa.y) + (bf_lo(q.y) * xa.z + bf_hi(q.y) * xa.w)) +
                                  ((bf_lo(q.z) * xb.x + bf_hi(q.z) * xb.y) + (bf_lo(q.w) * xb.z + bf_hi(q.w) * xb.w));
            }
    }
#pragma unroll
    for (int j = 0; j < 12; ++j)
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc[j] += __shfl_xor_sync(0xffffffffu, acc[j], o);
    if (lane != 0) return;
    const float *cond = bp<const float>(b, 4) + (size_t(sq) * K + I) * 3 * R, *rb = bp<const float>(b, 5);
    float *so = bp<float>(b, 6) + size_t(sq) * R, *lat = bp<float>(b, 7) + size_t(sq) * R;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned r = r0 + j;
        const float g = sigm(acc[3 * j] + cond[r] + rb[r]);
        so[r] = g * vec[r] + (1.0f - g) * tanhf(acc[3 * j + 1] + cond[R + r] + rb[R + r]);
        lat[r] = tanhf(acc[3 * j + 2] + cond[2 * R + r] + rb[2 * R + r]);
    }
}
// mk_max1 / mk_max2 of draft i: the argmax over the vocabulary of base[s k + i] + low[s] + bias (the
// lower index on ties) and the sum of exp(capped - cap). mkmax1: block (sequence, one of NC chunks),
// 256 threads, its (best, index, sum) into partials [S][NC][3]; mkmax2: block (sequence), a warp: the
// token into prev and out[s k + i], its probability under the capped logits into conf[s k + i].
// {base, low, bias, partials} / {partials, prev, out, conf}; a: V, k, i, NC; f0: the softcap
__device__ __forceinline__ void mk_better(float &best, unsigned &at, float x, unsigned v) {
    if (x > best || (x == best && v < at)) best = x, at = v;
}
__device__ __forceinline__ void k_mkmax1(const Ink2Gpu::PC &p, const KB &b, const unsigned blk) {
    __shared__ float wb[8], wsum[8];
    __shared__ unsigned wi[8];
    const unsigned V = p.a[0], K = p.a[1], I = p.a[2], NC = p.a[3], sq = blk / NC, c = blk % NC;
    const unsigned per = (V + NC - 1) / NC, v0 = c * per, v1 = min(V, v0 + per);
    const float *base = bp<const float>(b, 0) + (size_t(sq) * K + I) * V, *low = bp<const float>(b, 1) + size_t(sq) * V;
    const float *bias = bp<const float>(b, 2);
    const float cap = p.f[0];
    float best = -INFINITY, sum = 0.0f;
    unsigned at = 0xFFFFFFFFu;
    for (unsigned v = v0 + threadIdx.x; v < v1; v += 256) {
        const float x = base[v] + low[v] + bias[v];
        mk_better(best, at, x, v);
        sum += expf(tanhf(x / cap) * cap - cap);  // (capped logits are at most the cap)
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ob = __shfl_xor_sync(0xffffffffu, best, o);
        const unsigned oi = __shfl_xor_sync(0xffffffffu, at, o);
        mk_better(best, at, ob, oi);
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const unsigned lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (lane == 0) wb[w] = best, wi[w] = at, wsum[w] = sum;
    __syncthreads();
    if (threadIdx.x != 0) return;
    best = wb[0], at = wi[0], sum = wsum[0];
    for (unsigned k = 1; k < 8; ++k) mk_better(best, at, wb[k], wi[k]), sum += wsum[k];
    float *pp = bp<float>(b, 3) + size_t(blk) * 3;
    pp[0] = best, pp[1] = __uint_as_float(at), pp[2] = sum;
}
__device__ __forceinline__ void k_mkmax2(const Ink2Gpu::PC &p, const KB &b, const unsigned blk) {
    const unsigned K = p.a[1], I = p.a[2], NC = p.a[3], lane = threadIdx.x;
    const float *pp = bp<const float>(b, 0) + size_t(blk) * NC * 3;
    const float cap = p.f[0];
    float best = -INFINITY, sum = 0.0f;
    unsigned at = 0xFFFFFFFFu;
    for (unsigned c = lane; c < NC; c += 32) mk_better(best, at, pp[3 * c], __float_as_uint(pp[3 * c + 1])), sum += pp[3 * c + 2];
    for (int o = 16; o > 0; o >>= 1) {
        const float ob = __shfl_xor_sync(0xffffffffu, best, o);
        const unsigned oi = __shfl_xor_sync(0xffffffffu, at, o);
        mk_better(best, at, ob, oi);
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    if (lane != 0) return;
    if (at == 0xFFFFFFFFu) at = 0;  // (no finite logit)
    bp<unsigned>(b, 1)[blk] = at, bp<unsigned>(b, 2)[size_t(blk) * K + I] = at;
    bp<float>(b, 3)[size_t(blk) * K + I] = expf(tanhf(best / cap) * cap - cap) / sum;
}

// dst[t[3 b] + j] = src[t[3 b + 1] + j], j < t[3 b + 2]: block b
// copy y (blockIdx.y) of t's [dst offset, src offset, floats]: blockIdx.x its chunk of kCopyChunk
// floats, as float4 where both offsets are multiples of 4 (a slot's whole conv state, ~1M floats, was
// one block's: ~1.2 ms a copy on a new sequence's first step)
constexpr unsigned kCopyChunk = 8192;
__global__ void k_copies(float *dst, const float *src, const unsigned long long *t) {
    const unsigned long long d = t[3 * blockIdx.y], f = t[3 * blockIdx.y + 1], n = t[3 * blockIdx.y + 2];
    const unsigned long long c0 = (unsigned long long)blockIdx.x * kCopyChunk, c1 = c0 + kCopyChunk < n ? c0 + kCopyChunk : n;
    if (c0 >= n) return;
    unsigned long long j0 = c0;
    if (((d | f) & 3ull) == 0 && (reinterpret_cast<uintptr_t>(dst) & 15) == 0 && (reinterpret_cast<uintptr_t>(src) & 15) == 0) {
        const unsigned long long e4 = c0 + ((c1 - c0) & ~3ull);
        for (unsigned long long j = c0 + 4ull * threadIdx.x; j < e4; j += 4ull * blockDim.x)
            *reinterpret_cast<::float4 *>(dst + d + j) = *reinterpret_cast<const ::float4 *>(src + f + j);
        j0 = e4;
    }
    for (unsigned long long j = j0 + threadIdx.x; j < c1; j += blockDim.x) dst[d + j] = src[f + j];
}

using Launch = void (*)(const Ink2Gpu::PC &p, const KB &b, size_t x, size_t y, size_t z, cudaStream_t s);
template <auto F>
void launch(const Ink2Gpu::PC &p, const KB &b, size_t x, size_t y, size_t z, cudaStream_t s) {
    const size_t total = x * y * z;
    launch_dep(kmain<F>, unsigned((total + kBlock - 1) / kBlock), kBlock, s, p, b, unsigned(x), unsigned(y), unsigned(z));
}

// an own kernel: x the threads a block wants (up to 1024, in whole warps), y the blocks
// Up to 8 dispatches of an own kernel that do not depend on one another, in one launch: job e's
// blocks are [first, the next job's first).
struct OwnJob {
    Ink2Gpu::PC p;
    KB b;
    unsigned first;
};
struct OwnJobs {
    OwnJob j[8];
    unsigned count;
};
template <auto K>
__global__ void own_main(OwnJobs J) {
    pdl_enter();
    unsigned e = 0;
    while (e + 1 < J.count && blockIdx.x >= J.j[e + 1].first) ++e;
    K(J.j[e].p, J.j[e].b, blockIdx.x - J.j[e].first);
}
using OwnLaunch = void (*)(const OwnJobs &J, unsigned blocks, unsigned threads, cudaStream_t s);
template <auto K>
void launch_own(const OwnJobs &J, unsigned blocks, unsigned threads, cudaStream_t s) {
    launch_dep(own_main<K>, blocks, threads, s, J);
}
// (with launch bounds: at most MAXT threads a block, MINB blocks an SM)
template <auto K, int MAXT, int MINB>
__global__ void __launch_bounds__(MAXT, MINB) own_main_lb(OwnJobs J) {
    pdl_enter();
    unsigned e = 0;
    while (e + 1 < J.count && blockIdx.x >= J.j[e + 1].first) ++e;
    K(J.j[e].p, J.j[e].b, blockIdx.x - J.j[e].first);
}
template <auto K, unsigned CL, int MAXT, int MINB>
void launch_own_cluster_lb(const OwnJobs &J, unsigned blocks, unsigned threads, cudaStream_t s) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(blocks), cfg.blockDim = dim3(threads), cfg.dynamicSmemBytes = 0, cfg.stream = s;
    cudaLaunchAttribute attr[2];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = CL, attr[0].val.clusterDim.y = 1, attr[0].val.clusterDim.z = 1;
    attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[1].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr, cfg.numAttrs = g_pdl ? 2 : 1;
    cudaLaunchKernelEx(&cfg, own_main_lb<K, MAXT, MINB>, J);
}
// (as clusters of CL consecutive blocks: each job's blocks a multiple of CL)
template <auto K, unsigned CL>
void launch_own_cluster(const OwnJobs &J, unsigned blocks, unsigned threads, cudaStream_t s) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(blocks), cfg.blockDim = dim3(threads), cfg.dynamicSmemBytes = 0, cfg.stream = s;
    cudaLaunchAttribute attr[2];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = CL, attr[0].val.clusterDim.y = 1, attr[0].val.clusterDim.z = 1;
    attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[1].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr, cfg.numAttrs = g_pdl ? 2 : 1;
    cudaLaunchKernelEx(&cfg, own_main<K>, J);
}
// (with SMEM bytes of dynamic shared memory: the limit raised on first use)
template <auto K, size_t SMEM>
void launch_own_smem(const OwnJobs &J, unsigned blocks, unsigned threads, cudaStream_t s) {
    static const bool set = cudaFuncSetAttribute(own_main<K>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(SMEM)) == cudaSuccess;
    (void)set;
    launch_dep_smem(own_main<K>, blocks, threads, SMEM, s, J);
}

// ---- dk: the dense products of 2 to 32 rows -------------------------------------------------
// The backend's tiles are tuned for a lone row: at 8 rows a matrix's 8-row tiles each stage x
// first (twice the weights' bytes, from L2), and they ran at ~26% of the memory's rate; above 16
// rows the fp16 copies went through cuBLAS (twice the bytes), x converted and the fused outputs
// split by kernels of their own. Here (swap AB) the weights are the MMA's A, 16 matrix rows a
// tile (int8 codes to fp16 pairs exactly, or fp16), and the step's rows its B, 8 a tile, as fp16
// rows; both stream through a ring of kDkStages stages in shared memory by cp.async, a stage
// being 16 KB of the matrix (BM rows x SB bytes) and x's columns for it.
// A block is 8 warps: 4 row groups (16 MT rows each) x 2 halves of each stage's columns, the
// halves summed in shared memory at the end. Small matrices split K over blocks (splits), each
// block's sums (unscaled) into partials, the last block of a tile (a count) adding them in order.
// The columns of a 64-byte chunk of a row are permuted alike for W and x so a lane's 16 bytes of a
// row are its A fragments whole: lane (g, t) holds the chunk's columns t P .. t P + P - 1 (P = 16
// int8 or 8 fp16 values), MMA step s taking their 4 s .. 4 s + 3 as k-slots 2t, 2t + 1, 2t + 8,
// 2t + 9. Rows of a stage are swizzled by their parity (no bank conflicts).
constexpr int kDkStages = 4, kDkMaxJobs = 8, kDkSmaxHard = 8;  // (splits at most)

struct DkJob {
    const void *w;       // [n][k] int8 codes (sc: row scales) or fp16
    const float *sc;
    const __half *x;     // [M][k]
    float *y;            // [M][ldy]
    float *part;         // splits > 1: [splits][M][n]
    unsigned *cnt;       // ... a count a tile, zero between uses
    int n, k, ldy, f16, tiles, splits, block0;
};
struct DkJobs {
    DkJob j[kDkMaxJobs];
    int n, m;
};

__device__ __forceinline__ void cp_async16s(unsigned dst, const void *src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ ::uint4 lds128(unsigned a) {
    ::uint4 v;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
    return v;
}
__device__ __forceinline__ void dk_i8x4(unsigned w, unsigned &lo, unsigned &hi) {  // (bytes 0, 1 then 2, 3)
    const unsigned u = w ^ 0x80808080u;
    const __half2 k1152 = __halves2half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480));
    unsigned a = __byte_perm(u, 0x64646464u, 0x5140), b = __byte_perm(u, 0x64646464u, 0x7362);
    const __half2 ha = __hsub2(*reinterpret_cast<__half2 *>(&a), k1152), hb = __hsub2(*reinterpret_cast<__half2 *>(&b), k1152);
    lo = *reinterpret_cast<const unsigned *>(&ha), hi = *reinterpret_cast<const unsigned *>(&hb);
}

// A configuration: MT 16-row tiles a warp, NT 8-row tiles of x, 4 row groups x WK warps along each
// stage's row (a stage is SB bytes of each of the block's BM rows: CH chunks of 64 bytes a warp)
template <int MT_, int NT_, int WK_, int SB_>
struct DkCfg {
    static constexpr int MT = MT_, NT = NT_, WK = WK_, WR = 4, THREADS = 32 * WR * WK, MINB = THREADS <= 256 ? 2 : 1;
    static constexpr int BM = WR * 16 * MT, SB = SB_, CH = SB / WK / 64;
    static constexpr unsigned SW = BM * SB, SX = NT * 8 * 2 * SB;  // a stage's matrix bytes; x's at most (int8: 2 SB a row)
    static constexpr unsigned SMEM = kDkStages * (SW + SX);
    static_assert(CH >= 1 && SB == WK * 64 * CH, "whole chunks of 64 bytes a warp a stage");
    static_assert(SMEM >= unsigned(WK - 1) * WR * 32 * MT * NT * 4 * 4, "the other warps' sums fit over the ring");
};

template <class CF, bool F16>
__device__ __forceinline__ void dk_body(const DkJob &jb, int M, int tile, int sp, unsigned char *sm) {
    constexpr int MT = CF::MT, NT = CF::NT, WK = CF::WK, WR = CF::WR, TH = CF::THREADS, BM = CF::BM, SB = CF::SB, CH = CF::CH;
    constexpr int E = F16 ? 2 : 1, CS = SB / E, XB = 2 * CS;  // columns a stage; x bytes a row a stage
    constexpr int WC = SB / 16, XC = XB / 16;               // 16-byte chunks a row a stage
    constexpr int ST = F16 ? 2 : 4;                         // MMA steps a chunk
    constexpr int WQ = BM * WC / TH, XQ = (NT * 8 * XC + TH - 1) / TH;  // copies a thread a stage
    static_assert(BM * WC % TH == 0, "the matrix's copies");
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int wr = warp % WR, wk = warp / WR;
    const int n = jb.n, k = jb.k, splits = jb.splits;
    const int64_t rowb = int64_t(k) * E;
    const int nst = k / CS, s0 = sp * nst / splits, cnt = (sp + 1) * nst / splits - s0;
    const int r0 = tile * BM;
    const char *W = static_cast<const char *>(jb.w), *X = reinterpret_cast<const char *>(jb.x);
    const unsigned Wsh = unsigned(__cvta_generic_to_shared(sm)), Xsh = Wsh + kDkStages * CF::SW;
    auto xsw = [](int r) { return F16 ? (r & 1) << 2 : r & 1; };
    // this thread's copies of a stage: sources at stage 0, places in a slot
    const char *wsrc[WQ], *xsrc[XQ];
    unsigned wdst[WQ], xdst[XQ];
    bool xok[XQ];
#pragma unroll
    for (int q = 0; q < WQ; ++q) {
        const int c = threadIdx.x + TH * q, r = c / WC, ci = c % WC;
        wsrc[q] = W + int64_t(min(r0 + r, n - 1)) * rowb + int64_t(s0) * SB + ci * 16;
        wdst[q] = unsigned(r * SB + ((ci ^ ((r & 1) << 2)) << 4));
    }
#pragma unroll
    for (int q = 0; q < XQ; ++q) {
        const int c = threadIdx.x + TH * q, r = c / XC, xi = c % XC;
        xok[q] = c < M * XC;
        xsrc[q] = X + int64_t(xok[q] ? r : 0) * k * 2 + int64_t(s0) * XB + xi * 16;
        xdst[q] = unsigned(r * XB + ((xi ^ xsw(r)) << 4));
    }
    auto issue_w = [&](int i) {
        const unsigned ws = Wsh + unsigned(i & (kDkStages - 1)) * CF::SW;
        const int64_t kb = int64_t(i) * SB;
#pragma unroll
        for (int q = 0; q < WQ; ++q) cp_async16s(ws + wdst[q], wsrc[q] + kb);
    };
    auto issue_x = [&](int i) {
        const unsigned xs = Xsh + unsigned(i & (kDkStages - 1)) * CF::SX;
        const int64_t kb = int64_t(i) * XB;
#pragma unroll
        for (int q = 0; q < XQ; ++q)
            if (xok[q]) cp_async16s(xs + xdst[q], xsrc[q] + kb);
    };
    // the lane's pieces in a slot: chunk c's row g (+ 16 a + 8 h: constant offsets), x's row g (+ 8 b)
    unsigned woff[CH], xoff[CH][2];
#pragma unroll
    for (int c = 0; c < CH; ++c) {
        const int cb = wk * (SB / WK) + c * 64;  // the chunk's first byte in the stage's row
        woff[c] = unsigned((wr * 16 * MT + g) * SB + ((((cb >> 4) + t) ^ ((g & 1) << 2)) << 4));
#pragma unroll
        for (int h = 0; h < 2; ++h)
            xoff[c][h] = unsigned(g * XB + (((F16 ? (cb >> 4) + t : (cb >> 3) + 2 * t + h) ^ xsw(g)) << 4));
    }
    // the weights stream in while the kernel before finishes; x after it
#pragma unroll
    for (int i = 0; i < kDkStages - 1; ++i)
        if (i < cnt) issue_w(i);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
#pragma unroll
    for (int i = 0; i < kDkStages - 1; ++i) {
        if (i < cnt) issue_x(i);
        cp_async_commit();
    }
    float acc[MT][NT][4];
#pragma unroll
    for (int a = 0; a < MT; ++a)
#pragma unroll
        for (int b = 0; b < NT; ++b) acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.0f;
    for (int i = 0; i < cnt; ++i) {
        cp_async_wait<kDkStages - 2>();  // stage i has landed (this thread's copies) ...
        __syncthreads();                 // ... and everyone's; stage i - 1's slot is free
        if (i + kDkStages - 1 < cnt) issue_w(i + kDkStages - 1), issue_x(i + kDkStages - 1);
        cp_async_commit();
        const unsigned ws = Wsh + unsigned(i & (kDkStages - 1)) * CF::SW, xs = Xsh + unsigned(i & (kDkStages - 1)) * CF::SX;
#pragma unroll
        for (int c = 0; c < CH; ++c) {
            unsigned al[MT][2][4], ah[MT][2][4];  // [tile][row g, g + 8][step]: k-slots 2t (lo), 2t + 8 (hi)
#pragma unroll
            for (int a = 0; a < MT; ++a)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const ::uint4 u = lds128(ws + woff[c] + unsigned((16 * a + 8 * h) * SB));
                    if constexpr (F16) {
                        al[a][h][0] = u.x, ah[a][h][0] = u.y, al[a][h][1] = u.z, ah[a][h][1] = u.w;
                    } else {
                        dk_i8x4(u.x, al[a][h][0], ah[a][h][0]), dk_i8x4(u.y, al[a][h][1], ah[a][h][1]);
                        dk_i8x4(u.z, al[a][h][2], ah[a][h][2]), dk_i8x4(u.w, al[a][h][3], ah[a][h][3]);
                    }
                }
#pragma unroll
            for (int b = 0; b < NT; ++b) {
                unsigned bw[8];
                const ::uint4 v0 = lds128(xs + xoff[c][0] + unsigned(8 * b * XB));
                bw[0] = v0.x, bw[1] = v0.y, bw[2] = v0.z, bw[3] = v0.w;
                if constexpr (!F16) {
                    const ::uint4 v1 = lds128(xs + xoff[c][1] + unsigned(8 * b * XB));
                    bw[4] = v1.x, bw[5] = v1.y, bw[6] = v1.z, bw[7] = v1.w;
                }
#pragma unroll
                for (int s = 0; s < ST; ++s)
#pragma unroll
                    for (int a = 0; a < MT; ++a) mma16816(acc[a][b], al[a][0][s], al[a][1][s], ah[a][0][s], ah[a][1][s], bw[2 * s], bw[2 * s + 1]);
            }
        }
    }
    cp_async_wait<0>();
    __syncthreads();  // the ring is free: the other warps' sums go over it
    float *red = reinterpret_cast<float *>(sm);
    constexpr int NV = MT * NT * 4;
    if (wk > 0) {
#pragma unroll
        for (int a = 0; a < MT; ++a)
#pragma unroll
            for (int b = 0; b < NT; ++b)
#pragma unroll
                for (int e = 0; e < 4; ++e) red[(((wk - 1) * WR + wr) * 32 + lane) * NV + (a * NT + b) * 4 + e] = acc[a][b][e];
    }
    __syncthreads();
    const bool split = splits > 1;
    if (wk == 0) {
        float *const part = jb.part, *const y = jb.y;
        const float *const sc = jb.sc;
        const int ldy = jb.ldy;
#pragma unroll
        for (int a = 0; a < MT; ++a)
#pragma unroll
            for (int b = 0; b < NT; ++b)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    float v = acc[a][b][e];
#pragma unroll
                    for (int w = 1; w < WK; ++w) v += red[(((w - 1) * WR + wr) * 32 + lane) * NV + (a * NT + b) * 4 + e];
                    const int row = r0 + wr * 16 * MT + a * 16 + g + (e >> 1) * 8, tok = b * 8 + 2 * t + (e & 1);
                    if (row >= n || tok >= M) continue;
                    if (split) part[(int64_t(sp) * M + tok) * n + row] = v;
                    else y[int64_t(tok) * ldy + row] = F16 ? v : v * __ldg(sc + row);
                }
    }
    if (!split) return;
    __shared__ unsigned last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(jb.cnt + tile, 1u) == unsigned(splits - 1);
    __syncthreads();
    if (!last) return;
    __threadfence();
    // the splits in order; every load of 4 elements' splits issued before any is added (one at a
    // time, 128 in turn a thread at 32 rows, the sums took ~40 us)
    static_assert(kDkSmaxHard == 8, "the partials' loads below");
    const float *const part = jb.part, *const sc = jb.sc;
    float *const y = jb.y;
    const int ldy = jb.ldy;
    for (int e0 = threadIdx.x; e0 < BM * M; e0 += 4 * TH) {
        float v[4][kDkSmaxHard];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int e = e0 + u * TH, tok = e / BM, row = r0 + e % BM;
            const bool ok = e < BM * M && row < n;
#pragma unroll
            for (int q = 0; q < kDkSmaxHard; ++q) v[u][q] = ok && q < splits ? __ldcg(part + (int64_t(q) * M + tok) * n + row) : 0.0f;
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int e = e0 + u * TH, tok = e / BM, row = r0 + e % BM;
            if (e >= BM * M || row >= n) continue;
            float s = v[u][0];
#pragma unroll
            for (int q = 1; q < kDkSmaxHard; ++q) s += v[u][q];
            y[int64_t(tok) * ldy + row] = F16 ? s : s * __ldg(sc + row);
        }
    }
    if (threadIdx.x == 0) jb.cnt[tile] = 0;
}

template <class CF>
__global__ void __launch_bounds__(CF::THREADS, CF::MINB) k_dk(const __grid_constant__ DkJobs J) {
    extern __shared__ __align__(16) unsigned char dk_sm[];
    int e = 0;
    while (e + 1 < J.n && int(blockIdx.x) >= J.j[e + 1].block0) ++e;
    const DkJob &jb = J.j[e];
    const int b = int(blockIdx.x) - jb.block0, tile = b / jb.splits, sp = b - tile * jb.splits;
    if (jb.f16) dk_body<CF, true>(jb, J.m, tile, sp, dk_sm);
    else dk_body<CF, false>(jb, J.m, tile, sp, dk_sm);
}

// up to 8 activations [n4 * 4] as fp16, clamped to its range (x16_k's rounding): per blocks each
struct X16Jobs {
    const float *src[kDkMaxJobs];
    __half *dst[kDkMaxJobs];
    unsigned n4[kDkMaxJobs];
    unsigned per;
};
__global__ void x16m_k(const __grid_constant__ X16Jobs J) {
    pdl_enter();
    const unsigned j = blockIdx.x / J.per, b = blockIdx.x - j * J.per;
    for (unsigned i = b * blockDim.x + threadIdx.x; i < J.n4[j]; i += J.per * blockDim.x) {
        const ::float4 v = reinterpret_cast<const ::float4 *>(J.src[j])[i];
        __half2 *o = reinterpret_cast<__half2 *>(J.dst[j] + size_t(i) * 4);
        o[0] = __floats2half2_rn(fminf(fmaxf(v.x, -65504.0f), 65504.0f), fminf(fmaxf(v.y, -65504.0f), 65504.0f));
        o[1] = __floats2half2_rn(fminf(fmaxf(v.z, -65504.0f), 65504.0f), fminf(fmaxf(v.w, -65504.0f), 65504.0f));
    }
}

// An NVFP4 or MXFP8 stack [E][rows][K] as E of the backend's FP8G matrices (backend.h), each mb
// bytes, in zeroed memory: a thread a 16-column group of a row. NVFP4: w two E2M1 codes a byte
// (their e4m3 codes in lo, hi), s the e4m3 scale of 16 values. MXFP8: w e4m3, s an exponent byte
// for 32 values, 2^(s - 127 + shift) as an e4m3 code (the matrix's factor carries 2^-shift).
template <bool NV>
__global__ void fp8g_pack_k(const unsigned char *w, const unsigned char *s, unsigned char *dst, unsigned rows, unsigned K,
                            unsigned E, int shift, unsigned long long lo, unsigned long long hi) {
    const size_t groups = K / 16, per = size_t(rows) * groups, kp = size_t(fp8g_kp(K)), mb = size_t(fp8g_bytes(rows, K));
    for (size_t u = size_t(blockIdx.x) * blockDim.x + threadIdx.x; u < per * E; u += size_t(gridDim.x) * blockDim.x) {
        const size_t e = u / per, r = u % per / groups, g = u % groups;
        unsigned char *m = dst + e * mb;
        ::uint4 out;
        unsigned sb;
        if constexpr (NV) {
            const unsigned long long nib = *reinterpret_cast<const unsigned long long *>(w + u * 8);
            unsigned v[4] = {0u, 0u, 0u, 0u};
            for (int i = 0; i < 16; ++i) {
                const unsigned c = unsigned(nib >> (4 * i)) & 15u;
                v[i / 4] |= (unsigned((c < 8u ? lo >> (8u * c) : hi >> (8u * (c - 8u)))) & 255u) << (8 * (i % 4));
            }
            out = make_uint4(v[0], v[1], v[2], v[3]);
            sb = s[u];
        } else {
            out = *reinterpret_cast<const ::uint4 *>(w + u * 16);
            const int ex = int(s[u / 2]) - 127 + shift;  // (in [-9, 8]: checked by the host)
            sb = ex >= -6 ? unsigned(ex + 7) << 3 : 1u << (ex + 9);
        }
        *reinterpret_cast<::uint4 *>(m + r * kp + g * 16) = out;
        const size_t q4t = g % 16;  // the group's place in its 256 columns: 4 q + t
        m[size_t(rows) * kp + r * (kp / 16) + g / 16 * 16 + (q4t % 4) * 4 + q4t / 4] = static_cast<unsigned char>(sb);
    }
}

// E FP8G matrices [rows][K] (fp8g_bytes apart) as FP8F ones (fp8f_bytes apart; backend.h), for the prefill
// GEMM: a thread per (matrix, 16-row tile, 64-column chunk, lane): its two rows' 16 values of the chunk (one
// FP8G run of 16 bytes each) as its eight words, and their two scales; a matrix's first thread copies the
// factor. rows % 16 == 0, K % 128 == 0.
__global__ void fp8f_from_fp8g_k(const unsigned char *src, unsigned char *dst, unsigned rows, unsigned K, unsigned E) {
    const size_t kp = size_t(fp8g_kp(K)), mb = size_t(fp8g_bytes(rows, K)), mf = size_t(fp8f_bytes(rows, K));
    const size_t nc = K / 64, per = size_t(rows / 16) * nc * 32;
    for (size_t u = size_t(blockIdx.x) * blockDim.x + threadIdx.x; u < per * E; u += size_t(gridDim.x) * blockDim.x) {
        const size_t e = u / per, v = u % per, lane = v % 32, c = v / 32 % nc, T = v / 32 / nc;
        const size_t g = lane / 4, t = lane % 4, ra = T * 16 + 2 * g, rb = ra + 1, col = c * 64 + t * 16;
        const unsigned char *m = src + e * mb;
        unsigned char *o = dst + e * mf;
        const ::uint4 a = *reinterpret_cast<const ::uint4 *>(m + ra * kp + col), b = *reinterpret_cast<const ::uint4 *>(m + rb * kp + col);
        ::uint4 *op = reinterpret_cast<::uint4 *>(o + ((T * nc + c) * 32 + lane) * 32);
        op[0] = make_uint4(a.x, b.x, a.y, b.y), op[1] = make_uint4(a.z, b.z, a.w, b.w);  // (step s: row A's word, row B's)
        // FP8G's scale of (row, 16-column group G): rows kp + row (kp / 16) + G / 16 * 16 + (G % 16 % 4) 4 + G % 16 / 4
        const size_t G = col / 16, q4t = G % 16, so = size_t(rows) * kp + G / 16 * 16 + (q4t % 4) * 4 + q4t / 4;
        const size_t fo = size_t(rows) * K + T * K + (c / 2) * 128 + lane * 4 + (c % 2) * 2;  // (FP4G's scale layout)
        o[fo] = m[so + ra * (kp / 16)], o[fo + 1] = m[so + rb * (kp / 16)];
        if (v == 0) *reinterpret_cast<float *>(o + fp8f_factor(rows, K)) = *reinterpret_cast<const float *>(m + size_t(rows) * kp / 16 * 17);
    }
}

// An NVFP4 stack [E][rows][K] as E of the backend's FP4G matrices (backend.h), each mb bytes, in
// zeroed memory: a thread a row pair's 16-column group, which is one lane's 16 bytes of a chunk and
// its two scales. w: two E2M1 codes a byte (the lower column in the low nibble); s: the e4m3 scale
// of 16 values. The codes and scales are the checkpoint's, moved.
__global__ void fp4g_pack_k(const unsigned char *w, const unsigned char *s, unsigned char *dst, unsigned rows, unsigned K,
                            unsigned E) {
    const size_t groups = K / 16, per = size_t(rows / 2) * groups, mb = size_t(fp4g_bytes(rows, K));
    for (size_t u = size_t(blockIdx.x) * blockDim.x + threadIdx.x; u < per * E; u += size_t(gridDim.x) * blockDim.x) {
        const size_t e = u / per, ra = 2 * (u % per / groups), gq = u % groups, c0 = 16 * gq;
        const size_t ia = (e * rows + ra) * K + c0, ib = ia + K;  // the two rows' first values
        const unsigned long long ca = *reinterpret_cast<const unsigned long long *>(w + ia / 2);
        const unsigned long long cb = *reinterpret_cast<const unsigned long long *>(w + ib / 2);
        unsigned v[4];
        for (int st = 0; st < 4; ++st) {
            unsigned wd = 0;
            for (int q = 0; q < 4; ++q) {  // column c0 + 4 st + q: e = q
                const int i = 4 * st + q;
                wd |= fp4g_place(unsigned(ca >> (4 * i)) & 15u, false, q) | fp4g_place(unsigned(cb >> (4 * i)) & 15u, true, q);
            }
            v[st] = wd;
        }
        unsigned char *m = dst + e * mb;
        *reinterpret_cast<::uint4 *>(m + fp4g_word(K, int64_t(ra), int64_t(c0))) = make_uint4(v[0], v[1], v[2], v[3]);
        m[fp4g_scale(rows, K, int64_t(ra), int64_t(c0))] = s[ia / 16];
        m[fp4g_scale(rows, K, int64_t(ra) + 1, int64_t(c0))] = s[ib / 16];
    }
}

struct Cuda final : Ink2Gpu {
    // ---- the matrix products: the main CUDA backend's tensor-core kernels, on its stream
    std::unique_ptr<Backend> be;
    // FULMEN_INK2_CUDA_EXACT=1 (the check against the float oracle): f32 activations into every
    // product: the dense tiles (up to 16 rows) as always, the rest and the experts on the graph's
    // shared f32 kernels (the fp16 copies and the FP8G tiles round to 11 bits).
    bool exact = false;
    bool be_dense = true, be_experts = true;  // FULMEN_INK2_CUDA_BE: 0 neither, d the dense matrices only, x the experts only
    std::map<int, const Backend::ExpertW *> xtab;  // a packed layer's experts, on the device
    std::map<int, WFmt> xfmt;                       // ... and their format (FP4G or FP8G)
    bool fp4 = true;                                // FULMEN_INK2_CUDA_FP4=0: NVFP4 experts unpacked to FP8G too
    Weight bw[kMaxBe];                              // the dense products waiting for their launch (batch)
    Backend::GemmJob bj[kMaxBe];
    int bn = 0;
    int64_t bm = 0;
    void be_fail(const std::exception &e) {
        if (!failed) why = std::string("CUDA backend: ") + e.what();
        failed = true;
    }
    void be_flush() {
        if (bn == 0) return;
        try {
            if (bn == 1) be->gemm(bw[0], bj[0].x, bm, bj[0].y, bj[0].ldy);
            else be->gemm_group(bj, bn, bm);
        } catch (const std::exception &e) {
            be_fail(e);
        }
        bn = 0;
    }
    // one stack as FP8G matrices: the device memory (in stacks), or null
    unsigned char *pack_stack(bool nv, const uint8_t *w, const uint8_t *sc, const float *f, size_t E, size_t rows, size_t K) {
        const size_t n = E * rows * K, wb = nv ? n / 2 : n, sbytes = nv ? n / 16 : n / 32, mb = size_t(fp8g_bytes(int64_t(rows), int64_t(K)));
        int shift = 0;
        if (!nv) {  // the largest scale becomes 1; the smallest must stay an e4m3 code
            uint8_t lo = 255, hi = 0;
            for (size_t i = 0; i < sbytes; ++i) lo = std::min(lo, sc[i]), hi = std::max(hi, sc[i]);
            shift = 127 - int(hi);
            if (int(lo) - 127 + shift < -9) return nullptr;
        }
        unsigned long long codes[2] = {0, 0};
        {  // the E2M1 values' e4m3 codes
            static const float e2m1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
            const float *t = sk_fp8_e4m3_table();
            for (unsigned c = 0; c < 16; ++c) {
                unsigned code = 256;
                for (unsigned b = 0; b < 128 && code == 256; ++b)
                    if (t[b] == e2m1[c & 7u]) code = b | (c & 8u ? 128u : 0u);
                if (code == 256) return nullptr;
                codes[c / 8] |= static_cast<unsigned long long>(code) << (8 * (c % 8));
            }
        }
        void *tw = nullptr, *ts = nullptr, *d = nullptr;
        bool ok = cudaMalloc(&tw, wb) == cudaSuccess && cudaMalloc(&ts, sbytes) == cudaSuccess && cudaMalloc(&d, E * mb) == cudaSuccess &&
                  h2d(tw, w, wb) == cudaSuccess && h2d(ts, sc, sbytes) == cudaSuccess && cudaMemsetAsync(d, 0, E * mb, s) == cudaSuccess;
        if (ok) {
            const size_t units = n / 16;
            const unsigned nb = unsigned(std::min<size_t>((units + 255) / 256, size_t(1) << 20));
            auto *tp = static_cast<const unsigned char *>(tw), *sp = static_cast<const unsigned char *>(ts);
            auto *dp = static_cast<unsigned char *>(d);
            if (nv) fp8g_pack_k<true><<<nb, 256, 0, s>>>(tp, sp, dp, unsigned(rows), unsigned(K), unsigned(E), shift, codes[0], codes[1]);
            else fp8g_pack_k<false><<<nb, 256, 0, s>>>(tp, sp, dp, unsigned(rows), unsigned(K), unsigned(E), shift, codes[0], codes[1]);
            ok = cudaGetLastError() == cudaSuccess && cudaStreamSynchronize(s) == cudaSuccess;
            const size_t kp = size_t(fp8g_kp(int64_t(K)));
            std::vector<float> facs(E);
            for (size_t e = 0; e < E; ++e) facs[e] = nv ? f[e] : std::ldexp(1.0f, -shift);
            for (size_t e = 0; e < E && ok; ++e)
                ok = cudaMemcpyAsync(dp + e * mb + rows * kp / 16 * 17, &facs[e], 4, cudaMemcpyHostToDevice, s) == cudaSuccess;
            ok = ok && cudaStreamSynchronize(s) == cudaSuccess;
        }
        if (tw) cudaFree(tw);
        if (ts) cudaFree(ts);
        if (!ok) {
            cudaGetLastError();
            if (d) cudaFree(d);
            return nullptr;
        }
        stacks.push_back(d);
        return static_cast<unsigned char *>(d);
    }
    // one NVFP4 stack as FP4G matrices: the device memory (in stacks), or null
    unsigned char *pack_stack4(const uint8_t *w, const uint8_t *sc, const float *f, size_t E, size_t rows, size_t K) {
        const size_t n = E * rows * K, wb = n / 2, sbytes = n / 16, mb = size_t(fp4g_bytes(int64_t(rows), int64_t(K)));
        void *tw = nullptr, *ts = nullptr, *d = nullptr;
        bool ok = cudaMalloc(&tw, wb) == cudaSuccess && cudaMalloc(&ts, sbytes) == cudaSuccess && cudaMalloc(&d, E * mb) == cudaSuccess &&
                  h2d(tw, w, wb) == cudaSuccess && h2d(ts, sc, sbytes) == cudaSuccess && cudaMemsetAsync(d, 0, E * mb, s) == cudaSuccess;
        auto *dp = static_cast<unsigned char *>(d);
        if (ok) {
            const size_t units = n / 32;
            const unsigned nb = unsigned(std::min<size_t>((units + 255) / 256, size_t(1) << 20));
            fp4g_pack_k<<<nb, 256, 0, s>>>(static_cast<const unsigned char *>(tw), static_cast<const unsigned char *>(ts), dp,
                                          unsigned(rows), unsigned(K), unsigned(E));
            ok = cudaGetLastError() == cudaSuccess && cudaStreamSynchronize(s) == cudaSuccess;
            for (size_t e = 0; e < E && ok; ++e)
                ok = cudaMemcpyAsync(dp + e * mb + fp4g_factor(int64_t(rows), int64_t(K)), f + e, 4, cudaMemcpyHostToDevice, s) ==
                     cudaSuccess;
            ok = ok && cudaStreamSynchronize(s) == cudaSuccess;
        }
        if (tw) cudaFree(tw);
        if (ts) cudaFree(ts);
        if (!ok) {
            cudaGetLastError();
            if (d) cudaFree(d);
            return nullptr;
        }
        stacks.push_back(d);
        return dp;
    }
    bool pack_experts(int layer, int fmt, int n_experts, int hidden, int inter, const uint8_t *w13, const uint8_t *s13, const float *f13,
                      const uint8_t *w2, const uint8_t *s2, const float *f2) override {
        const bool nv = fmt == SK_XFMT_NVFP4;
        if (!be || !be_experts || exact || hidden % 32 || inter % 32 || n_experts <= 0 || n_experts > 1024 || (nv && (!f13 || !f2))) return false;
        bind();
        const size_t E = size_t(n_experts), H = size_t(hidden), I = size_t(inter);
        // NVFP4 at 4 bits where the FP4G tiles take the shape (16-row tiles, 128-column groups)
        const bool f4 = nv && fp4 && H % 128 == 0 && I % 128 == 0 && be->caps().expert_formats & fmt_bit(WFmt::FP4G);
        const WFmt wf = f4 ? WFmt::FP4G : WFmt::FP8G;
        unsigned char *d13 = f4 ? pack_stack4(w13, s13, f13, E, 2 * I, H) : pack_stack(nv, w13, s13, f13, E, 2 * I, H);
        unsigned char *d2 = !d13 ? nullptr : f4 ? pack_stack4(w2, s2, f2, E, H, I) : pack_stack(nv, w2, s2, f2, E, H, I);
        if (!d13 || !d2) return false;  // (a first stack that was packed stays allocated: it is freed with the device)
        std::vector<Backend::ExpertW> t(E);
        auto mbytes = [&](int64_t rows, int64_t cols) { return size_t(f4 ? fp4g_bytes(rows, cols) : fp8g_bytes(rows, cols)); };
        const size_t mb13 = mbytes(int64_t(2 * I), int64_t(H)), mb2 = mbytes(int64_t(H), int64_t(I));
        for (size_t e = 0; e < E; ++e) {
            t[e].w1.fmt = wf, t[e].w1.rows = int64_t(2 * I), t[e].w1.cols = int64_t(H), t[e].w1.data = d13 + e * mb13;
            t[e].w2.fmt = wf, t[e].w2.rows = int64_t(H), t[e].w2.cols = int64_t(I), t[e].w2.data = d2 + e * mb2;
        }
        void *td = nullptr;
        if (cudaMalloc(&td, E * sizeof(Backend::ExpertW)) != cudaSuccess ||
            h2d(td, t.data(), E * sizeof(Backend::ExpertW)) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        stacks.push_back(td);
        xtab[layer] = static_cast<const Backend::ExpertW *>(td);
        xfmt[layer] = wf;
        if (wf == WFmt::FP8G) make_fp8f(layer, d13, d2, E, H, I);
        return true;
    }
    // The MXFP8 experts once more as FP8F, for the prefill GEMM (int4_gemm.cu; the decode tiles keep FP8G),
    // when the GEMM takes the shape and the device has the room (~1.1 GB a layer of Inkling 2 Mini, 8 GB
    // kept free). FULMEN_INK2_F8F=0: none.
    std::map<int, const Backend::ExpertW *> xtab8f;
    void make_fp8f(int layer, const unsigned char *d13, const unsigned char *d2, size_t E, size_t H, size_t I) {
        if (const char *e = std::getenv("FULMEN_INK2_F8F"); e && *e == '0') return;
        if (H % 128 || I % 128 || !fulmen::int4_gemm::available() || !fulmen::int4_gemm::shape_ok(int64_t(H), int64_t(I))) return;
        const size_t f13 = size_t(fp8f_bytes(int64_t(2 * I), int64_t(H))), f2 = size_t(fp8f_bytes(int64_t(H), int64_t(I))), need = E * (f13 + f2);
        size_t freeb = 0, total = 0;
        if (cudaMemGetInfo(&freeb, &total) != cudaSuccess || freeb < need + (size_t(8) << 30)) {
            cudaGetLastError();
            return;
        }
        void *d = nullptr, *td = nullptr;
        if (cudaMalloc(&d, need) != cudaSuccess) {
            cudaGetLastError();
            return;
        }
        auto *o13 = static_cast<unsigned char *>(d), *o2 = o13 + E * f13;
        auto conv = [&](const unsigned char *src, unsigned char *dst, size_t rows, size_t K) {
            const size_t units = E * (rows / 16) * (K / 64) * 32;
            fp8f_from_fp8g_k<<<unsigned(std::min<size_t>((units + 255) / 256, size_t(1) << 20)), 256, 0, s>>>(src, dst, unsigned(rows),
                                                                                                             unsigned(K), unsigned(E));
        };
        conv(d13, o13, 2 * I, H), conv(d2, o2, H, I);
        std::vector<Backend::ExpertW> t(E);
        for (size_t e = 0; e < E; ++e) {
            t[e].w1.fmt = WFmt::FP8F, t[e].w1.rows = int64_t(2 * I), t[e].w1.cols = int64_t(H), t[e].w1.data = o13 + e * f13;
            t[e].w2.fmt = WFmt::FP8F, t[e].w2.rows = int64_t(H), t[e].w2.cols = int64_t(I), t[e].w2.data = o2 + e * f2;
        }
        const bool ok = cudaGetLastError() == cudaSuccess && cudaStreamSynchronize(s) == cudaSuccess &&
                        cudaMalloc(&td, E * sizeof(Backend::ExpertW)) == cudaSuccess && h2d(td, t.data(), E * sizeof(Backend::ExpertW)) == cudaSuccess;
        if (!ok) {
            cudaGetLastError();
            cudaFree(d);
            if (td) cudaFree(td);
            return;
        }
        stacks.push_back(d), stacks.push_back(td);
        xtab8f[layer] = static_cast<const Backend::ExpertW *>(td);
    }
    // the table and format a layer's experts run on for n tokens: FP8F above FULMEN_FP8_GEMM_ROWS (320, as FP4G's
    // FULMEN_FP4_GEMM_ROWS: the decode tiles below it; before the GEMM's compact epilogue the cut was 512, a
    // ~300-token step on the GEMMs then reading the experts at ~1/3 of the memory's rate)
    std::pair<const Backend::ExpertW *, WFmt> xtable(int layer, int64_t n) {
        static const int64_t f8_rows = [] {
            const char *e = std::getenv("FULMEN_FP8_GEMM_ROWS");
            return e && *e ? std::atoll(e) : int64_t(320);
        }();
        const auto f8 = xtab8f.find(layer);
        if (f8 != xtab8f.end() && n > f8_rows) return {f8->second, WFmt::FP8F};
        return {xtab[layer], xfmt[layer]};
    }
    // an fp16 x (Buf::h16) told to the backend before each moe_experts of it
    void x16_hint(Buf x, int64_t n) {
        if (x.h16 && !be->moe_x16(static_cast<const float *>(at(x)), at(x), n, M.d.hidden)) failed = true, why = "CUDA: the backend takes no fp16 x";
    }
    Buf experts_contrib(int layer, Buf x, Buf idx, Buf wt, int64_t n) override {
        const auto it = xtab.find(layer);
        if (it == xtab.end() || !be) return Buf();
        dense_flush(), own_flush();
        const sk_ink2_dims &d = M.d;
        const int64_t k = d.topk, H = d.hidden, I = d.moe_inter;
        Buf contrib = sb("xp_contrib", size_t(n * k) * size_t(H) * 4), scr = sb("xp_glu", size_t(n * k) * size_t(I) * 4);
        if (!contrib.ok() || !scr.ok()) return Buf();
        const auto tf = xtable(layer, n);
        try {
            x16_hint(x, n);
            be->moe_experts(static_cast<float *>(at(contrib)), static_cast<const float *>(at(x)), static_cast<const int32_t *>(at(idx)),
                            static_cast<const float *>(at(wt)), n, k, tf.first, d.n_experts, tf.second, H, I, false, d.gate_softcap,
                            d.up_softcap, static_cast<float *>(at(scr)));
            be->moe_materialize(static_cast<float *>(at(contrib)));  // (rows a path left in expert order: back in pair order)
        } catch (const std::exception &e) {
            be_fail(e);
        }
        return contrib;
    }
    bool experts_packed(int layer, Buf x, Buf idx, Buf wt, Buf out, int64_t n) override {
        const auto it = xtab.find(layer);
        if (it == xtab.end() || !be) return false;
        dense_flush(), own_flush();
        const sk_ink2_dims &d = M.d;
        const int64_t k = d.topk, H = d.hidden, I = d.moe_inter;
        // (the tiles write a pair's row whole: no padding; the GLU's rows are fp16)
        Buf contrib = sb("xp_contrib", size_t(n * k) * size_t(H) * 4), scr = sb("xp_glu", size_t(n * k) * size_t(I) * 4);
        if (!contrib.ok() || !scr.ok()) return false;
        const auto tf = xtable(layer, n);
        try {
            x16_hint(x, n);
            be->moe_experts(static_cast<float *>(at(contrib)), static_cast<const float *>(at(x)), static_cast<const int32_t *>(at(idx)),
                            static_cast<const float *>(at(wt)), n, k, tf.first, d.n_experts, tf.second, H, I, false, d.gate_softcap,
                            d.up_softcap, static_cast<float *>(at(scr)));
            be->moe_reduce(static_cast<float *>(at(out)), static_cast<const float *>(at(contrib)), n, k, H, nullptr);
            static const bool check = std::getenv("FULMEN_INK2_F8F_CHECK") != nullptr;
            if (check && tf.second == WFmt::FP8F) {  // FULMEN_INK2_F8F_CHECK: the FP8G tiles beside it, both read back
                Buf ref = sb("xp_ref", size_t(n) * size_t(H) * 4);
                x16_hint(x, n);
                be->moe_experts(static_cast<float *>(at(contrib)), static_cast<const float *>(at(x)), static_cast<const int32_t *>(at(idx)),
                                static_cast<const float *>(at(wt)), n, k, it->second, d.n_experts, xfmt[layer], H, I, false, d.gate_softcap,
                                d.up_softcap, static_cast<float *>(at(scr)));
                be->moe_reduce(static_cast<float *>(at(ref)), static_cast<const float *>(at(contrib)), n, k, H, nullptr);
                std::vector<float> got(size_t(n * H)), want(size_t(n * H));
                flush(true), wait();
                download(out, got.data(), got.size() * 4), download(ref, want.data(), want.size() * 4);
                double diff = 0, mag = 0;
                for (size_t i = 0; i < got.size(); ++i) diff = std::max(diff, double(std::fabs(got[i] - want[i]))), mag = std::max(mag, double(std::fabs(want[i])));
                std::fprintf(stderr, "ink2 fp8f check: layer %d, %lld tokens: max |diff| %.3g of max |y| %.3g\n", layer, static_cast<long long>(n), diff, mag);
            }
        } catch (const std::exception &e) {
            be_fail(e);
        }
        return true;
    }

    std::unordered_map<std::string, OwnLaunch> owns;
    std::unordered_map<const void *, OwnLaunch> ofast;  // by the name's address (0: not an own kernel)
    bool has(const char *kernel) const override { return own && owns.count(kernel) != 0; }
    // the cache pools as half: the kernels that touch them in their half forms (before any dispatch)
    void kv16() {
        kvsz = 2;
        owns["kvput"] = &launch_own<&k_kvput<__half>>, owns["attn12"] = &launch_own<&k_attn12<__half>>;
#define X(n) kernels[#n] = &launch<&ink2k::h16::n>;
        X(kvstore) X(kv_gather) X(pv1) X(normrope_k) X(kvcopy)
#undef X
        kernels["attn_qk@16"] = &launch<&ink2k::h16::attn_qk>, kernels["attn_qk@4"] = &launch<&ink2k::h4::attn_qk>;
    }
    // own dispatches waiting for the rest of their launch (while the graph says they are
    // independent: batch)
    OwnJobs oj{};
    OwnLaunch ofn = nullptr;
    unsigned oblocks = 0, othreads = 0;
    void own_flush() {
        if (oj.count == 0) return;
        ofn(oj, oblocks, othreads, s);
        oj.count = 0, oblocks = 0;
    }

    int dev = 0;
    bool prof = std::getenv("FULMEN_INK2_PROF") != nullptr;
    bool own = true;  // FULMEN_INK2_CUDA_OWN=0: the shared kernels in place of the small ones below
    cudaStream_t s = nullptr;
    // a sequence's scores and values of long runs: cuBLAS, in TF32 (FULMEN_INK2_CUDA_TF32=0: plain f32)
    cublasHandle_t blas = nullptr;
    void *blas_ws = nullptr;
    std::unordered_map<const void *, Launch> fast[17];                      // kernels by their name's address and tile
    std::unordered_map<const void *, std::pair<void *, size_t> *> sfast;   // scratch by its name's address
    std::string name;
    std::unordered_map<std::string, Launch> kernels;
    std::map<uintptr_t, size_t> allocs;  // managed memory: base -> bytes
    std::unordered_map<std::string, std::pair<void *, size_t>> scratch;
    std::map<const void *, std::pair<void *, size_t>> copies;
    std::vector<void *> stacks, arena;
    std::vector<void *> trash;  // replaced buffers that queued kernels may still read: freed after wait
    std::chrono::steady_clock::time_point t0;

    Cuda() {
        asz = 4, kvsz = 4;
        if (const char *e = std::getenv("FULMEN_INK2_CUDA_OWN")) own = *e != '0';
        qk_mm = true;
#define X(n) owns[#n] = &launch_own<&k_##n>;
        X(norm) X(gatecat) X(route) X(headclip) X(histsave) X(gatedn) X(gateup) X(sconvh) X(gatefn) X(absmax)
        // the embeddings made on the device (FULMEN_INK2_DEV_EMBED=0: by the host, copied in)
        if (const char *e = std::getenv("FULMEN_INK2_DEV_EMBED"); !e || *e != '0') X(embnorm)
        X(absdiff)
        // the draft head's (FULMEN_INK2_CUDA_MK=0: the shared kernels)
        if (const char *e = std::getenv("FULMEN_INK2_CUDA_MK"); !e || *e != '0') {
            X(mixnorm) X(mkstep) X(mkmax1) X(mkmax2) X(normrope)
        }
#undef X
        owns["ares"] = &launch_own_cluster<&k_ares, kAresCl>, owns["aresn"] = &launch_own_cluster<&k_aresn, kAresCl>;
        // (launch bounds for two blocks an SM, 56 registers, spilled: residual attention 7.9 -> 9.3 ms per 1000 tokens)
        if (const char *e = std::getenv("FULMEN_INK2_ARESB"); !e || *e != '0') owns["aresb"] = &launch_own<&k_aresb>, owns["aresnb"] = &launch_own<&k_aresnb>;
        if (const char *e = std::getenv("FULMEN_INK2_CONVMIX"); !e || *e != '0') owns["convmix"] = &launch_own_cluster<&k_convmix3, kAresCl>, owns["convmix1"] = &launch_own_cluster<&k_convmix1, kAresCl>;
        if (const char *e = std::getenv("FULMEN_INK2_CONVMIX_GRAM"); !e || *e != '0') owns["convmix1g"] = &launch_own_cluster<&k_convmix1g, kAresCl>;
        owns["kvput"] = &launch_own<&k_kvput<float>>, owns["attn12"] = &launch_own<&k_attn12<float>>;
#define X(n) kernels[#n] = &launch<&ink2k::t16::n>;
        INK2_PLAIN_KERNELS(X)
#undef X
#define X(n)                                                                                      \
    kernels[#n "@16"] = &launch<&ink2k::t16::n>, kernels[#n "@12"] = &launch<&ink2k::t12::n>;     \
    kernels[#n "@8"] = &launch<&ink2k::t8::n>, kernels[#n "@4"] = &launch<&ink2k::t4::n>;         \
    kernels[#n "@2"] = &launch<&ink2k::t2::n>, kernels[#n "@1"] = &launch<&ink2k::t1::n>;
        INK2_TILED_KERNELS(X)
#undef X
    }
    ~Cuda() override {
        if (cudaSetDevice(dev) != cudaSuccess) return;
        if (s) cudaStreamSynchronize(s);
        graphs_clear();
        for (auto &kv : allocs) cudaFree(reinterpret_cast<void *>(kv.first));
        for (auto &kv : scratch) cudaFree(kv.second.first);
        for (auto &kv : copies) cudaFree(kv.second.first);
        for (void *p : stacks) cudaFree(p);
        for (void *p : arena) cudaFree(p);
        for (void *p : trash) cudaFree(p);
        if (blas) cublasDestroy(blas);
        if (blas_ws) cudaFree(blas_ws);
        for (auto &kv : w16) cudaFree(kv.second);
        for (auto &kv : ptr_cache) cudaFree(kv.second);
        if (pin) cudaFreeHost(pin);
        if (s && !be) cudaStreamDestroy(s);  // (the backend's stream goes with it)
    }

    bool check(cudaError_t e, const char *what) {
        if (e == cudaSuccess) return true;
        if (!failed) why = std::string("CUDA ") + what + ": " + cudaGetErrorString(e);
        failed = true;
        return false;
    }
    void bind() { cudaSetDevice(dev); }
    // Copies and fills on the device's stream, done when they return. (The stream is the backend's,
    // created non-blocking: the legacy default stream's cudaMemcpy and cudaMemset are not ordered
    // with it, and a pageable copy's DMA may still run when cudaMemcpy returns: kernels raced them.)
    cudaError_t h2d(void *d, const void *h, size_t n) {
        const cudaError_t e = cudaMemcpyAsync(d, h, n, cudaMemcpyHostToDevice, s);
        const cudaError_t w = e != cudaSuccess ? e : cudaStreamSynchronize(s);
        if (w == cudaSuccess) pin_off = 0;  // the stream is idle: the staging is free
        return w;
    }
    cudaError_t d2h(void *h, const void *d, size_t n) {
        const cudaError_t e = cudaMemcpyAsync(h, d, n, cudaMemcpyDeviceToHost, s);
        const cudaError_t w = e != cudaSuccess ? e : cudaStreamSynchronize(s);
        if (w == cudaSuccess) pin_off = 0;
        return w;
    }

    // zeroed device memory, or null
    void *dmalloc(size_t bytes, const char *what) {
        void *p = nullptr;
        const size_t len = std::max<size_t>(bytes, 64);
        if (!check(cudaMalloc(&p, len), what)) return nullptr;
        if (!check(cudaMemsetAsync(p, 0, len, s), what)) {
            cudaFree(p);
            return nullptr;
        }
        return p;
    }

    const char *device() const override { return name.c_str(); }

    void *alloc(size_t bytes) override {
        bind();
        void *p = nullptr;
        const size_t len = std::max<size_t>(bytes, 64);
        if (cudaMallocManaged(&p, len, cudaMemAttachGlobal) != cudaSuccess) return nullptr;
        // zeroed on the device: the pages start there
        if (cudaMemsetAsync(p, 0, len, s) != cudaSuccess || cudaStreamSynchronize(s) != cudaSuccess) {
            cudaFree(p);
            return nullptr;
        }
        allocs[reinterpret_cast<uintptr_t>(p)] = len;
        return p;
    }
    // Every alloc onto the device in bulk (FULMEN_INK2_CUDA_SETTLE=0: as kernels fault them in). The
    // host wrote the weights (the int8 copies among them) after the zeroing, so their pages went to
    // the host; a kernel then faulted them back piece by piece, and the matrices first touched by
    // small tiles streamed at ~0.25 TB/s from then on.
    void settle() override {
        const char *e = std::getenv("FULMEN_INK2_CUDA_SETTLE");
        if (e && *e == '0') return;
        bind();
        for (const auto &a : allocs) {
#if CUDART_VERSION >= 13000
            cudaMemLocation loc{};
            loc.type = cudaMemLocationTypeDevice, loc.id = dev;
            cudaMemPrefetchAsync(reinterpret_cast<void *>(a.first), a.second, loc, 0, s);
#else
            cudaMemPrefetchAsync(reinterpret_cast<void *>(a.first), a.second, dev, s);
#endif
        }
        cudaStreamSynchronize(s);
        cudaGetLastError();
    }
    void release(const void *p) override {
        auto it = allocs.find(reinterpret_cast<uintptr_t>(p));
        if (it == allocs.end()) return;
        bind();
        ++mem_gen;
        cudaFree(reinterpret_cast<void *>(it->first));
        allocs.erase(it);
    }

    // (names are literals: the same address is the same name, and saves the string and its hash)
    Buf sb(const char *nm, size_t bytes) override {
        auto &slot = sfast[nm];
        if (!slot) slot = &scratch[nm];
        auto &e = *slot;
        if (e.first && e.second >= bytes) return Buf{e.first, 0};
        bind();
        if (!e.first || e.second < bytes) {
            if (e.first) trash.push_back(e.first), ++mem_gen;
            e.second = std::max<size_t>(bytes + bytes / 4, 1 << 14);
            e.first = dmalloc(e.second, "scratch memory");
            if (!e.first) e.second = 0;
        }
        return Buf{e.first, 0};
    }

    Buf ref(const void *p, size_t bytes) override {
        if (!p) return Buf();
        bind();
        const uintptr_t a = reinterpret_cast<uintptr_t>(p);
        auto it = allocs.upper_bound(a);
        if (it != allocs.begin()) {
            --it;
            if (a >= it->first && a + bytes <= it->first + it->second) return Buf{reinterpret_cast<void *>(it->first), a - it->first};
        }
        auto &c = copies[p];
        if (!c.first || c.second < bytes) {
            if (c.first) trash.push_back(c.first), ++mem_gen;
            c.first = dmalloc(bytes, "a host vector's copy"), c.second = c.first ? bytes : 0;
            if (c.first && !check(h2d(c.first, p, bytes), "copying a host vector")) return Buf();
        }
        return Buf{c.first, 0};
    }

    Buf copy(const void *p, size_t bytes) override { return experts(p, bytes); }
    Buf experts(const void *p, size_t bytes) override {
        bind();
        void *d = nullptr;
        if (cudaMalloc(&d, std::max<size_t>(bytes, 64)) != cudaSuccess) return Buf();
        if (h2d(d, p, bytes) != cudaSuccess) {
            cudaFree(d);
            return Buf();
        }
        stacks.push_back(d);
        return Buf{d, 0};
    }
    bool experts_words(const void *) const override { return true; }  // the copies are aligned
    Buf fresh(size_t bytes) override {
        bind();
        void *p = dmalloc(bytes, "arena memory");
        if (p) arena.push_back(p);
        return Buf{p, 0};
    }
    void arena_clear() override {
        bind();
        ++mem_gen;
        for (void *p : arena) cudaFree(p);
        arena.clear();
    }

    // A step's tables and embeddings go through pinned memory, so the copies are queued without the
    // host waiting on each (seven a token step, ~10 us apart when each was synchronised). The staging
    // is reused once the stream is idle (wait, and the synchronising copies); what does not fit is
    // copied as before.
    static constexpr size_t kPin = size_t(16) << 20;
    char *pin = nullptr;
    size_t pin_off = 0;
    bool pin_tried = false;
    void upload(Buf b, const void *src, size_t bytes) override {
        bind();
        if (!b.ok() || !bytes) return;
        char *dst = static_cast<char *>(b.h) + b.off;
        if (!pin && !pin_tried) {
            pin_tried = true;
            if (cudaMallocHost(&pin, kPin) != cudaSuccess) pin = nullptr, cudaGetLastError();
        }
        if (pin && pin_off + bytes <= kPin) {
            std::memcpy(pin + pin_off, src, bytes);
            check(cudaMemcpyAsync(dst, pin + pin_off, bytes, cudaMemcpyHostToDevice, s), "upload");
            pin_off += (bytes + 255) / 256 * 256;
            return;
        }
        check(h2d(dst, src, bytes), "upload");
    }
    // the device's logits after a step (device memory), for a sampler on the device
    void *raw(Buf b) override { return b.ok() ? static_cast<char *>(b.h) + b.off : nullptr; }
    Backend *sampler() override { return be.get(); }
    void download(Buf b, void *dst, size_t bytes) override {
        bind();
        if (b.ok() && bytes) check(d2h(dst, static_cast<char *>(b.h) + b.off, bytes), "download");
    }

    void dispatch(const char *kernel, int tile, const PC &p, const Buf *bufs, int n, size_t x, size_t y, size_t z) override {
        if (!batching) dense_flush();
        if (tile == 0) {
            auto of = ofast.find(kernel);
            if (of == ofast.end()) {
                const auto it = owns.find(kernel);
                of = ofast.emplace(kernel, own && it != owns.end() ? it->second : nullptr).first;
            }
            if (of->second) {  // x: the threads a block wants (up to 1024, in whole warps), y: the blocks
                const unsigned threads = unsigned(std::min<size_t>(1024, (x + 31) / 32 * 32));
                if (n > kMaxBufs || y >= (size_t(1) << 30)) {
                    failed = true, why = std::string("kernel ") + kernel + ": a grid past what a launch takes";
                    return;
                }
                if (oj.count != 0 && (!batching || ofn != of->second || oj.count == 8 || othreads != threads || oblocks + y >= (size_t(1) << 30)))
                    own_flush();
                OwnJob &j = oj.j[oj.count++];
                j.p = p, j.first = oblocks;
                for (int i = 0; i < kMaxBufs; ++i) j.b.p[i] = i < n && bufs[i].h ? static_cast<char *>(bufs[i].h) + bufs[i].off : nullptr;
                ofn = of->second, othreads = threads, oblocks += unsigned(y);
                if (!batching) own_flush();
                return;
            }
        }
        own_flush();
        Launch &fn = fast[tile >= 0 && tile <= 16 ? tile : 0][kernel];
        if (!fn) {
            std::string key = kernel;
            if (tile) key += "@" + std::to_string(tile);
            const auto it = kernels.find(key);
            if (it != kernels.end()) fn = it->second;
        }
        if (!fn || n > kMaxBufs || x >= (size_t(1) << 32) || y >= (size_t(1) << 32) || z >= (size_t(1) << 32) ||
            (x * y * z + kBlock - 1) / kBlock >= (size_t(1) << 31)) {
            failed = true, why = std::string("no kernel ") + kernel + ", or a grid past what a launch takes";
            return;
        }
        KB b{};
        for (int i = 0; i < n; ++i) b.p[i] = bufs[i].h ? static_cast<char *>(bufs[i].h) + bufs[i].off : nullptr;
        fn(p, b, x, y, z, s);
    }

    static void *at(Buf b) { return static_cast<char *>(b.h) + b.off; }
    static bool on(Buf b, size_t align) { return b.ok() && reinterpret_cast<uintptr_t>(at(b)) % align == 0; }
    bool batching = false;
    void dense_flush() { be_flush(), blas_flush(), dk_flush(); }
    // k_dk's products waiting for their launch (a batch's, of one row count); their x as f32
    // (made fp16 at the flush, once each)
    DkJobs dq{};
    const float *dq_x[kDkMaxJobs] = {};
    int dq_n = 0;
    int64_t dq_m = 0;
    bool dk_on = true, dk_all = false;  // FULMEN_INK2_DK=2: every product it takes
    bool blas_batched = true;           // products of one shape in a flush as one batched GEMM (FULMEN_INK2_BLAS_BATCHED=0: one at a time)
    int dk_bmax = 16;                   // batches up to this many rows (FULMEN_INK2_DK_BMAX)
    int dk_lo = 2, dk_hi = 32, dk_smax = 8, dk_want = 264;  // rows k_dk takes; splits at most; blocks wanted (two an SM)
    unsigned *dk_cnt = nullptr;                            // the tiles' counts (zero between uses)
    static constexpr int kDkCounts = 4096;
    void dk_flush() {
        const int nq = dq_n;
        dq_n = 0;
        if (nq == 0 || failed) return;
        const int M = int(dq_m);
        const bool big = M > 16;
        const int BM = big ? 128 : 64, SB = big ? 128 : 256;  // (DkCfg below)
        X16Jobs xj{};
        int nx = 0;
        static const char *const names[kDkMaxJobs] = {"dkx0", "dkx1", "dkx2", "dkx3", "dkx4", "dkx5", "dkx6", "dkx7"};
        unsigned n4max = 0;
        int64_t tiles = 0;
        for (int i = 0; i < nq; ++i) {
            DkJob &j = dq.j[i];
            int k = 0;
            while (k < nx && xj.src[k] != dq_x[i]) ++k;
            if (k == nx) {
                Buf xb = sb(names[nx], size_t(M) * size_t(j.k) * 2);
                if (!xb.ok()) {
                    failed = true, why = "CUDA: no scratch for x as fp16";
                    return;
                }
                xj.src[nx] = dq_x[i], xj.dst[nx] = static_cast<__half *>(xb.h), xj.n4[nx] = unsigned(M * j.k / 4);
                n4max = std::max(n4max, xj.n4[nx]), ++nx;
            }
            j.x = xj.dst[k];
            j.tiles = (j.n + BM - 1) / BM;
            tiles += j.tiles;
        }
        xj.per = std::max(1u, std::min(32u, (n4max + 255) / 256));
        launch_dep(x16m_k, xj.per * unsigned(nx), 256u, s, xj);
        const int S = int(std::max<int64_t>(1, std::min<int64_t>(dk_smax, dk_want / std::max<int64_t>(1, tiles))));
        int64_t blocks = 0, pfl = 0, cn = 0;
        for (int i = 0; i < nq; ++i) {
            DkJob &j = dq.j[i];
            const int nst = j.k * (j.f16 ? 2 : 1) / SB;
            j.splits = std::max(1, std::min(S, nst / 2));
            j.block0 = int(blocks);
            blocks += int64_t(j.tiles) * j.splits;
            if (j.splits > 1) j.part = reinterpret_cast<float *>(pfl), j.cnt = dk_cnt + cn, pfl += int64_t(j.splits) * M * j.n, cn += j.tiles;
        }
        if (cn > kDkCounts) {
            failed = true, why = "CUDA: k_dk's counts";
            return;
        }
        if (pfl) {
            Buf pb = sb("dk_part", size_t(pfl) * 4);
            if (!pb.ok()) {
                failed = true, why = "CUDA: no scratch for k_dk's partials";
                return;
            }
            for (int i = 0; i < nq; ++i)
                if (dq.j[i].splits > 1) dq.j[i].part = static_cast<float *>(pb.h) + reinterpret_cast<intptr_t>(dq.j[i].part);
        }
        dq.n = nq, dq.m = M;
        if (M <= 8) dk_launch<DkCfg<1, 1, 2, 256>>(unsigned(blocks));
        else if (M <= 16) dk_launch<DkCfg<1, 2, 2, 256>>(unsigned(blocks));
        else if (M <= 24) dk_launch<DkCfg<2, 3, 2, 128>>(unsigned(blocks));
        else dk_launch<DkCfg<2, 4, 2, 128>>(unsigned(blocks));
        if (dk_check && blas) dk_verify(M);
    }
    // FULMEN_INK2_DK_CHECK=1: each product again by cuBLAS on the fp16 copy, compared (stderr)
    bool dk_check = false;
    int dk_checked = 0;
    void dk_verify(int M) {
        for (int i = 0; i < dq.n; ++i) {
            const DkJob &j = dq.j[i];
            const __half *wp = j.f16 ? static_cast<const __half *>(j.w) : w16_of(j.w, true, j.sc, j.n, j.k);
            Buf rb = sb("dk_ref", size_t(M) * size_t(j.n) * 4);
            const float one = 1.0f, zero = 0.0f;
            if (!wp || !rb.ok() ||
                cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, j.n, M, j.k, &one, wp, CUDA_R_16F, j.k, j.x, CUDA_R_16F, j.k, &zero, rb.h,
                             CUDA_R_32F, j.n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
                std::fprintf(stderr, "dk check: no reference\n");
                continue;
            }
            std::vector<float> a(size_t(M) * j.ldy), r(size_t(M) * j.n);
            cudaStreamSynchronize(s);
            cudaMemcpy(a.data(), j.y, a.size() * 4, cudaMemcpyDeviceToHost), cudaMemcpy(r.data(), rb.h, r.size() * 4, cudaMemcpyDeviceToHost);
            double md = 0.0, mr = 0.0;
            for (int m = 0; m < M; ++m)
                for (int n = 0; n < j.n; ++n)
                    md = std::max(md, double(std::fabs(a[size_t(m) * j.ldy + n] - r[size_t(m) * j.n + n]))),
                    mr = std::max(mr, double(std::fabs(r[size_t(m) * j.n + n])));
            if (dk_checked++ < 60 || md > 1e-2 * mr || md != md)
                std::fprintf(stderr, "dk check: M %d n %d k %d f16 %d splits %d: max |diff| %.3g, max |ref| %.3g\n", M, j.n, j.k, j.f16,
                             j.splits, md, mr);
        }
    }
    template <class CF>
    void dk_launch(unsigned blocks) {
        static const bool set = cudaFuncSetAttribute(k_dk<CF>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(CF::SMEM)) == cudaSuccess;
        (void)set;
        launch_dep_smem(k_dk<CF>, blocks, unsigned(CF::THREADS), CF::SMEM, s, dq);
    }
    // a product k_dk takes: queued (flushed now unless batching), true; else false
    bool dk_dense(Buf W, bool w8, Buf sc, int64_t rows, int64_t cols, Buf x, Buf y, int64_t n, float cap) {
        if (!dk_on || exact || n < dk_lo || n > dk_hi || cols % 256 || rows >= (int64_t(1) << 30) || !dk_cnt) return false;
        // where it is faster (measured): a batch of up to 16 rows (q, og, k, v, rel and sink: 22.9 -> 16.4
        // us at 8 rows), the output head above 16 (414 -> 226 us at 32). A lone matrix of a few
        // thousand rows (o, the router) or the gates' c_down above 16 rows ran slower than the
        // backend's tile or cuBLAS: its blocks are few, each stage's MMAs wait on one another.
        if (!dk_all && !(n <= dk_bmax ? batching : rows >= 16384)) return false;
        const void *wd = w8 ? at(W) : w16_of(at(W), false, nullptr, rows, cols);
        if (!wd) return false;
        if (!batching) own_flush();
        be_flush(), blas_flush();
        if (dq_n != 0 && (!batching || dq_n == kDkMaxJobs || dq_m != n || cap > 0.0f)) dk_flush();
        DkJob &j = dq.j[dq_n];
        j = DkJob{};
        j.w = wd, j.sc = w8 ? static_cast<const float *>(at(sc)) : nullptr, j.y = static_cast<float *>(at(y));
        j.n = int(rows), j.k = int(cols), j.ldy = int(rows), j.f16 = !w8;
        dq_x[dq_n++] = static_cast<const float *>(at(x)), dq_m = n;
        if (!batching || cap > 0.0f) dk_flush();
        const size_t ny = size_t(n) * size_t(rows);
        if (cap > 0.0f) launch_dep(softcap_k, unsigned((ny + 255) / 256), 256u, s, static_cast<float *>(at(y)), ny, cap);
        return true;
    }
    void batch(bool on) override {
        if (!on) dense_flush(), own_flush();
        batching = on, x16n = 0, x16next = 0;  // (a batch's converted inputs are its own)
    }
    struct X16 {
        const void *src;
        size_t nx;
        void *h;
    };
    X16 x16c[4] = {};
    int x16n = 0, x16next = 0;
    std::unordered_map<const void *, __half *> w16;  // dense matrices as fp16, by their address on the device
    // a matrix as fp16 (bf16, or int8 codes times their row's scale; made on first use, kept), into
    // dst when given (a fused copy's rows)
    __half *w16_of(const void *key, bool w8, const float *sc, int64_t rows, int64_t cols, __half *dst = nullptr) {
        if (!dst) {
            auto it = w16.find(key);
            if (it != w16.end()) return it->second;
        }
        const size_t n8 = size_t(rows) * size_t(cols) / 8;
        __half *wp = dst;
        if (!wp) {
            void *d = nullptr;
            if (cudaMalloc(&d, n8 * 16) != cudaSuccess) {
                cudaGetLastError();
                return nullptr;
            }
            wp = static_cast<__half *>(d), w16[key] = wp;
        }
        if (w8) w16_k<true><<<unsigned((n8 + 255) / 256), 256, 0, s>>>(key, sc, wp, size_t(rows), size_t(cols));
        else w16_k<false><<<unsigned((n8 + 255) / 256), 256, 0, s>>>(key, nullptr, wp, size_t(rows), size_t(cols));
        return wp;
    }
    // A batch's products of more rows than the tiles take, waiting for the flush: there the products
    // of one x are one GEMM on a fused fp16 copy of their matrices (made on first use, kept: q, og,
    // rel and sink are one, as vLLM's qkvr), its rows split into their outputs.
    struct BlasJob {
        const void *w;
        bool w8;
        const float *sc;
        int64_t rows, cols;
        const void *x;
        float *y;
        int64_t n;
        bool xh;  // x is fp16 already (Buf::h16)
    };
    static constexpr int kMaxBq = 16;
    BlasJob bq[kMaxBq];
    int bq_n = 0;
    std::map<std::vector<const void *>, std::pair<__half *, int64_t>> wcat;  // fused copies: (copy, rows)
    std::map<std::vector<const void *>, void **> ptr_cache;  // batched GEMMs' pointer arrays, by their pointers (never freed before the end: recordings read them)
    // A batch of 17 to 32 rows whose products are large together (the attention's q, og, k, v, rel and sink;
    // k_wp and v_wp on full layers) on their int8 codes in one launch (thin8.h): no fused fp16 copies, no
    // splits, no break in the chain of programmatic launches. 32-row step: the group 22.4 (core layers) or
    // 17.2 us (+ ~2 of splits) on cuBLAS against 14.9 (cold L2). The kernel's copies of the matrices are
    // made on first use (the bf16 ones, sink, k_wp and v_wp, quantised per row as quant8 does); not in a
    // recording (the step then takes cuBLAS). FULMEN_INK2_THIN8=0: never; FULMEN_INK2_THIN8_ROWS: the
    // batch's matrices' rows from which (2048).
    bool t8_on = false, t8_pdl = true;  // (FULMEN_INK2_THIN8_PDL=0: launched after the kernel before ends)
    int64_t t8_rows = 2048;
    std::unordered_map<const void *, std::pair<void *, const float *>> t8w;
    std::pair<void *, const float *> t8_weights(const BlasJob &a) {
        if (const auto it = t8w.find(a.w); it != t8w.end()) return it->second;
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(s, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) return {nullptr, nullptr};
        const int8_t *codes = static_cast<const int8_t *>(a.w);
        const float *sc = a.sc;
        if (!a.w8) {
            void *q = nullptr, *f = nullptr;
            if (cudaMalloc(&q, size_t(a.rows * a.cols)) != cudaSuccess || cudaMalloc(&f, size_t(a.rows) * 4) != cudaSuccess) {
                cudaGetLastError();
                return {nullptr, nullptr};
            }
            thin8::quant_rows(static_cast<int8_t *>(q), static_cast<float *>(f), static_cast<const uint16_t *>(a.w), a.rows, a.cols, s);
            codes = static_cast<const int8_t *>(q), sc = static_cast<const float *>(f);
        }
        void *d = nullptr;
        if (cudaMalloc(&d, thin8::i8f_bytes(a.rows, a.cols)) != cudaSuccess) {
            cudaGetLastError();
            return {nullptr, nullptr};
        }
        thin8::make_i8f(d, codes, a.rows, a.cols, s);
        return t8w[a.w] = {d, sc};
    }
    bool t8_flush(int nq) {
        const int64_t n = bq[0].n;
        if (n < kGemvMaxRows + 1 || n > thin8::kMaxRows || nq > thin8::kMaxJobs) return false;
        int64_t rows = 0;
        for (int i = 0; i < nq; ++i) {
            const BlasJob &a = bq[i];
            if (!a.xh || a.cols % 128 || a.n != n) return false;
            rows += a.rows;
        }
        if (rows < t8_rows) return false;
        thin8::Job J[thin8::kMaxJobs];
        for (int i = 0; i < nq; ++i) {
            const BlasJob &a = bq[i];
            const auto w = t8_weights(a);
            if (!w.first) return false;
            J[i] = thin8::Job{w.first, w.second, static_cast<const __half *>(a.x), a.y, int(a.rows), int(a.cols)};
        }
        return thin8::run(J, nq, int(n), g_pdl && t8_pdl, s);
    }
    void blas_flush() {
        const int nq = bq_n;
        bq_n = 0;
        if (nq == 0) return;
        if (t8_on && t8_flush(nq)) return;
        // the groups (the products of one x), then: their x's as fp16 in one launch, the GEMMs, the
        // fused groups' rows split into their outputs in one launch (each was a launch of its own,
        // and cuBLAS's kernels break the chain of programmatic launches around them)
        struct Grp {
            int j[8], g;
            int64_t total, xi;
            const __half *wp;
            float *out;
        };
        Grp gs[kMaxBq];
        int ng = 0;
        bool done[kMaxBq] = {};
        // (steps of more than FULMEN_INK2_BLAS_FUSE_ROWS (512) rows: no fused copies, each product into its
        // own output; a prompt chunk's GEMMs are large enough alone, and the split of the fused result was
        // a pass over all of it: c=32 first token ~498 -> ~485 ms, the same bits)
        static const int64_t fuse_rows = [] {
            const char *e = std::getenv("FULMEN_INK2_BLAS_FUSE_ROWS");
            return e && *e ? std::atoll(e) : int64_t(512);
        }();
        const bool fuse = bq[0].n <= fuse_rows;
        for (int i = 0; i < nq; ++i) {
            if (done[i]) continue;
            Grp &G = gs[ng++];
            G.g = 0;
            for (int j = i; j < nq && G.g < (fuse ? 8 : 1); ++j)
                if (!done[j] && bq[j].x == bq[i].x && bq[j].cols == bq[i].cols) G.j[G.g++] = j, done[j] = true;
        }
        X16Jobs xj{};
        int nx = 0;
        unsigned n4max = 0;
        static const char *const xnames[kDkMaxJobs] = {"x16q0", "x16q1", "x16q2", "x16q3", "x16q4", "x16q5", "x16q6", "x16q7"};
        auto x16_launch = [&] {
            if (nx == 0) return;
            // (32 blocks an input for decode-sized ones; a prompt chunk's x, ~100 MB, wants the whole GPU:
            // 32 blocks converted a 6802-row gate input in ~0.4 ms)
            xj.per = std::max(1u, std::min(n4max > (1u << 16) ? 528u : 32u, (n4max + 255) / 256));
            launch_dep(x16m_k, xj.per * unsigned(nx), 256u, s, xj);
            xj = X16Jobs{}, nx = 0, n4max = 0;
        };
        std::vector<const void *> xsrc;
        std::vector<__half *> xdst;
        int64_t cat_floats = 0;
        for (int k = 0; k < ng && !failed; ++k) {
            Grp &G = gs[k];
            const BlasJob &a = bq[G.j[0]];
            const int64_t cols = a.cols;
            // x as fp16, once for every group of it
            int xi = 0;
            while (xi < int(xsrc.size()) && xsrc[size_t(xi)] != a.x) ++xi;
            if (xi == int(xsrc.size())) {
                if (xi >= kDkMaxJobs) {
                    failed = true, why = "CUDA: too many inputs in a batch";
                    return;
                }
                if (a.xh) {  // fp16 already: its producer wrote it so
                    xsrc.push_back(a.x), xdst.push_back(static_cast<__half *>(const_cast<void *>(a.x)));
                } else {
                    Buf xb = sb(xnames[xi], size_t(a.n * cols) * 2);
                    if (!xb.ok()) {
                        failed = true, why = "CUDA: no scratch for x as fp16";
                        return;
                    }
                    xsrc.push_back(a.x), xdst.push_back(static_cast<__half *>(xb.h));
                    xj.src[nx] = static_cast<const float *>(a.x), xj.dst[nx] = static_cast<__half *>(xb.h), xj.n4[nx] = unsigned(a.n * cols / 4);
                    n4max = std::max(n4max, xj.n4[nx]), ++nx;
                }
            }
            G.xi = xi;
            G.total = a.rows, G.out = a.y, G.wp = nullptr;
            if (G.g == 1) {
                G.wp = w16_of(a.w, a.w8, a.sc, a.rows, cols);
            } else {
                std::vector<const void *> key;
                for (int q = 0; q < G.g; ++q) key.push_back(bq[G.j[q]].w);
                auto it = wcat.find(key);
                if (it == wcat.end()) {
                    int64_t rows = 0;
                    for (int q = 0; q < G.g; ++q) rows += bq[G.j[q]].rows;
                    void *d = nullptr;
                    if (cudaMalloc(&d, size_t(rows) * size_t(cols) * 2) != cudaSuccess) {
                        cudaGetLastError();
                        failed = true, why = "CUDA: no memory for a fused fp16 copy";
                        return;
                    }
                    int64_t off = 0;
                    for (int q = 0; q < G.g; ++q) {
                        const BlasJob &b = bq[G.j[q]];
                        w16_of(b.w, b.w8, b.sc, b.rows, cols, static_cast<__half *>(d) + off * cols);
                        off += b.rows;
                    }
                    it = wcat.emplace(key, std::make_pair(static_cast<__half *>(d), rows)).first;
                }
                G.wp = it->second.first, G.total = it->second.second;
                G.out = reinterpret_cast<float *>(cat_floats);  // (an offset in the fused results' scratch, for now)
                cat_floats += a.n * G.total;
            }
            if (!G.wp) {
                failed = true, why = "CUDA: no fp16 copy of a matrix";
                return;
            }
        }
        x16_launch();
        float *cat = nullptr;
        if (cat_floats) {
            Buf ob = sb("blas_cat", size_t(cat_floats) * 4);
            if (!ob.ok()) {
                failed = true, why = "CUDA: no scratch for a fused product";
                return;
            }
            cat = static_cast<float *>(ob.h);
        }
        CatSplits cs{};
        unsigned work = 0;
        for (int k = 0; k < ng; ++k)
            if (gs[k].g > 1) gs[k].out = cat + reinterpret_cast<intptr_t>(gs[k].out);
        // groups of one shape (rows, columns, n) as one batched GEMM (a layer's gates: their down
        // products, then their forget and gain products; k and v of a full layer)
        bool gdone[kMaxBq] = {};
        for (int k = 0; k < ng && !failed; ++k) {
            if (gdone[k]) continue;
            const BlasJob &a = bq[gs[k].j[0]];
            int mem[kMaxBq], nm = 0;
            for (int q = k; q < ng && nm < 16; ++q) {
                const BlasJob &bqq = bq[gs[q].j[0]];
                if (!gdone[q] && gs[q].total == gs[k].total && bqq.cols == a.cols && bqq.n == a.n) mem[nm++] = q, gdone[q] = true;
            }
            const float one = 1.0f, zero = 0.0f;
            // (row-major [a][b] is column-major b x a: y^T = W x^T)
            if (nm == 1 || !blas_batched) {
                for (int q = 0; q < nm; ++q) {
                    const Grp &G = gs[mem[q]];
                    if (cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, int(G.total), int(a.n), int(a.cols), &one, G.wp, CUDA_R_16F, int(a.cols),
                                     xdst[size_t(G.xi)], CUDA_R_16F, int(a.cols), &zero, G.out, CUDA_R_32F, int(G.total), CUBLAS_COMPUTE_32F,
                                     CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
                        failed = true, why = "CUDA: cublasGemmEx failed";
                        return;
                    }
                }
            } else {
                PtrSet ps{};
                for (int q = 0; q < nm; ++q) {
                    const Grp &G = gs[mem[q]];
                    ps.p[q] = G.wp, ps.p[nm + q] = xdst[size_t(G.xi)], ps.p[2 * nm + q] = G.out;
                }
                ps.n = unsigned(3 * nm);
                // the pointer arrays of a set seen before (kept on the device, written once when it was new
                // and not being recorded): a step's recording then has no k_ptrs (~80 us a 32-row step)
                void **pp = nullptr;
                const std::vector<const void *> pkey(ps.p, ps.p + ps.n);
                if (const auto pc = ptr_cache.find(pkey); pc != ptr_cache.end()) pp = pc->second;
                cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                if (!pp && ptr_cache.size() < 65536 && cudaStreamIsCapturing(s, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone) {
                    void *d = nullptr;
                    if (cudaMalloc(&d, 48 * sizeof(void *)) == cudaSuccess) {
                        launch_dep(k_ptrs, 1u, 64u, s, ps, static_cast<const void **>(d));
                        pp = static_cast<void **>(d), ptr_cache.emplace(pkey, pp);
                    } else {
                        cudaGetLastError();
                    }
                }
                if (!pp) {
                    Buf pb = sb("blas_ptrs", 48 * sizeof(void *));
                    if (!pb.ok()) {
                        failed = true, why = "CUDA: no scratch for a batched GEMM's pointers";
                        return;
                    }
                    launch_dep(k_ptrs, 1u, 64u, s, ps, static_cast<const void **>(pb.h));
                    pp = static_cast<void **>(pb.h);
                }
                if (cublasGemmBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, int(gs[k].total), int(a.n), int(a.cols), &one, pp, CUDA_R_16F,
                                        int(a.cols), pp + nm, CUDA_R_16F, int(a.cols), &zero, pp + 2 * nm, CUDA_R_32F, int(gs[k].total), nm,
                                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
                    failed = true, why = "CUDA: cublasGemmBatchedEx failed";
                    return;
                }
            }
        }
        for (int k = 0; k < ng && !failed; ++k) {
            Grp &G = gs[k];
            const BlasJob &a = bq[G.j[0]];
            if (G.g > 1) {
                if (cs.ng == kMaxCatGroups) {
                    cs.start[cs.ng] = work;
                    launch_dep(cat_splits_k, (work + 255) / 256, 256u, s, cs);
                    cs = CatSplits{}, work = 0;
                }
                CatSplit &c = cs.g[cs.ng];
                c.src = G.out, c.count = unsigned(G.g), c.n = unsigned(a.n);
                for (int q = 0; q < G.g; ++q) c.dst[q] = bq[G.j[q]].y, c.off[q + 1] = c.off[q] + unsigned(bq[G.j[q]].rows);
                cs.start[cs.ng++] = work;
                work += unsigned(a.n * G.total / 4);
            }
        }
        if (cs.ng) {
            cs.start[cs.ng] = work;
            launch_dep(cat_splits_k, (work + 255) / 256, 256u, s, cs);
        }
    }
    // the experts' x as fp16 rows (moe_x16: the FP4G / FP8G tiles and the GEMMs read only those)
    bool experts_x16() const override { return be != nullptr && be_experts; }
    // fp16 x for the cuBLAS products (above the tile rows; k_dk then takes only an f32 x: the output head's;
    // FULMEN_INK2_XH=0: never)
    int64_t dense16_rows() const override {
        static const bool on = [] {
            const char *e = std::getenv("FULMEN_INK2_XH");
            return !e || *e != '0';
        }();
        return on && be && be_dense && blas && !exact ? kGemvMaxRows + 1 : 0;
    }
    bool dense(Buf W, bool w8, Buf sc, int64_t rows, int64_t cols, Buf x, Buf y, int64_t n, float cap) override {
        if (!be || !be_dense || !on(W, 16) || !on(x, 16) || !on(y, 16) || cols % 8 || rows >= (int64_t(1) << 31) || n >= (int64_t(1) << 31))
            return false;
        // The matrix as fp16 (made on first use, kept): bf16 matrices' tiles and every matrix's
        // products of many rows read it, with x as fp16: 11 bits of each input, as the Apple path's
        // half activations and weights, both exact in the MMA. (bf16 activations, 8 bits, Inkling 2's
        // answers did not survive.) int8 matrices keep their codes for the tiles (half the bytes).
        // FULMEN_INK2_CUDA_EXACT=1: f32 activations (the tiles on the bf16 matrix, the rest the
        // graph's f32 kernels).
        if (x.h16 && (n < dense16_rows() || dense16_rows() == 0)) {  // (the graph asks only where it may)
            failed = true, why = "CUDA: an fp16 x below dense16_rows";
            return true;
        }
        if (!x.h16 && dk_dense(W, w8, sc, rows, cols, x, y, n, cap)) return true;  // (2 to 32 rows)
        const bool tile = n <= kGemvMaxRows;
        if (!tile && (exact || !blas)) return false;  // (the graph's f32 kernels)
        __half *wp = nullptr;
        if (!exact && tile && !w8) wp = w16_of(at(W), false, nullptr, rows, cols);  // (the bf16 tiles read the fp16 copy)
        if (!exact && !tile && !(batching && cap == 0.0f && rows % 4 == 0)) dense_flush(), own_flush();
        if (!tile && batching && cap == 0.0f && rows % 4 == 0) {  // (fused with the batch's others of its x at the flush)
            if (bq_n == kMaxBq || (bq_n != 0 && bq[0].n != n)) blas_flush();
            bq[bq_n++] = BlasJob{at(W), w8, w8 ? static_cast<const float *>(at(sc)) : nullptr, rows, cols, at(x), static_cast<float *>(at(y)), n, x.h16};
            return true;
        }
        if (!tile) {
            if (!wp) wp = w16_of(at(W), w8, w8 ? static_cast<const float *>(at(sc)) : nullptr, rows, cols);
            if (!wp) return false;
            const size_t nx = size_t(n) * size_t(cols);
            // x as fp16: within a batch (whose products leave their inputs alone) a converted x is
            // kept for the next product of the same x (q, og, rel and sink share one); an h16 x is fp16 already
            void *xh = x.h16 ? at(x) : nullptr;
            for (int i = 0; batching && !xh && i < x16n; ++i)
                if (x16c[i].src == at(x) && x16c[i].nx == nx) xh = x16c[i].h;
            if (!xh) {
                static const char *const names[4] = {"x16", "x16b", "x16c", "x16d"};
                const int slot = batching ? x16next++ % 4 : 0;
                Buf xb = sb(names[slot], nx * 2);
                if (!xb.ok()) return false;
                launch_dep(x16_k, unsigned((nx / 4 + 255) / 256), 256u, s, static_cast<const float *>(at(x)), static_cast<__half *>(xb.h), nx / 4);
                xh = xb.h;
                if (batching) x16c[slot] = {at(x), nx, xh}, x16n = std::min(x16n + 1, 4);
            }
            float *yp = static_cast<float *>(at(y));
            const float one = 1.0f, zero = 0.0f;
            // (row-major [a][b] is column-major b x a: y^T = W x^T)
            if (cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, int(rows), int(n), int(cols), &one, wp, CUDA_R_16F, int(cols), xh, CUDA_R_16F,
                             int(cols), &zero, yp, CUDA_R_32F, int(rows), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
                failed = true, why = "CUDA: cublasGemmEx failed";
            const size_t ny = size_t(n) * size_t(rows);
            if (cap > 0.0f) launch_dep(softcap_k, unsigned((ny + 255) / 256), 256u, s, yp, ny, cap);
            return true;
        }
        {
            // the backend's tiles: on the fp16 copy with x as fp16, else on the int8 codes with x as
            // fp16 too (set_half_int8; exact: f32 x, TF32 high and low parts); independent products
            // in one launch
            if (!batching) own_flush();
            if (bn != 0 && (!batching || bn == kMaxBe || bm != n || cap > 0.0f)) be_flush();
            Weight &w = bw[bn];
            w = Weight();
            w.fmt = wp ? WFmt::F16 : w8 ? WFmt::INT8 : WFmt::BF16, w.rows = rows, w.cols = cols;
            w.data = wp ? static_cast<const void *>(wp) : at(W);
            w.scale = w8 && !wp ? static_cast<const float *>(at(sc)) : nullptr;
            bj[bn] = Backend::GemmJob{&w, static_cast<const float *>(at(x)), static_cast<float *>(at(y)), rows, false};
            bn++, bm = n;
            if (!batching || cap > 0.0f) be_flush();
            const size_t ny = size_t(n) * size_t(rows);
            if (cap > 0.0f) launch_dep(softcap_k, unsigned((ny + 255) / 256), 256u, s, static_cast<float *>(at(y)), ny, cap);
            return true;
        }
    }

    // (heads at once: the strides are a head's rows)
    bool matmul(Buf S, Buf V, Buf O, int64_t heads, int64_t n, int64_t nk, int64_t D, int64_t ldT, int64_t ldD) override {
        if (!blas || !S.ok() || !V.ok() || !O.ok()) return false;
        dense_flush(), own_flush();
        const float one = 1.0f, zero = 0.0f;
        // O^T [D x n] = V^T [D x nk] S^T [nk x n]
        if (cublasSgemmStridedBatched(blas, CUBLAS_OP_N, CUBLAS_OP_N, int(D), int(n), int(nk), &one, static_cast<const float *>(at(V)),
                                      int(ldD), (long long)(nk * ldD), static_cast<const float *>(at(S)), int(ldT), (long long)(n * ldT),
                                      &zero, static_cast<float *>(at(O)), int(ldD), (long long)(n * ldD), int(heads)) != CUBLAS_STATUS_SUCCESS)
            failed = true, why = "CUDA: cublasSgemmStridedBatched failed";
        return true;
    }
    bool scores_mm(Buf K, Buf Q, Buf S, int64_t heads, int64_t n, int64_t nk, int64_t D, int64_t ldT, int64_t ldK,
                   int64_t q_rows) override {
        if (!blas || !S.ok() || !K.ok() || !Q.ok()) return false;
        dense_flush(), own_flush();
        const float one = 1.0f, zero = 0.0f;
        // S^T [nk x n] = K [nk x D] Q^T [D x n]
        if (cublasSgemmStridedBatched(blas, CUBLAS_OP_T, CUBLAS_OP_N, int(nk), int(n), int(D), &one, static_cast<const float *>(at(K)),
                                      int(ldK), (long long)(nk * ldK), static_cast<const float *>(at(Q)), int(D), (long long)(q_rows * D),
                                      &zero, static_cast<float *>(at(S)), int(ldT), (long long)(n * ldT), int(heads)) != CUBLAS_STATUS_SUCCESS)
            failed = true, why = "CUDA: cublasSgemmStridedBatched failed";
        return true;
    }

    // inside an alloc
    bool mine(const void *p) const {
        const uintptr_t a = reinterpret_cast<uintptr_t>(p);
        auto it = allocs.upper_bound(a);
        return it != allocs.begin() && a < (--it)->first + it->second;
    }
    bool copy_floats(float *dst, const float *src, const uint64_t *t, int n) override {
        dense_flush(), own_flush();
        if (n <= 0 || !mine(dst) || !mine(src)) return false;
        bind();
        Buf tb = sb("copies", size_t(n) * 24);
        if (!tb.ok()) return false;
        upload(tb, t, size_t(n) * 24);
        uint64_t most = 0;
        for (int i = 0; i < n; ++i) most = std::max<uint64_t>(most, t[3 * i + 2]);
        const unsigned chunks = unsigned(std::max<uint64_t>(1, (most + kCopyChunk - 1) / kCopyChunk));
        k_copies<<<dim3(chunks, unsigned(n)), 256, 0, s>>>(dst, src, static_cast<const unsigned long long *>(tb.h));
        return check(cudaGetLastError(), "launch") && check(cudaStreamSynchronize(s), "copies");
    }
    bool zero_bytes(void *p, size_t bytes) override {
        if (!mine(p)) return false;
        bind();
        return check(cudaMemsetAsync(p, 0, bytes, s), "zero") && check(cudaStreamSynchronize(s), "zero");
    }

    void begin() override {
        bind();
        t0 = std::chrono::steady_clock::now();
    }
    // (through the backend: its scratch then outlives the recordings that point at it)
    bool graph_begin() override {
        if (!be) return false;
        dense_flush(), own_flush();
        try {
            return be->graph_begin();
        } catch (const std::exception &) {
            cudaGetLastError();
            return false;
        }
    }
    void *graph_end() override {
        dense_flush(), own_flush();
        try {
            return be->graph_end();
        } catch (const std::exception &ex) {
            be->graph_abort();
            if (!failed) why = ex.what();
            return nullptr;
        }
    }
    void graph_launch(void *g) override {
        try {
            be->graph_launch(g);
        } catch (const std::exception &ex) {
            if (!failed) why = ex.what();
            failed = true;
        }
    }
    void graph_release(void *g) override {
        if (be && g) be->graph_release(g);
    }
    void flush(bool) override {}
    // (gpu_ms: from begin or the last wait to the stream's end, the launches' encoding included)
    bool wait() override {
        dense_flush(), own_flush();
        check(cudaGetLastError(), "launch");
        const auto ts = std::chrono::steady_clock::now();
        if (check(cudaStreamSynchronize(s), "kernels")) pin_off = 0;
        if (prof)  // how long the device still ran after the last launch was encoded
            std::fprintf(stderr, "   cuda: %.2f ms from begin to the last launch, %.2f ms waiting after it\n",
                         std::chrono::duration<double, std::milli>(ts - t0).count(),
                         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count());
        for (void *p : trash) cudaFree(p);
        trash.clear();
        const auto t1 = std::chrono::steady_clock::now();
        gpu_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        t0 = t1;
        return !failed;
    }
};

}  // namespace

Ink2Gpu *ink2_cuda_create(int device, bool f32_kv, std::string &why) {
    cudaDeviceProp prop;
    if (cudaSetDevice(device) != cudaSuccess || cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
        why = "no CUDA device " + std::to_string(device);
        cudaGetLastError();
        return nullptr;
    }
    auto *m = new Cuda;
    m->dev = device;
    {
        const char *e = std::getenv("FULMEN_INK2_CUDA_PDL");
        g_pdl = (!e || *e != '0') && prop.major >= 9;
    }
    {  // the matrix products' kernels, and the stream everything runs on
        const char *e = std::getenv("FULMEN_INK2_CUDA_BE");
        const char *x = std::getenv("FULMEN_INK2_CUDA_EXACT");
        m->be_dense = !e || (*e != '0' && *e != 'x' && *e != 'n'), m->be_experts = !e || (*e != '0' && *e != 'd' && *e != 'n');
        if (m->be_dense || m->be_experts || (e && *e == 'n')) {
            try {
                m->be = make_cuda_backend(device);
                // bf16 activations into the dense tiles (FULMEN_INK2_CUDA_EXACT=1: f32, twice the tensor-core work)
                m->exact = x && *x == '1';
                // the dense tiles with f32 activations whatever exact says (bf16 ones: FULMEN_INK2_CUDA_BF16=1)
                const char *b16 = std::getenv("FULMEN_INK2_CUDA_BF16");
                m->be->set_exact_activations(!(b16 && *b16 == '1'));
                // int8 matrices (--trunk int8 / --head int8) with fp16 activations, as the fp16 copies
                m->be->set_half_int8(!m->exact && !(b16 && *b16 == '1'));
                m->s = static_cast<cudaStream_t>(m->be->native_stream());
                const char *f4 = std::getenv("FULMEN_INK2_CUDA_FP4");
                m->fp4 = !f4 || *f4 != '0';
            } catch (const std::exception &ex) {
                std::fprintf(stderr, "ink2 cuda: no backend kernels (%s): the device's own\n", ex.what());
                m->be.reset();
                cudaGetLastError();
            }
        }
    }
    if (!m->s && cudaStreamCreate(&m->s) != cudaSuccess) {
        why = "no CUDA stream";
        delete m;
        return nullptr;
    }
    {  // the cache as half (half the bytes the scoring reads), unless exact, --kv-dtype f32 or
       // FULMEN_INK2_CUDA_KV32=1; with it the decode attention on tensor cores (FULMEN_INK2_CUDA_ATTNTC=0: attn12)
        const char *k32 = std::getenv("FULMEN_INK2_CUDA_KV32"), *at = std::getenv("FULMEN_INK2_CUDA_ATTNTC");
        if (!m->exact && !f32_kv && !(k32 && *k32 == '1')) {
            m->kv16();
            if (!(at && *at == '0')) m->owns["attntc"] = &launch_own_smem<&k_attntc, kAtcSmem>;
            // prompt chunks' attention a head and 64 rows a block (FULMEN_INK2_ATTNPF=0: attntc)
            const char *pf = std::getenv("FULMEN_INK2_ATTNPF");
            if (!(at && *at == '0') && !(pf && *pf == '0')) m->owns["attnpf"] = &launch_own_smem<&k_attnpf, kApSmem>;
            // the draft head's attention, all sequences in a launch (FULMEN_INK2_CUDA_DATTN=0: a sequence at a time)
            const char *da = std::getenv("FULMEN_INK2_CUDA_DATTN");
            if (!(da && *da == '0')) m->owns["dattn"] = &launch_own_smem<&k_dattn, kDattnSmem>, m->owns["dattn2"] = &launch_own<&k_dattn2>;
        }
    }
    m->name = std::string(prop.name) + " (CUDA)";
    {  // k_dk for the dense products of 2 to 32 rows (FULMEN_INK2_DK=0: the backend's tiles and cuBLAS)
        auto env = [](const char *n, int d) {
            const char *e = std::getenv(n);
            return e && *e ? std::atoi(e) : d;
        };
        m->dk_on = env("FULMEN_INK2_DK", 1) != 0 && m->be;
        m->dk_all = env("FULMEN_INK2_DK", 1) == 2;
        m->dk_bmax = env("FULMEN_INK2_DK_BMAX", 16);
        m->blas_batched = env("FULMEN_INK2_BLAS_BATCHED", 1) != 0;
        m->dk_lo = std::max(2, env("FULMEN_INK2_DK_LO", 2)), m->dk_hi = std::min(32, env("FULMEN_INK2_DK_HI", 32));
        m->dk_smax = std::max(1, std::min(kDkSmaxHard, env("FULMEN_INK2_DK_SMAX", 8))), m->dk_want = env("FULMEN_INK2_DK_WANT", 2 * prop.multiProcessorCount);
        m->dk_check = env("FULMEN_INK2_DK_CHECK", 0) != 0;
        m->t8_on = env("FULMEN_INK2_THIN8", 1) != 0 && thin8::available();
        m->t8_rows = env("FULMEN_INK2_THIN8_ROWS", 2048), m->t8_pdl = env("FULMEN_INK2_THIN8_PDL", 1) != 0;
        void *d = nullptr;
        if (m->dk_on && cudaMalloc(&d, sizeof(unsigned) * Cuda::kDkCounts) == cudaSuccess &&
            cudaMemsetAsync(d, 0, sizeof(unsigned) * Cuda::kDkCounts, m->s) == cudaSuccess)
            m->dk_cnt = static_cast<unsigned *>(d);
        else
            cudaGetLastError();
    }
    {
        const char *e = std::getenv("FULMEN_INK2_CUDA_TF32");
        const bool tf32 = !e || *e != '0';
        if (cublasCreate(&m->blas) != CUBLAS_STATUS_SUCCESS || cublasSetStream(m->blas, m->s) != CUBLAS_STATUS_SUCCESS ||
            cublasSetMathMode(m->blas, tf32 ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_DEFAULT_MATH) != CUBLAS_STATUS_SUCCESS) {
            if (m->blas) cublasDestroy(m->blas);
            m->blas = nullptr;  // (the kernels do every size then)
        }
        // a workspace of its own: a recorded step's products allocate none (32 MiB, as cuBLAS takes on sm90)
        constexpr size_t kWs = size_t(32) << 20;
        if (m->blas && cudaMalloc(&m->blas_ws, kWs) == cudaSuccess) {
            if (cublasSetWorkspace(m->blas, m->blas_ws, kWs) != CUBLAS_STATUS_SUCCESS) cudaFree(m->blas_ws), m->blas_ws = nullptr;
        } else {
            m->blas_ws = nullptr, cudaGetLastError();
        }
    }
    return m;
}

}  // namespace fulmen
