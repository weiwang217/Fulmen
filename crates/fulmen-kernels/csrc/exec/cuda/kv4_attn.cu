// SPDX-License-Identifier: Apache-2.0
// kv4_attn.cu - see kv4_attn.h.
//
// One block per (group of up to N / G rows of one sequence within one page, kv head, split); 384 threads:
// warpgroup 0's first warp is the producer, warpgroups 1 and 2 compute. A split is a run of 256-position
// stages (16 cache pages). The producer's lanes copy each page's K block and V block (kv_int4.h, 1312
// bytes each) into a 3-stage ring with bulk copies on the stage's mbarrier. Warpgroup c takes pages
// 8c .. 8c + 7 of every stage:
//   S^T = K q^T: two wgmma.m64nNk16 tiles of 64 keys (warp w the 16 keys of page 4m + w of its half),
//     the keys decoded in registers as the A operand (a nibble under f16 1024 times the channel's a plus
//     its c: one LOP3 and one HFMA2 per two values; the K block is in A-fragment order already), q^T the
//     B operand in shared memory (two 64-channel boxes of N rows, 128-byte swizzle, times the softmax
//     scale), N the block's query heads (column n: row n / G, head n % G).
//   The online softmax per column over the warpgroup's keys: column maxima across the four warps through
//     shared memory (one named barrier a stage); P to shared memory as the B operand of the next product,
//     times the key's value scale and 1024 / (the largest value scale seen), so the scale folds into P and
//     P stays far from fp16's subnormals.
//   O^T += V^T P^T: two m64nNk16 tiles of 64 dims, k the warpgroup's 128 keys (a page a k16 step), V^T
//     decoded in registers as the A operand (the V block is in A-fragment order: a lane's 16 nibbles of a
//     page are 8 contiguous bytes, kv_int4.h).
// Each warpgroup keeps its own softmax state; the two merge at the end, the value rotation is undone
// (a warp per column), and the splits merge through the counters (the last block of a row group).
// The rows' own page, when the ring holds it (exact f16, kv_int4.h), is one more step for warpgroup 1 after
// the stages, with the same products on the ring's values (the stages leave its keys masked).

#include "kv4_attn.h"

#include "../kv_int4.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cstdlib>

#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define SK_K4W 1  // this device pass has wgmma
#else
#define SK_K4W 0
#endif

namespace fulmen::kv4wg {
namespace {

constexpr int kD = 128, kPage = kKv4Page;
constexpr int kStagePages = 16, kStageKeys = kStagePages * kPage;  // 256 positions a stage
constexpr int kPageBytes = 2 * kKv4Block;                           // a page's K block, then its V block
constexpr int kStageBytes = kStagePages * kPageBytes;
constexpr int kThreads = 384;
constexpr int kMaxSplits = 64;
constexpr int kML = kD + 2;  // a merge / partial row: 128 sums, then the max and the sum of P

template <int N>
struct Cfg {
    // small N: two blocks an SM (twice the warps to hide the stages' latencies), two stages each and the
    // consumers at 104 registers; else one block, three stages, 240 registers
    static constexpr int blocks = N <= 16 ? 2 : 1;
    static constexpr int stages = blocks == 2 ? 2 : 3;
    static constexpr int box = N * 128;  // a 64-element box of N rows (q^T, P^T)
    static constexpr int qoff = stages * kStageBytes;
    static constexpr int poff = qoff + 2 * box;  // each warpgroup's P^T: two boxes (its 128 keys)
    static constexpr int xoff = poff + 2 * 2 * box;
    static constexpr int xfl = 2 * 2 * 4 * (N + 1);  // the softmax exchange: [wg][parity][warp][N + 1] floats
    static constexpr int loff = xoff + 4 * xfl;      // the end's sums of P: [wg][warp][N] floats
    static constexpr int boff = loff + 4 * 2 * 4 * N;
    static constexpr size_t smem = 1024 + boff + 2 * stages * 8;
    static_assert(qoff % 1024 == 0 && box % 1024 == 0, "swizzled boxes 1 KB aligned");
    static_assert(2 * N * kML * 4 <= stages * kStageBytes, "the merge fits the ring");
    static_assert(blocks * smem <= 232448, "the blocks of an SM fit its shared memory");
};

__device__ __forceinline__ uint32_t smem_u32(const void *p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
    asm volatile(
        "{\n .reg .pred p;\n WAIT:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT;\n}" ::"r"(bar),
        "r"(parity)
        : "memory");
}
__device__ __forceinline__ void bulk_load(uint32_t dst, const void *src, uint32_t bytes, uint32_t bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
                 "l"(src), "r"(bytes), "r"(bar)
                 : "memory");
}
__device__ __forceinline__ void named_sync(int id, int count) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(count) : "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int K>
__device__ __forceinline__ void wgmma_wait() {
    asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(K) : "memory");
}
// K-major operand, 128-byte swizzle, 8-row atoms of 1 KB (int4_gemm.cu's): +2 a k16 step (32 bytes)
__device__ __forceinline__ uint64_t make_desc(uint32_t addr) {
    uint64_t d = 0;
    d |= static_cast<uint64_t>((addr & 0x3FFFFu) >> 4);
    d |= static_cast<uint64_t>(1) << 16;
    d |= static_cast<uint64_t>(1024 >> 4) << 32;
    d |= static_cast<uint64_t>(1) << 62;
    return d;
}
// byte offset of element (row n, k) in a swizzled box of 64 fp16 a row
__device__ __forceinline__ int box_off(int n, int k) { return n * 128 + ((((k * 2) >> 4) ^ (n & 7)) << 4) + ((k * 2) & 15); }

__device__ __forceinline__ uint32_t lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));  // (a & b) | c
    return d;
}
__device__ __forceinline__ uint32_t h2sub(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("sub.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
__device__ __forceinline__ uint32_t h2fma(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}
constexpr uint32_t kH1024 = 0x64006400u;  // f16 1024: 1024 + n has n in its mantissa
// a value word (kv_int4.h): its nibbles at bits (0, 16), (4, 20), (8, 24), (12, 28) as the four f16x2
// registers of an A fragment, n - 8 each
__device__ __forceinline__ void vword(uint32_t x, uint32_t (&a)[4]) {
    a[0] = h2sub(lop3_and_or(x, 0x000F000Fu, kH1024), 0x64086408u);                // 1024 + n - 1032
    a[1] = h2fma(lop3_and_or(x, 0x00F000F0u, kH1024), 0x2C002C00u, 0xD480D480u);   // (1024 + 16n) / 16 - 72
    a[2] = h2sub(lop3_and_or(x >> 8, 0x000F000Fu, kH1024), 0x64086408u);
    a[3] = h2fma(lop3_and_or(x >> 8, 0x00F000F0u, kH1024), 0x2C002C00u, 0xD480D480u);
}
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float h16f(uint16_t h) { return __half2float(__ushort_as_half(h)); }

// x H for a warp's 128 values, d = lane + 32c: the normalised Hadamard (attention_kv4.cuh's kv4_wht)
__device__ __forceinline__ void wht(float (&a)[4], int lane) {
#pragma unroll
    for (int s2 = 1; s2 < 32; s2 <<= 1) {
        const bool up = lane & s2;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float p = __shfl_xor_sync(0xffffffffu, a[c], s2);
            a[c] = up ? p - a[c] : a[c] + p;
        }
    }
    const float x0 = a[0] + a[1], x1 = a[0] - a[1], x2 = a[2] + a[3], x3 = a[2] - a[3];
    constexpr float kH = 0.08838834764831845f;
    a[0] = (x0 + x2) * kH, a[1] = (x1 + x3) * kH, a[2] = (x0 - x2) * kH, a[3] = (x1 - x3) * kH;
}

// D[64 x N] (+)= A[64 x 16] B[N x 16]^T: A from registers (fp16), B K-major in shared memory, fp32
template <int N>
__device__ __forceinline__ void wgmma_rs(float (&d)[N / 2], const uint32_t (&a)[4], uint64_t desc, int scale_d);
template <>
__device__ __forceinline__ void wgmma_rs<8>(float (&d)[4], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, %9, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0;\n}"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
#define SK_D8(i) \
    "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3]), "+f"(d[i + 4]), "+f"(d[i + 5]), "+f"(d[i + 6]), "+f"(d[i + 7])
template <>
__device__ __forceinline__ void wgmma_rs<16>(float (&d)[8], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, %13, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0;\n}"
        : SK_D8(0)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
template <>
__device__ __forceinline__ void wgmma_rs<32>(float (&d)[16], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, %21, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}"
        : SK_D8(0), SK_D8(8)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
template <>
__device__ __forceinline__ void wgmma_rs<72>(float (&d)[36], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, %41, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n72k16.f32.f16.f16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,"
        "%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, p, 1, 1, 0;\n}"
        : SK_D8(0), SK_D8(8), SK_D8(16), SK_D8(24), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
// the accumulators (and fragments) pinned after a wait (int4_gemm.cu's fence_acc / fence_frag)
__device__ __forceinline__ void fence_acc(float (&d)[4]) { asm volatile("" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])); }
__device__ __forceinline__ void fence_acc(float (&d)[8]) { asm volatile("" : SK_D8(0)); }
__device__ __forceinline__ void fence_acc(float (&d)[16]) { asm volatile("" : SK_D8(0), SK_D8(8)); }
__device__ __forceinline__ void fence_acc(float (&d)[36]) {
    asm volatile("" : SK_D8(0), SK_D8(8), SK_D8(16), SK_D8(24), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]));
}
#undef SK_D8
__device__ __forceinline__ void fence_frag(uint32_t (&a)[4]) { asm volatile("" : "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])); }

// The online softmax of a step of keys for one warpgroup (s[m][]: its M tiles' S^T sums, keys
// key0 + 64 m + 16 warp + g + 8 h; sv[m][h] those keys' value scales): the columns' maxima across the
// warps (shared memory, one named barrier), the running state's correction (O^T and the sums of P), and
// P^T to the warpgroup's boxes (times sv / vm' * 1024: vm the largest value scale so far).
template <int N, int MT>
__device__ __forceinline__ void softmax_step(float (&s)[2][N / 2], const float (&sv)[2][2], float (&o)[2][N / 2],
                                             float (&mrun)[N / 8][2], float (&lrun)[N / 8][2], float &vm, int64_t key0,
                                             int64_t kmask_end, int64_t pos, int G, int ncols, bool edge, int warp, int g,
                                             int tq, float *xw, float *xr, uint8_t *pbox, int barrier_id) {
    float cm[N / 8][2];
    float vt = 0.0f;
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int64_t key = key0 + 64 * m + 16 * warp + g + 8 * h;
            if (key < kmask_end) vt = fmaxf(vt, sv[m][h]);
        }
#pragma unroll
    for (int j = 0; j < N / 8; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            cm[j][e] = -INFINITY;
            if (8 * j >= ncols) continue;  // (uniform)
            const int n = 8 * j + 2 * tq + e;
#pragma unroll
            for (int m = 0; m < MT; ++m)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    float v = s[m][4 * j + 2 * h + e];
                    if (edge) {
                        const int64_t key = key0 + 64 * m + 16 * warp + g + 8 * h;
                        if (!(n < ncols && key < kmask_end && key <= pos + n / G)) v = -INFINITY;
                    }
                    s[m][4 * j + 2 * h + e] = v;
                    cm[j][e] = fmaxf(cm[j][e], v);
                }
        }
#pragma unroll
    for (int off = 4; off < 32; off <<= 1) {
#pragma unroll
        for (int j = 0; j < N / 8; ++j)
#pragma unroll
            for (int e = 0; e < 2; ++e)
                if (8 * j < ncols) cm[j][e] = fmaxf(cm[j][e], __shfl_xor_sync(0xffffffffu, cm[j][e], off));
    }
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) vt = fmaxf(vt, __shfl_xor_sync(0xffffffffu, vt, off));
    if (g == 0) {
#pragma unroll
        for (int j = 0; j < N / 8; ++j)
            if (8 * j < ncols) xw[8 * j + 2 * tq] = cm[j][0], xw[8 * j + 2 * tq + 1] = cm[j][1];
        if (tq == 0) xw[N] = vt;
    }
    named_sync(barrier_id, 128);
    float vall = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) vall = fmaxf(vall, xr[w * (N + 1) + N]);
    const float vn = fmaxf(vm, vall);
    const float vrat = vm > 0.0f ? vm / vn : 1.0f;  // O^T's correction for the new largest value scale
    const float pmul = vn > 0.0f ? 1024.0f / vn : 0.0f;
    vm = vn;
#pragma unroll
    for (int j = 0; j < N / 8; ++j) {
        if (8 * j >= ncols) continue;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int n = 8 * j + 2 * tq + e;
            float M = -INFINITY;
#pragma unroll
            for (int w = 0; w < 4; ++w) M = fmaxf(M, xr[w * (N + 1) + n]);
            const float mnew = fmaxf(mrun[j][e], M), b = mnew == -INFINITY ? 0.0f : mnew;
            const float cl = ex2(mrun[j][e] - b);  // (0 from an empty state: -inf - b)
            mrun[j][e] = mnew;
            float ls = 0.0f;
#pragma unroll
            for (int m = 0; m < MT; ++m)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float pv = ex2(s[m][4 * j + 2 * h + e] - b);  // 0 for a masked key
                    ls += pv;
                    const float pp = pv > 0.0f ? pv * sv[m][h] * pmul : 0.0f;
                    const int k = 16 * warp + g + 8 * h;
                    *reinterpret_cast<__half *>(pbox + m * (N * 128) + box_off(n, k)) = __float2half_rn(pp);
                }
            lrun[j][e] = lrun[j][e] * cl + ls;
            const float co = cl * vrat;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) o[mt][4 * j + e] *= co, o[mt][4 * j + 2 + e] *= co;
        }
    }
}

template <int N>
__global__ void __launch_bounds__(kThreads, Cfg<N>::blocks) kv4_wg_kernel(const Params p) {
#if SK_K4W
    using C = Cfg<N>;
    constexpr int kStages = C::stages;
    extern __shared__ uint8_t smem_raw[];
    uint8_t *sm = reinterpret_cast<uint8_t *>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t{1023});
    uint8_t *ring = sm, *qs = sm + C::qoff;
    float *xs = reinterpret_cast<float *>(sm + C::xoff), *ls = reinterpret_cast<float *>(sm + C::loff);
    uint64_t *bars = reinterpret_cast<uint64_t *>(sm + C::boff);
    const uint32_t full0 = smem_u32(bars), empty0 = smem_u32(bars + kStages);
    __shared__ bool last;
    if (p.pdl) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
    const int tid = threadIdx.x, wg = tid >> 7;
    const int kh = blockIdx.y, G = p.Hq / p.Hkv, R = N / G;
    // the block's rows: a run of consecutive positions of one sequence within one page, in groups of R
    // rows from the run's start (the other rows' blocks exit)
    const int64_t t = blockIdx.x + static_cast<int64_t>(p.row0), rend = p.row0 + static_cast<int64_t>(p.rows);
    const int slot = p.tok_slot[t];
    const int64_t pos = p.tok_pos[t], own = pos / kPage;
    int64_t r0 = t;
    while (r0 > p.row0 && p.tok_slot[r0 - 1] == slot && p.tok_pos[r0 - 1] == p.tok_pos[r0] - 1 && p.tok_pos[r0 - 1] / kPage == own)
        --r0;
    if ((t - r0) % R) return;
    int nr = 1;
    while (nr < R && t + nr < rend && p.tok_slot[t + nr] == slot && p.tok_pos[t + nr] == pos + nr && (pos + nr) / kPage == own)
        ++nr;
    const int ncols = G * nr;
    // the split: stages [st0, st1) of the context's keys [0, pos + nr)
    const int64_t ctx = pos + nr;
    const int nst = static_cast<int>((ctx + kStageKeys - 1) / kStageKeys);
    const int per = (nst + p.zs - 1) / p.zs, nsplit = (nst + per - 1) / per, sp = blockIdx.z;
    if (sp >= nsplit) return;
    const int st0 = sp * per, st1 = min(nst, st0 + per);
    const int64_t kend = min(ctx, static_cast<int64_t>(st1) * kStageKeys);
    // the rows' page from the ring when it is there (kv_int4.h): masked in the stages, its own step after
    const int side_last = reinterpret_cast<const int32_t *>(p.kc + p.ring_off)[slot];
    const int64_t ring_page = own >= side_last - 1 ? own : -1;
    const bool ring_here = ring_page >= 0 && ring_page * kPage < kend;
    const int64_t kpool_end = ring_here ? ring_page * kPage : kend;
    const int32_t *ptab = p.pt + static_cast<int64_t>(slot) * p.max_pages;

    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) mbar_init(full0 + 8 * s, 1), mbar_init(empty0 + 8 * s, 8);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    if (wg == 0) {  // the producer: lane i copies page i / 2's K (even) or V (odd) block
        asm volatile("setmaxnreg.dec.sync.aligned.u32 24;");
        if (tid >= 32) return;
        const int lane = tid;
        for (int s = st0, i = 0; s < st1; ++s, ++i) {
            const int b = i % kStages;
            mbar_wait(empty0 + 8 * b, ((i / kStages) & 1) ^ 1);
            const int64_t pg0 = static_cast<int64_t>(s) * kStagePages;
            const int np = static_cast<int>(min(static_cast<int64_t>(kStagePages), (kpool_end + kPage - 1) / kPage - pg0));
            if (lane == 0) mbar_expect_tx(full0 + 8 * b, static_cast<uint32_t>(max(np, 0) * kPageBytes));
            __syncwarp();
            if (lane < 2 * np) {
                const int pi = lane >> 1;
                const int64_t pg = ptab[pg0 + pi];
                const uint8_t *src = ((lane & 1) ? p.vc : p.kc) + (pg * p.Hkv + kh) * kKv4Block;
                bulk_load(smem_u32(ring + b * kStageBytes + pi * kPageBytes + (lane & 1) * kKv4Block), src, kKv4Block,
                          full0 + 8 * b);
            }
        }
        return;
    }

    // (two blocks: 80 registers a thread at launch; the producer's 56 x 128 freed raise the consumers to
    // 80 + 28 = 108 at most: an increase past the pool blocks forever)
    if constexpr (C::blocks == 2) asm volatile("setmaxnreg.inc.sync.aligned.u32 104;");
    else asm volatile("setmaxnreg.inc.sync.aligned.u32 240;");
    const int c = wg - 1, ctid = tid - 128, warp = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    // q^T as fp16 [N][128] in two swizzled 64-channel boxes, times the softmax scale (columns past ncols 0)
    for (int i = ctid; i < N * 64; i += 256) {
        const int n = i >> 6, k = 2 * (i & 63);
        float2 v = make_float2(0.0f, 0.0f);
        if (n < ncols) v = *reinterpret_cast<const float2 *>(p.q + ((t + n / G) * p.Hq + kh * G + n % G) * kD + k);
        const __half2 h = __floats2half2_rn(v.x * p.scale_log2, v.y * p.scale_log2);
        *reinterpret_cast<__half2 *>(qs + (k >> 6) * C::box + box_off(n, k & 63)) = h;
    }
    fence_async_smem();
    named_sync(1, 256);
    const uint32_t qa = smem_u32(qs);
    uint8_t *pbox = sm + C::poff + c * 2 * C::box;
    const uint32_t pa = smem_u32(pbox);

    float o[2][N / 2], mrun[N / 8][2], lrun[N / 8][2], vm = 0.0f;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int i = 0; i < N / 2; ++i) o[mt][i] = 0.0f;
#pragma unroll
    for (int j = 0; j < N / 8; ++j) mrun[j][0] = mrun[j][1] = -INFINITY, lrun[j][0] = lrun[j][1] = 0.0f;
    const int64_t kmask_end = min(kpool_end, pos + nr);
    // the O^T products' fragments: kept live (fence_frag after the wait that retires them) so that the
    // compiler does not hand their registers to the next stage's keys while the products still read them
    uint32_t va[8][2][4];
#pragma unroll
    for (int pg = 0; pg < 8; ++pg)
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) va[pg][mt][0] = va[pg][mt][1] = va[pg][mt][2] = va[pg][mt][3] = 0u;
    auto fence_va = [&] {
#pragma unroll
        for (int pg = 0; pg < 8; ++pg)
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) fence_frag(va[pg][mt]);
    };
    int i = 0;
    for (int s = st0; s < st1; ++s, ++i) {
        const int b = i % kStages;
        mbar_wait(full0 + 8 * b, (i / kStages) & 1);
        const uint8_t *stg = ring + b * kStageBytes + 8 * c * kPageBytes;  // the warpgroup's 8 pages
        // S^T: the warp's page of each M tile (stale pages past the end are decoded and masked)
        float sv[2][2];
        float sacc[2][N / 2];
#pragma unroll
        for (int m = 0; m < 2; ++m) {  // M tile m: decode its keys, its 8 products, wait (32 fragment registers)
            uint32_t ka[8][4];
            const uint8_t *kb = stg + (4 * m + warp) * kPageBytes, *vb = kb + kKv4Block;
            const uint4 x0 = *reinterpret_cast<const uint4 *>(kb + g * 64 + tq * 16);
            const uint4 x1 = *reinterpret_cast<const uint4 *>(kb + (g + 8) * 64 + tq * 16);
            uint32_t sa[16], sc[16];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint4 a4 = *reinterpret_cast<const uint4 *>(kb + kKv4KA + tq * 64 + 16 * j);
                const uint4 c4 = *reinterpret_cast<const uint4 *>(vb + kKv4KC + tq * 64 + 16 * j);
                sa[4 * j] = a4.x, sa[4 * j + 1] = a4.y, sa[4 * j + 2] = a4.z, sa[4 * j + 3] = a4.w;
                sc[4 * j] = c4.x, sc[4 * j + 1] = c4.y, sc[4 * j + 2] = c4.z, sc[4 * j + 3] = c4.w;
            }
            sv[m][0] = h16f(*reinterpret_cast<const uint16_t *>(kb + kKv4VS + 2 * g));
            sv[m][1] = h16f(*reinterpret_cast<const uint16_t *>(kb + kKv4VS + 2 * (g + 8)));
            const uint32_t w0[4] = {x0.x, x0.y, x0.z, x0.w}, w1[4] = {x1.x, x1.y, x1.z, x1.w};
#pragma unroll
            for (int w4 = 0; w4 < 4; ++w4) {
                const int pp = 4 * w4;  // k-steps 2 w4 (pairs pp, pp + 1) and 2 w4 + 1 (pp + 2, pp + 3)
                ka[2 * w4][0] = h2fma(lop3_and_or(w0[w4] << 4, 0x00F000F0u, kH1024), sa[pp], sc[pp]);
                ka[2 * w4][1] = h2fma(lop3_and_or(w1[w4] << 4, 0x00F000F0u, kH1024), sa[pp], sc[pp]);
                ka[2 * w4][2] = h2fma(lop3_and_or(w0[w4], 0x00F000F0u, kH1024), sa[pp + 1], sc[pp + 1]);
                ka[2 * w4][3] = h2fma(lop3_and_or(w1[w4], 0x00F000F0u, kH1024), sa[pp + 1], sc[pp + 1]);
                ka[2 * w4 + 1][0] = h2fma(lop3_and_or(w0[w4] >> 4, 0x00F000F0u, kH1024), sa[pp + 2], sc[pp + 2]);
                ka[2 * w4 + 1][1] = h2fma(lop3_and_or(w1[w4] >> 4, 0x00F000F0u, kH1024), sa[pp + 2], sc[pp + 2]);
                ka[2 * w4 + 1][2] = h2fma(lop3_and_or(w0[w4] >> 8, 0x00F000F0u, kH1024), sa[pp + 3], sc[pp + 3]);
                ka[2 * w4 + 1][3] = h2fma(lop3_and_or(w1[w4] >> 8, 0x00F000F0u, kH1024), sa[pp + 3], sc[pp + 3]);
            }
            // every fragment computed before the first product is issued (else ptxas sinks the unpacking
            // between the products, reuses their registers and serialises them); each batch waited for
            // right after its commit: ptxas serialises every product of the kernel when other instructions
            // define or read a batch's registers while it runs (C7513, C7514); the other warpgroup overlaps
            fence_acc(sacc[m]);
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) fence_frag(ka[kk]);
            wgmma_fence();
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) wgmma_rs<N>(sacc[m], ka[kk], make_desc(qa + (kk >> 2) * C::box) + 2 * (kk & 3), kk > 0);
            wgmma_commit();
            wgmma_wait<0>();
            fence_acc(sacc[m]);
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) fence_frag(ka[kk]);
        }
        auto decode_v = [&] {  // the values of the warpgroup's 8 pages: the warp's dims of both M tiles
#pragma unroll
            for (int pg = 0; pg < 8; ++pg) {
                const uint2 v2 = *reinterpret_cast<const uint2 *>(stg + pg * kPageBytes + kKv4Block + (warp * 32 + lane) * 8);
                vword(v2.x, va[pg][0]);
                vword(v2.y, va[pg][1]);
            }
            __syncwarp();
            if (lane == 0) mbar_arrive(empty0 + 8 * b);  // the warp's reads of the stage are done
        };
        const int64_t key0 = static_cast<int64_t>(s) * kStageKeys + 128 * c;
        // (uniform) a key past the end, or past a row's causal limit
        const bool edge = key0 + 128 > min(kmask_end, pos + 1);
        softmax_step<N, 2>(sacc, sv, o, mrun, lrun, vm, key0, kmask_end, pos, G, ncols, edge, warp, g, tq,
                           xs + ((c * 2 + (i & 1)) * 4 + warp) * (N + 1), xs + (c * 2 + (i & 1)) * 4 * (N + 1), pbox, 2 + c);
        decode_v();
        fence_async_smem();
        named_sync(2 + c, 128);  // P^T written by every warp
        fence_va();
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) fence_acc(o[mt]);
        wgmma_fence();
#pragma unroll
        for (int pg = 0; pg < 8; ++pg)
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) wgmma_rs<N>(o[mt], va[pg][mt], make_desc(pa + (pg >> 2) * C::box) + 2 * (pg & 3), 1);
        wgmma_commit();
        wgmma_wait<0>();
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) fence_acc(o[mt]);
        fence_va();
    }

    if (c == 0 && ring_here) {  // the rows' own page from the ring (exact f16): warp 0's keys, one more step
        const uint8_t *rk = p.kc + p.ring_off + kv4_side(slot, ring_page & 1, kh, p.Hkv);
        const uint8_t *rv = p.vc + p.ring_off + kv4_side(slot, ring_page & 1, kh, p.Hkv);
        uint32_t kr[8][4];
        if (warp == 0) {
            uint32_t w0[16], w1[16];  // rows g, g + 8: run tq's 32 f16 (pairs 2 kk + half)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint4 a4 = __ldcg(reinterpret_cast<const uint4 *>(rk + g * 256 + tq * 64 + 16 * j));
                const uint4 b4 = __ldcg(reinterpret_cast<const uint4 *>(rk + (g + 8) * 256 + tq * 64 + 16 * j));
                w0[4 * j] = a4.x, w0[4 * j + 1] = a4.y, w0[4 * j + 2] = a4.z, w0[4 * j + 3] = a4.w;
                w1[4 * j] = b4.x, w1[4 * j + 1] = b4.y, w1[4 * j + 2] = b4.z, w1[4 * j + 3] = b4.w;
            }
#pragma unroll
            for (int kk = 0; kk < 8; ++kk)
                kr[kk][0] = w0[2 * kk], kr[kk][1] = w1[2 * kk], kr[kk][2] = w0[2 * kk + 1], kr[kk][3] = w1[2 * kk + 1];
        } else {
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) kr[kk][0] = kr[kk][1] = kr[kk][2] = kr[kk][3] = 0u;
        }
        float sacc[2][N / 2];
        fence_acc(sacc[0]);
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) fence_frag(kr[kk]);
        wgmma_fence();
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) wgmma_rs<N>(sacc[0], kr[kk], make_desc(qa + (kk >> 2) * C::box) + 2 * (kk & 3), kk > 0);
        wgmma_commit();
        fence_acc(sacc[0]);
        // the values of the warp's dims (kv_int4.h's V ring entry: a lane's two n-tiles of each M tile are
        // 16 contiguous bytes, registers a0 a2 a1 a3)
        uint32_t vr[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const uint4 x = __ldcg(reinterpret_cast<const uint4 *>(rv + ((g * 4 + tq) * 16 + 8 * mt + 2 * warp) * 8));
            vr[mt][0] = x.x, vr[mt][2] = x.y, vr[mt][1] = x.z, vr[mt][3] = x.w;
        }
        wgmma_wait<0>();
        fence_acc(sacc[0]);
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) fence_frag(kr[kk]);
        const float sv[2][2] = {{1.0f, 1.0f}, {1.0f, 1.0f}};
        const int64_t key0 = ring_page * kPage - 16 * warp;  // warp 0's keys are the page's; the others' masked
        const int64_t kme = warp == 0 ? min(ctx, ring_page * kPage + kPage) : key0;
        softmax_step<N, 1>(sacc, sv, o, mrun, lrun, vm, key0, kme, pos, G, ncols, true, warp, g, tq,
                           xs + ((c * 2 + (i & 1)) * 4 + warp) * (N + 1), xs + (c * 2 + (i & 1)) * 4 * (N + 1), pbox, 2 + c);
        fence_async_smem();
        named_sync(2 + c, 128);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) fence_frag(vr[mt]), fence_acc(o[mt]);
        wgmma_fence();
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) wgmma_rs<N>(o[mt], vr[mt], make_desc(pa), 1);
        wgmma_commit();
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) fence_acc(o[mt]);
        wgmma_wait<0>();
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            fence_acc(o[mt]);
            fence_frag(vr[mt]);
        }
    }

    // the warpgroups' states to shared memory (the ring is free: every stage was waited for), merged per
    // column, the value rotation undone, out (or the split's partial)
    named_sync(1, 256);
    float *mg = reinterpret_cast<float *>(ring);  // [wg][N][kML]
    const float osc = vm / 1024.0f;
#pragma unroll
    for (int j = 0; j < N / 8; ++j) {
        if (8 * j >= ncols) continue;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int n = 8 * j + 2 * tq + e;
            float l = lrun[j][e];
#pragma unroll
            for (int off = 4; off < 32; off <<= 1) l += __shfl_xor_sync(0xffffffffu, l, off);
            if (g == 0) ls[(c * 4 + warp) * N + n] = l;
            if (g == 0 && warp == 0) mg[(c * N + n) * kML + kD] = mrun[j][e];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int h = 0; h < 2; ++h) mg[(c * N + n) * kML + 64 * mt + 16 * warp + g + 8 * h] = o[mt][4 * j + 2 * h + e] * osc;
        }
    }
    named_sync(1, 256);
    constexpr float kLn2 = 0.6931471805599453f;
    const int cw = ctid >> 5;
    for (int n = cw; n < ncols; n += 8) {
        const float m0 = mg[n * kML + kD], m1 = mg[(N + n) * kML + kD], M = fmaxf(m0, m1);
        const float f0 = m0 == -INFINITY ? 0.0f : ex2(m0 - M), f1 = m1 == -INFINITY ? 0.0f : ex2(m1 - M);
        float l0 = 0.0f, l1 = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) l0 += ls[w * N + n], l1 += ls[(4 + w) * N + n];
        const float l = l0 * f0 + l1 * f1;
        float a[4];
#pragma unroll
        for (int c4 = 0; c4 < 4; ++c4) a[c4] = mg[n * kML + lane + 32 * c4] * f0 + mg[(N + n) * kML + lane + 32 * c4] * f1;
        wht(a, lane);
        const int64_t tr = t + n / G, hd = static_cast<int64_t>(kh) * G + n % G;
        if (nsplit == 1) {
            float *orow = p.out + (tr * p.Hq + hd) * kD;
            const float il = l > 0.0f ? 1.0f / l : 0.0f;
#pragma unroll
            for (int c4 = 0; c4 < 4; ++c4) orow[lane + 32 * c4] = a[c4] * il;
        } else {
            float *pp = p.part + ((tr * p.Hq + hd) * p.zs + sp) * static_cast<int64_t>(kML);
#pragma unroll
            for (int c4 = 0; c4 < 4; ++c4) pp[lane + 32 * c4] = a[c4];
            if (lane == 0) pp[kD] = M * kLn2, pp[kD + 1] = l;
        }
    }
    if (nsplit == 1) return;
    __threadfence();
    named_sync(1, 256);
    if (ctid == 0) {
        unsigned *ct = p.cnt + t * p.Hkv + kh;
        last = atomicAdd(ct, 1u) == static_cast<unsigned>(nsplit - 1);
        if (last) *ct = 0;
    }
    named_sync(1, 256);
    if (!last) return;
    __threadfence();
    float *f = mg + cw * kMaxSplits;  // a warp's split weights
    for (int n = cw; n < ncols; n += 8) {
        const int64_t tr = t + n / G, hd = static_cast<int64_t>(kh) * G + n % G;
        const float *base = p.part + (tr * p.Hq + hd) * p.zs * static_cast<int64_t>(kML);
        float ms[2], lsp[2], M = -INFINITY;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int s2 = lane + 32 * j;
            ms[j] = s2 < nsplit ? __ldcg(base + s2 * kML + kD) : -INFINITY;
            lsp[j] = s2 < nsplit ? __ldcg(base + s2 * kML + kD + 1) : 0.0f;
            M = fmaxf(M, ms[j]);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, off));
        float lp = 0.0f;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int s2 = lane + 32 * j;
            if (s2 < nsplit) {
                const float e = ms[j] == -INFINITY ? 0.0f : __expf(ms[j] - M);
                f[s2] = e;
                lp = fmaf(lsp[j], e, lp);
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) lp += __shfl_xor_sync(0xffffffffu, lp, off);
        const float inv = lp > 0.0f ? 1.0f / lp : 0.0f;
        __syncwarp();
        float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int s2 = 0; s2 < nsplit; ++s2) {
            const float e = f[s2];
#pragma unroll
            for (int c4 = 0; c4 < 4; ++c4) a[c4] = fmaf(__ldcg(base + s2 * kML + lane + 32 * c4), e, a[c4]);
        }
        float *orow = p.out + (tr * p.Hq + hd) * kD;
#pragma unroll
        for (int c4 = 0; c4 < 4; ++c4) orow[lane + 32 * c4] = a[c4] * inv;
        __syncwarp();
    }
#endif
}

__global__ void probe_kernel(int *out) {
#if SK_K4W
    *out = 1;
#else
    *out = 0;
#endif
}

template <int N>
bool set_smem() {
    return cudaFuncSetAttribute(kv4_wg_kernel<N>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(Cfg<N>::smem)) ==
           cudaSuccess;
}

}  // namespace

bool available() {
    static const bool ok = [] {
        const char *e = std::getenv("FULMEN_KV4_WG");
        if (e && e[0] == '0') return false;
        int *d = nullptr, h = 0;
        if (cudaMalloc(&d, sizeof(int)) != cudaSuccess) return cudaGetLastError(), false;
        probe_kernel<<<1, 1>>>(d);
        const bool good = cudaMemcpy(&h, d, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess && h == 1;
        cudaFree(d);
        cudaGetLastError();
        return good && set_smem<8>() && set_smem<16>() && set_smem<32>() && set_smem<72>();
    }();
    return ok;
}

int cols_for(int G, int rows) {
    const int need = G * std::max(rows, 1);
    for (int n : {8, 16, 32, 72})
        if (need <= n || (n == 72 && G <= 72)) return n;
    return 0;
}

int blocks_per_sm(int cols) { return cols == 8 ? Cfg<8>::blocks : cols == 16 ? Cfg<16>::blocks : cols == 32 ? Cfg<32>::blocks : Cfg<72>::blocks; }

bool run(const Params &p, cudaStream_t s) {
    if (!available() || p.rows <= 0 || p.Hkv <= 0 || p.Hq % p.Hkv || p.zs < 1 || p.zs > kMaxSplits) return false;
    const int G = p.Hq / p.Hkv;
    if (p.cols != 8 && p.cols != 16 && p.cols != 32 && p.cols != 72) return false;
    if (G > p.cols) return false;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(p.rows), static_cast<unsigned>(p.Hkv), static_cast<unsigned>(p.zs));
    cfg.blockDim = dim3(kThreads), cfg.stream = s;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization, at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at, cfg.numAttrs = p.pdl ? 1 : 0;
    switch (p.cols) {
        case 8: cfg.dynamicSmemBytes = Cfg<8>::smem; return cudaLaunchKernelEx(&cfg, kv4_wg_kernel<8>, p) == cudaSuccess;
        case 16: cfg.dynamicSmemBytes = Cfg<16>::smem; return cudaLaunchKernelEx(&cfg, kv4_wg_kernel<16>, p) == cudaSuccess;
        case 32: cfg.dynamicSmemBytes = Cfg<32>::smem; return cudaLaunchKernelEx(&cfg, kv4_wg_kernel<32>, p) == cudaSuccess;
        default: cfg.dynamicSmemBytes = Cfg<72>::smem; return cudaLaunchKernelEx(&cfg, kv4_wg_kernel<72>, p) == cudaSuccess;
    }
}

}  // namespace fulmen::kv4wg
