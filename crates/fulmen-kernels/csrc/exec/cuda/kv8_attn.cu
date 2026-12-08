// SPDX-License-Identifier: Apache-2.0
// kv8_attn.cu - see kv8_attn.h.
//
// One block per (group of up to N / G rows of one sequence within one page, kv head, split); 384 threads:
// warpgroup 0's first warp is the producer, warpgroups 1 and 2 compute. A split is a run of stages of
// 2 SP cache pages (SP = 4: 128 positions). The producer's lanes load each page's K and V tiles (16 rows of
// 128 e4m3, one TMA box each, 128-byte swizzle: 16-byte chunk j of row r at chunk j ^ (r & 7)) into a
// 3-stage ring on the stage's mbarrier. Warpgroup c takes pages c SP .. c SP + SP - 1 of every stage:
//   S^T = K q^T: SP / 4 wgmma.m64nNk16 tiles of 64 keys (warp w the 16 keys of page 4m + w of its part),
//     the keys widened in registers as the A operand: a lane reads 32 contiguous bytes of its two rows
//     (channels 32 tq .. 32 tq + 31) and k16 step kk takes their bytes 4 kk .. 4 kk + 3, the low pair as
//     the fragment's columns 2 tq, 2 tq + 1 and the high pair as 2 tq + 8, 2 tq + 9. The channels are thus
//     permuted within each k16 step; q^T, the B operand in shared memory (two 64-element boxes of N rows,
//     times the softmax scale), is written in the same order.
//   The online softmax per column over the warpgroup's keys (kv4_attn.cu's, without the value scales): the
//     columns' maxima across the four warps through shared memory (one named barrier a stage); P^T to
//     shared memory as fp16 times 1024 (away from fp16's subnormals), the B operand of the next product.
//   O^T += V^T P^T: two m64nNk16 tiles of 64 dims, k the warpgroup's keys (a page a k16 step), V^T from
//     the tile with ldmatrix.trans: viewing a row of 128 e4m3 as 64 b16 pairs, a transposed 8 x 8 load gives
//     a lane the two channels of pair g at keys 2 tq and 2 tq + 1, a byte permute makes them the fragment's
//     two rows (channel 2 g at row g, 2 g + 1 at row g + 8), and the output's dims come out permuted
//     likewise (undone at the end).
// Each warpgroup keeps its own softmax state; the two merge at the end, and the splits merge through the
// counters (the last block of a row group). The output is bf16, FlashAttention-3's: the o GEMM's operand.

#include "kv8_attn.h"

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdlib>
#include <mutex>
#include <vector>

#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define SK_K8W 1  // this device pass has wgmma
#else
#define SK_K8W 0
#endif

namespace fulmen::kv8wg {
namespace {

constexpr int kD = 128, kPage = 16;
constexpr int kTile = kPage * kD;  // a page's K (or V) tile of one kv head: 16 rows of 128 bytes
constexpr int kThreads = 384;
constexpr int kMaxSplits = 64;
constexpr int kML = kD + 2;  // a merge / partial row: 128 sums, then the max and the sum of P

template <int N>
struct Cfg {
    // N <= 16: two blocks an SM (twice the warps to hide the stages' latencies) at 104 registers for the
    // consumers, stages of 8 pages (4 a warpgroup) so that two blocks' rings fit
    static constexpr int blocks = 2;
    static constexpr int sp = 4;                       // pages a warpgroup a stage
    static constexpr int mt = sp / 4;                  // S^T M tiles a warpgroup a stage
    static constexpr int spages = 2 * sp;              // pages a stage
    static constexpr int skeys = spages * kPage;       // positions a stage
    static constexpr int sbytes = 2 * spages * kTile;  // a stage: its K tiles, then its V tiles
    static constexpr int stages = 3;
    static constexpr int box = N * 128;  // a 64-element fp16 box of N rows (q^T, P^T)
    static constexpr int qoff = stages * sbytes;
    static constexpr int poff = qoff + 2 * box;  // each warpgroup's P^T: mt boxes (64 keys each)
    static constexpr int xoff = poff + 2 * mt * box;
    static constexpr int xfl = 2 * 2 * 4 * (N + 1);  // the softmax exchange: [wg][parity][warp][N + 1] floats
    static constexpr int loff = xoff + 4 * xfl;      // the end's sums of P: [wg][warp][N] floats
    static constexpr int boff = loff + 4 * 2 * 4 * N;
    static constexpr size_t smem = 1024 + boff + 2 * stages * 8;
    static_assert(qoff % 1024 == 0 && box % 1024 == 0 && sbytes % 1024 == 0, "swizzled boxes 1 KB aligned");
    static_assert(2 * N * kML * 4 <= stages * sbytes, "the merge fits the ring");
    static_assert(blocks * (smem + 1024) <= 232448, "the blocks of an SM fit its shared memory");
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
__device__ __forceinline__ void tma_load_3d(uint32_t dst, const CUtensorMap *map, uint32_t bar, int c0, int c1, int c2) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];" ::"r"(dst),
        "l"(reinterpret_cast<uint64_t>(map)), "r"(bar), "r"(c0), "r"(c1), "r"(c2)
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

// a word's four e4m3 as two f16x2, exact: bytes 0, 1 the low one, bytes 2, 3 the high one (the lower
// byte the lower half)
__device__ __forceinline__ void e4x4(uint32_t w, uint32_t &lo, uint32_t &hi) {
    asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;\n}"
        : "=r"(lo), "=r"(hi)
        : "r"(w));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t sel) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(0u), "r"(sel));
    return r;
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t &d0, uint32_t &d1, uint32_t &d2, uint32_t &d3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                 : "r"(addr));
}
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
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
// the accumulators (and fragments) pinned after a wait (int4_gemm.cu's fence_acc / fence_frag)
__device__ __forceinline__ void fence_acc(float (&d)[4]) { asm volatile("" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])); }
__device__ __forceinline__ void fence_acc(float (&d)[8]) { asm volatile("" : SK_D8(0)); }
#undef SK_D8
__device__ __forceinline__ void fence_frag(uint32_t (&a)[4]) { asm volatile("" : "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])); }

// The online softmax of a step of keys for one warpgroup (s[m][]: its M tiles' S^T sums, keys
// key0 + 64 m + 16 warp + g + 8 h): the columns' maxima across the warps (shared memory, one named
// barrier), the running state's correction (O^T and the sums of P), and P^T times 1024 to the
// warpgroup's boxes.
template <int N, int MT>
__device__ __forceinline__ void softmax_step(float (&s)[MT][N / 2], float (&o)[2][N / 2], float (&mrun)[N / 8][2],
                                             float (&lrun)[N / 8][2], int64_t key0, int64_t kmask_end, int64_t pos, int G,
                                             int ncols, bool edge, int warp, int g, int tq, float *xw, const float *xr,
                                             uint8_t *pbox, int barrier_id) {
    float cm[N / 8][2];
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
    if (g == 0) {
#pragma unroll
        for (int j = 0; j < N / 8; ++j)
            if (8 * j < ncols) xw[8 * j + 2 * tq] = cm[j][0], xw[8 * j + 2 * tq + 1] = cm[j][1];
    }
    named_sync(barrier_id, 128);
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
                    const int k = 16 * warp + g + 8 * h;
                    *reinterpret_cast<__half *>(pbox + m * (N * 128) + box_off(n, k)) = __float2half_rn(pv * 1024.0f);
                }
            lrun[j][e] = lrun[j][e] * cl + ls;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) o[mt][4 * j + e] *= cl, o[mt][4 * j + 2 + e] *= cl;
        }
    }
}

template <int N>
__global__ void __launch_bounds__(kThreads, Cfg<N>::blocks)
    kv8_wg_kernel(const __grid_constant__ CUtensorMap kmap, const __grid_constant__ CUtensorMap vmap, const Params p) {
#if SK_K8W
    using C = Cfg<N>;
    constexpr int kStages = C::stages, SP = C::sp, MT = C::mt, SPAGES = C::spages, SKEYS = C::skeys;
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
    // the grid: (kv head, row, split), a row's heads adjacent: their blocks read the same pages (a page's rows
    // interleave the heads' 128 bytes) at about the same time (64 x 10k: 276 us against 293 rows first)
    const int kh = blockIdx.x, G = p.Hq / p.Hkv, R = N / G;
    // the block's rows: a run of consecutive positions of one sequence within one page, in groups of R
    // rows from the run's start (the other rows' blocks exit)
    const int64_t t = blockIdx.y + static_cast<int64_t>(p.row0), rend = p.row0 + static_cast<int64_t>(p.rows);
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
    const int nst = static_cast<int>((ctx + SKEYS - 1) / SKEYS);
    const int per = (nst + p.zs - 1) / p.zs, nsplit = (nst + per - 1) / per, sp = blockIdx.z;
    if (sp >= nsplit) return;
    const int st0 = sp * per, st1 = min(nst, st0 + per);
    const int64_t kend = min(ctx, static_cast<int64_t>(st1) * SKEYS);
    const int32_t *ptab = p.pt + static_cast<int64_t>(slot) * p.max_pages;

    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) mbar_init(full0 + 8 * s, 1), mbar_init(empty0 + 8 * s, 8);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    if (wg == 0) {  // the producer: lane i loads page i / 2's K (even) or V (odd) tile
        asm volatile("setmaxnreg.dec.sync.aligned.u32 24;");
        if (tid >= 32) return;
        const int lane = tid;
        const CUtensorMap *map = (lane & 1) ? &vmap : &kmap;
        const int64_t pend = (kend + kPage - 1) / kPage;  // the split's pages end
        auto page_of = [&](int s) {                       // the lane's page of stage s (-1: none)
            const int64_t pi = static_cast<int64_t>(s) * SPAGES + (lane >> 1);
            return lane < 2 * SPAGES && s < st1 && pi < pend ? ptab[pi] : -1;
        };
        // the next stage's page numbers read before the wait for its slot. (Tried: an L2 prefetch of the stage
        // a ring ahead, cp.async.bulk.prefetch.tensor, against the consumers' 37% of samples waiting for their
        // stage at 64 x 10k: 1.4-1.5x slower from 4 x 30k up, the prefetched lines evicted before their loads.)
        int cur = page_of(st0);
        for (int s = st0, i = 0; s < st1; ++s, ++i) {
            const int b = i % kStages;
            mbar_wait(empty0 + 8 * b, ((i / kStages) & 1) ^ 1);
            const int64_t pg0 = static_cast<int64_t>(s) * SPAGES;
            const int np = static_cast<int>(min(static_cast<int64_t>(SPAGES), pend - pg0));
            if (lane == 0) mbar_expect_tx(full0 + 8 * b, static_cast<uint32_t>(max(np, 0) * 2 * kTile));
            __syncwarp();
            if (cur >= 0) {
                const int pi = lane >> 1;
                const uint32_t dst = smem_u32(ring + b * C::sbytes + (lane & 1) * SPAGES * kTile + pi * kTile);
                tma_load_3d(dst, map, full0 + 8 * b, 0, kh, cur * kPage);
            }
            cur = page_of(s + 1);
        }
        return;
    }

    // (two blocks: 80 registers a thread at launch; the producer's 56 x 128 freed raise the consumers to
    // 80 + 28 = 108 at most: an increase past the pool blocks forever)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 104;");
    const int c = wg - 1, ctid = tid - 128, warp = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    // q^T as fp16 [N][128] in two swizzled 64-element boxes, times the softmax scale (columns past ncols 0),
    // channel d at the k index the keys' fragments give it (above): 32 (d >> 5) channels a lane, k16 step
    // (d & 31) >> 2, column 2 (d >> 5) (+ 8 for the word's high pair) + (d & 1)
    for (int i = ctid; i < N * 64; i += 256) {
        const int n = i >> 6, d = 2 * (i & 63);
        float2 v = make_float2(0.0f, 0.0f);
        if (n < ncols) {
            const int64_t off = ((t + n / G) * p.Hq + kh * G + n % G) * kD + d;
            if (p.q16) {
                const uint32_t w = *reinterpret_cast<const uint32_t *>(p.q16 + off);
                v = make_float2(__uint_as_float(w << 16), __uint_as_float(w & 0xFFFF0000u));
            } else {
                v = *reinterpret_cast<const float2 *>(p.q + off);
            }
        }
        const int kk = (d & 31) >> 2, col = 2 * (d >> 5) + ((d & 2) << 2), k = 16 * kk + col;
        const __half2 h = __floats2half2_rn(v.x * p.scale_log2, v.y * p.scale_log2);
        *reinterpret_cast<__half2 *>(qs + (k >> 6) * C::box + box_off(n, k & 63)) = h;
    }
    fence_async_smem();
    named_sync(1, 256);
    const uint32_t qa = smem_u32(qs);
    uint8_t *pbox = sm + C::poff + c * MT * C::box;
    const uint32_t pa = smem_u32(pbox);

    float o[2][N / 2], mrun[N / 8][2], lrun[N / 8][2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int i = 0; i < N / 2; ++i) o[mt][i] = 0.0f;
#pragma unroll
    for (int j = 0; j < N / 8; ++j) mrun[j][0] = mrun[j][1] = -INFINITY, lrun[j][0] = lrun[j][1] = 0.0f;
    const int64_t kmask_end = min(kend, pos + nr);
    // the O^T products' fragments: kept live (fence_frag after the wait that retires them) so that the
    // compiler does not hand their registers to the next stage's keys while the products still read them
    uint32_t va[SP][2][4];
#pragma unroll
    for (int pg = 0; pg < SP; ++pg)
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) va[pg][mt][0] = va[pg][mt][1] = va[pg][mt][2] = va[pg][mt][3] = 0u;
    auto fence_va = [&] {
#pragma unroll
        for (int pg = 0; pg < SP; ++pg)
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) fence_frag(va[pg][mt]);
    };
    // ldmatrix.trans: lane L addresses row L & 7 of matrix L >> 3 (matrix 2 mt + h: M tile mt, keys 8 h ..
    // 8 h + 7 of the page), at the 16-byte chunk of the warp's 16 dims of M tile mt
    const int lrow = 8 * ((lane >> 3) & 1) + (lane & 7), lchunk = (4 * (lane >> 4) + warp) ^ (lane & 7);
    const int vlane_off = lrow * 128 + (lchunk << 4);
    int i = 0;
    for (int s = st0; s < st1; ++s, ++i) {
        const int b = i % kStages;
        mbar_wait(full0 + 8 * b, (i / kStages) & 1);
        const uint8_t *kst = ring + b * C::sbytes + c * SP * kTile;    // the warpgroup's K tiles
        const uint8_t *vst = kst + SPAGES * kTile;                     // ... and V tiles
        float sacc[MT][N / 2];
#pragma unroll
        for (int m = 0; m < MT; ++m) {  // M tile m: widen its keys, its 8 products, wait (32 fragment registers)
            uint32_t ka[8][4];
            const uint8_t *kt = kst + (4 * m + warp) * kTile;
            uint32_t w0[8], w1[8];  // rows g, g + 8: channels 32 tq .. 32 tq + 31 (rows g and g + 8 swizzle alike)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int ch = ((2 * tq + j) ^ g) << 4;
                const uint4 a4 = *reinterpret_cast<const uint4 *>(kt + g * 128 + ch);
                const uint4 b4 = *reinterpret_cast<const uint4 *>(kt + (g + 8) * 128 + ch);
                w0[4 * j] = a4.x, w0[4 * j + 1] = a4.y, w0[4 * j + 2] = a4.z, w0[4 * j + 3] = a4.w;
                w1[4 * j] = b4.x, w1[4 * j + 1] = b4.y, w1[4 * j + 2] = b4.z, w1[4 * j + 3] = b4.w;
            }
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) e4x4(w0[kk], ka[kk][0], ka[kk][2]), e4x4(w1[kk], ka[kk][1], ka[kk][3]);
            // every fragment computed before the first product is issued; each batch waited for right after
            // its commit (kv4_attn.cu: ptxas serialises every product of the kernel otherwise)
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
        const int64_t key0 = static_cast<int64_t>(s) * SKEYS + 16 * SP * c;
        // (uniform) a key past the end, or past a row's causal limit
        const bool edge = key0 + 16 * SP > min(kmask_end, pos + 1);
        auto widen_v = [&] {  // the values of the warpgroup's pages: the warp's dims of both M tiles
#pragma unroll
            for (int pg = 0; pg < SP; ++pg) {
                uint32_t d0, d1, d2, d3;
                ldsm_x4_t(smem_u32(vst + pg * kTile + vlane_off), d0, d1, d2, d3);
                // a lane's word of matrix 2 mt + h: (key 2 tq: channels 2 g, 2 g + 1), (key 2 tq + 1: the same);
                // permuted to (channel 2 g: both keys), (channel 2 g + 1: both keys), the fragment's rows g, g + 8
                e4x4(prmt(d0, 0x3120u), va[pg][0][0], va[pg][0][1]);
                e4x4(prmt(d1, 0x3120u), va[pg][0][2], va[pg][0][3]);
                e4x4(prmt(d2, 0x3120u), va[pg][1][0], va[pg][1][1]);
                e4x4(prmt(d3, 0x3120u), va[pg][1][2], va[pg][1][3]);
                if (edge) {  // keys past the end (stale or unloaded rows; P is 0 there, but 0 x NaN is not)
                    const int64_t kb = key0 + 16 * pg + 2 * tq;
                    const uint32_t m0 = (kb < kmask_end ? 0x0000FFFFu : 0u) | (kb + 1 < kmask_end ? 0xFFFF0000u : 0u);
                    const uint32_t m1 = (kb + 8 < kmask_end ? 0x0000FFFFu : 0u) | (kb + 9 < kmask_end ? 0xFFFF0000u : 0u);
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        va[pg][mt][0] &= m0, va[pg][mt][1] &= m0;
                        va[pg][mt][2] &= m1, va[pg][mt][3] &= m1;
                    }
                }
            }
            __syncwarp();
            if (lane == 0) mbar_arrive(empty0 + 8 * b);  // the warp's reads of the stage are done
        };
        softmax_step<N, MT>(sacc, o, mrun, lrun, key0, kmask_end, pos, G, ncols, edge, warp, g, tq,
                            xs + ((c * 2 + (i & 1)) * 4 + warp) * (N + 1), xs + (c * 2 + (i & 1)) * 4 * (N + 1), pbox, 2 + c);
        widen_v();
        fence_async_smem();
        named_sync(2 + c, 128);  // P^T written by every warp
        fence_va();
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) fence_acc(o[mt]);
        wgmma_fence();
#pragma unroll
        for (int pg = 0; pg < SP; ++pg)
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) wgmma_rs<N>(o[mt], va[pg][mt], make_desc(pa + (pg >> 2) * C::box) + 2 * (pg & 3), 1);
        wgmma_commit();
        wgmma_wait<0>();
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) fence_acc(o[mt]);
        fence_va();
    }

    // the warpgroups' states to shared memory (the ring is free: every stage was waited for), merged per
    // column, the dims' order undone (O^T row 16 w + g + 8 h of M tile mt is dim 64 mt + 16 w + 2 g + h), out
    // (or the split's partial)
    named_sync(1, 256);
    float *mg = reinterpret_cast<float *>(ring);  // [wg][N][kML]
    constexpr float osc = 1.0f / 1024.0f;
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
                for (int h = 0; h < 2; ++h) mg[(c * N + n) * kML + 64 * mt + 16 * warp + 2 * g + h] = o[mt][4 * j + 2 * h + e] * osc;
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
        const int64_t tr = t + n / G, hd = static_cast<int64_t>(kh) * G + n % G;
        if (nsplit == 1) {
            __nv_bfloat16 *orow = reinterpret_cast<__nv_bfloat16 *>(p.out) + (tr * p.Hq + hd) * kD;
            const float il = l > 0.0f ? 1.0f / l : 0.0f;
#pragma unroll
            for (int c4 = 0; c4 < 4; ++c4) orow[lane + 32 * c4] = __float2bfloat16_rn(a[c4] * il);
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
        __nv_bfloat16 *orow = reinterpret_cast<__nv_bfloat16 *>(p.out) + (tr * p.Hq + hd) * kD;
#pragma unroll
        for (int c4 = 0; c4 < 4; ++c4) orow[lane + 32 * c4] = __float2bfloat16_rn(a[c4] * inv);
        __syncwarp();
    }
#endif
}

__global__ void probe_kernel(int *out) {
#if SK_K8W
    *out = 1;
#else
    *out = 0;
#endif
}

template <int N>
bool set_smem() {
    return cudaFuncSetAttribute(kv8_wg_kernel<N>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(Cfg<N>::smem)) ==
           cudaSuccess;
}

PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
    static PFN_cuTensorMapEncodeTiled_v12000 fn = [] {
        void *f = nullptr;
        cudaDriverEntryPointQueryResult q;
#if CUDART_VERSION >= 12050
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &f, 12000, cudaEnableDefault, &q) != cudaSuccess)
            f = nullptr;
#else
        if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &f, cudaEnableDefault, &q) != cudaSuccess) f = nullptr;
#endif
        return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(f);
    }();
    return fn;
}

// a pool [pages][16][Hkv][128] of bytes as a 3-D tensor (channel, kv head, row = page * 16 + position):
// boxes of one kv head's 16 rows of a page, 128-byte swizzle. Cached per (pointer, pages, Hkv): a model's
// layers each have their pools, which live as long as the backend.
bool pool_map(const void *pool, int64_t n_pages, int Hkv, CUtensorMap &out) {
    struct Entry {
        const void *ptr;
        int64_t pages;
        int hkv;
        CUtensorMap map;
    };
    static std::mutex mu;
    static std::vector<Entry> cache;
    std::lock_guard<std::mutex> lock(mu);
    for (const Entry &e : cache)
        if (e.ptr == pool && e.pages == n_pages && e.hkv == Hkv) return out = e.map, true;
    if (!encode_fn()) return false;
    CUtensorMap m;
    const cuuint64_t dims[3] = {static_cast<cuuint64_t>(kD), static_cast<cuuint64_t>(Hkv), static_cast<cuuint64_t>(n_pages * kPage)};
    const cuuint64_t strides[2] = {static_cast<cuuint64_t>(kD), static_cast<cuuint64_t>(Hkv) * kD};
    const cuuint32_t box[3] = {kD, 1, kPage}, estride[3] = {1, 1, 1};
    const CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, const_cast<void *>(pool), dims, strides, box, estride,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) return false;
    if (cache.size() >= 1024) cache.clear();
    cache.push_back(Entry{pool, n_pages, Hkv, m});
    out = m;
    return true;
}

}  // namespace

bool available() {
    static const bool ok = [] {
        const char *e = std::getenv("FULMEN_KV8_WG");
        if (e && e[0] == '0') return false;
        if (!encode_fn()) return false;
        int *d = nullptr, h = 0;
        if (cudaMalloc(&d, sizeof(int)) != cudaSuccess) return cudaGetLastError(), false;
        probe_kernel<<<1, 1>>>(d);
        const bool good = cudaMemcpy(&h, d, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess && h == 1;
        cudaFree(d);
        cudaGetLastError();
        return good && set_smem<8>() && set_smem<16>();
    }();
    return ok;
}

int cols_for(int G, int rows) {
    const int need = G * std::max(rows, 1);
    for (int n : {8, 16})
        if (need <= n || (n == 16 && G <= 16)) return n;
    return 0;
}

int blocks_per_sm(int cols) { return cols == 8 ? Cfg<8>::blocks : Cfg<16>::blocks; }
int stage_keys(int cols) { return cols == 8 ? Cfg<8>::skeys : Cfg<16>::skeys; }

bool run(const Params &p, const void *kc, const void *vc, int64_t n_pages, cudaStream_t s) {
    if (!available() || p.rows <= 0 || p.Hkv <= 0 || p.Hq % p.Hkv || p.zs < 1 || p.zs > kMaxSplits || n_pages <= 0) return false;
    const int G = p.Hq / p.Hkv;
    if ((p.cols != 8 && p.cols != 16) || G > p.cols) return false;
    CUtensorMap km, vm;
    if (!pool_map(kc, n_pages, p.Hkv, km) || !pool_map(vc, n_pages, p.Hkv, vm)) return false;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(p.Hkv), static_cast<unsigned>(p.rows), static_cast<unsigned>(p.zs));
    cfg.blockDim = dim3(kThreads), cfg.stream = s;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization, at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at, cfg.numAttrs = p.pdl ? 1 : 0;
    if (p.cols == 8) {
        cfg.dynamicSmemBytes = Cfg<8>::smem;
        return cudaLaunchKernelEx(&cfg, kv8_wg_kernel<8>, km, vm, p) == cudaSuccess;
    }
    cfg.dynamicSmemBytes = Cfg<16>::smem;
    return cudaLaunchKernelEx(&cfg, kv8_wg_kernel<16>, km, vm, p) == cudaSuccess;
}

}  // namespace fulmen::kv8wg
