// SPDX-License-Identifier: Apache-2.0
// thin8.cu - see thin8.h.
//
// A block is a tile of 128 weight rows of one product over all of K: a producer warp and two consumer
// warpgroups (64 rows each). Per stage of 128 columns the producer loads the tile's 16 KB of codes (one
// bulk copy: the I8F copy keeps a tile's stage contiguous) and x's 32 x 128 fp16 (two TMA boxes, 128-byte
// swizzle) into a 4-stage mbarrier ring; the weights of the first stages are requested before
// griddepcontrol.wait (they do not depend on the kernel before). A consumer warp reads its lane's 32 bytes
// of a half stage (rows g and g + 8 of its 16, the four k16 steps' slots 2t, 2t + 1, 2t + 8, 2t + 9),
// converts them to fp16 (exact: the codes are integers) and issues four wgmma.m64n32k16 with A from
// registers; one half stage's conversion overlaps the other's wgmmas (wait_group 1). The epilogue
// multiplies by the row scale and writes y[token][row].
//
// Measured (H100, cold L2, Inkling 2 Mini at 32 rows; scratchpad thin8*.cu): the attention's products of a
// visit (q, og, k, v, rel, sink: 8600 rows, 19.8 MB of codes, three inputs) 14.9 us against cuBLAS on the fp16
// copies 22.4 (core layers: q/og/rel/sink fused, k and v batched) or 17.2 (one fused GEMM) plus ~2 us of
// splits. Lone matrices of a few thousand rows (o, the router) are slower than cuBLAS: few tiles, and the
// wgmma at n32 from registers runs at ~1/3 of the tensor cores' peak (the consumer is the limit: streaming
// alone took 9.5 us); splitting K over more blocks cost more in the ordered reduction than it saved.

#include "thin8.h"

#include <cuda.h>
#include <cudaTypedefs.h>

#include <algorithm>
#include <map>
#include <mutex>
#include <tuple>

#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define SK_T8 1
#else
#define SK_T8 0
#endif

namespace fulmen::thin8 {
namespace {

constexpr int kTR = 128, kKS = 128, kStageW = kTR * kKS, kST = 4, kNV = 32, kThreads = 32 * 9;
constexpr int kXB = kNV * kKS * 2;  // a stage's x: two boxes of 32 rows x 64 fp16
constexpr size_t kSmem = 1024 + size_t(kST) * (kXB + kStageW) + 2 * kST * sizeof(uint64_t);

__device__ __forceinline__ uint32_t smem_u32(const void *p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count)); }
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
    asm volatile(
        "{\n .reg .pred p;\n WAIT:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT;\n}" ::"r"(bar), "r"(parity)
        : "memory");
}
__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap *map, uint32_t bar, int c0, int c1) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];" ::"r"(dst),
                 "l"(reinterpret_cast<uint64_t>(map)), "r"(bar), "r"(c0), "r"(c1)
                 : "memory");
}
__device__ __forceinline__ void bulk_load(uint32_t dst, const void *src, uint32_t bytes, uint32_t bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst), "l"(src), "r"(bytes),
                 "r"(bar)
                 : "memory");
}
__device__ __forceinline__ uint64_t make_desc(uint32_t addr) {  // K-major, 128-byte swizzle (int4_gemm.cu's)
    uint64_t d = 0;
    d |= static_cast<uint64_t>((addr & 0x3FFFFu) >> 4);
    d |= static_cast<uint64_t>(1) << 16;
    d |= static_cast<uint64_t>(1024 >> 4) << 32;
    d |= static_cast<uint64_t>(1) << 62;
    return d;
}
#define SK_D8(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3]), "+f"(d[i + 4]), "+f"(d[i + 5]), "+f"(d[i + 6]), "+f"(d[i + 7])
__device__ __forceinline__ void wgmma32(float (&d)[16], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, %21, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}"
        : SK_D8(0), SK_D8(8)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
#undef SK_D8
__device__ __forceinline__ void fence_acc(float (&d)[16]) {
#pragma unroll
    for (int i = 0; i < 16; ++i) asm volatile("" : "+f"(d[i]));
}
__device__ __forceinline__ void fence_frag(uint32_t (&a)[4][4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) asm volatile("" : "+r"(a[i][0]), "+r"(a[i][1]), "+r"(a[i][2]), "+r"(a[i][3]));
}
// four int8 (two's complement) as two f16x2: bytes 0, 1 -> lo, 2, 3 -> hi (exact)
__device__ __forceinline__ void i8x4_h(uint32_t w, uint32_t &lo, uint32_t &hi) {
    const uint32_t u = w ^ 0x80808080u;
    const __half2 k1152 = __halves2half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480));
    uint32_t a = __byte_perm(u, 0x64646464u, 0x5140), b = __byte_perm(u, 0x64646464u, 0x7362);
    const __half2 ha = __hsub2(*reinterpret_cast<__half2 *>(&a), k1152), hb = __hsub2(*reinterpret_cast<__half2 *>(&b), k1152);
    lo = *reinterpret_cast<const uint32_t *>(&ha), hi = *reinterpret_cast<const uint32_t *>(&hb);
}

struct KJob {
    const uint8_t *w;
    const float *sc;
    float *y;
    int n, K, xi, block0;
};
struct Params {
    CUtensorMap maps[kMaxX];
    KJob j[kMaxJobs];
    int nj, M;
};

// I8F: [tile (128 rows)][stage (128 columns)][warpgroup 2][half stage 2][warp 4][half 2][lane 32][16 bytes]:
// lane (g, t) of warp w of warpgroup c holds rows 64c + 16w + g (A) and + 8 (B); half 0 = words A0 B0 A1 B1,
// half 1 = A2 B2 A3 B3, word As = row A's codes at columns 16s + 2t, +1, +8, +9 of the half stage.
__device__ __forceinline__ void frags(const uint8_t *wst, int c, int h, int warp, int lane, uint32_t (&a)[4][4]) {
    const uint4 *src = reinterpret_cast<const uint4 *>(wst + (c * 2 + h) * 4096) + (warp * 2) * 32 + lane;
    const uint4 h0 = src[0], h1 = src[32];
    const uint32_t wd[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
#pragma unroll
    for (int st = 0; st < 4; ++st) i8x4_h(wd[2 * st], a[st][0], a[st][2]), i8x4_h(wd[2 * st + 1], a[st][1], a[st][3]);
}
__device__ __forceinline__ void mma4(float (&acc)[16], const uint32_t (&a)[4][4], uint32_t xbox, bool first) {
    const uint64_t d0 = make_desc(xbox);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int st = 0; st < 4; ++st) wgmma32(acc, a[st], d0 + 2 * st, !(first && st == 0));
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}

__global__ void __launch_bounds__(kThreads, 2) thin8_kernel(const __grid_constant__ Params P) {
#if SK_T8
    extern __shared__ uint8_t smem_raw[];
    uint8_t *smem = reinterpret_cast<uint8_t *>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t{1023});
    uint8_t *xs = smem, *ws = xs + kST * kXB;
    uint64_t *bars = reinterpret_cast<uint64_t *>(ws + kST * kStageW);
    const uint32_t full0 = smem_u32(bars), empty0 = smem_u32(bars + kST);
    int e = 0;
    while (e + 1 < P.nj && int(blockIdx.x) >= P.j[e + 1].block0) ++e;
    const KJob &J = P.j[e];
    const int tile = int(blockIdx.x) - J.block0, nst = J.K / kKS;
    if (threadIdx.x == 0) {
        for (int s = 0; s < kST; ++s) mbar_init(full0 + 8 * s, 1), mbar_init(empty0 + 8 * s, 2);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    const int wg = threadIdx.x >> 7, lane = threadIdx.x & 31;
    if (wg == 2) {  // the producer
        if (lane == 0) {
            const CUtensorMap *map = &P.maps[J.xi];
            asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(map)) : "memory");
            const uint8_t *wt = J.w + int64_t(tile) * nst * kStageW;
            const int pre = min(kST, nst);
            for (int i = 0; i < pre; ++i) {
                mbar_expect_tx(full0 + 8 * i, kStageW + kXB);
                bulk_load(smem_u32(ws + i * kStageW), wt + int64_t(i) * kStageW, kStageW, full0 + 8 * i);
            }
            asm volatile("griddepcontrol.wait;" ::: "memory");
            asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
            for (int i = 0; i < pre; ++i) {
                const uint32_t xd = smem_u32(xs + i * kXB);
                tma_load_2d(xd, map, full0 + 8 * i, i * kKS, 0), tma_load_2d(xd + kXB / 2, map, full0 + 8 * i, i * kKS + 64, 0);
            }
            for (int i = pre; i < nst; ++i) {
                const int s = i % kST;
                mbar_wait(empty0 + 8 * s, ((i / kST) & 1) ^ 1);
                mbar_expect_tx(full0 + 8 * s, kStageW + kXB);
                bulk_load(smem_u32(ws + s * kStageW), wt + int64_t(i) * kStageW, kStageW, full0 + 8 * s);
                const uint32_t xd = smem_u32(xs + s * kXB);
                tma_load_2d(xd, map, full0 + 8 * s, i * kKS, 0), tma_load_2d(xd + kXB / 2, map, full0 + 8 * s, i * kKS + 64, 0);
            }
        }
        return;
    }
    const int c = wg, tid = threadIdx.x & 127, warp = tid >> 5;
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
    uint32_t a0[4][4], a1[4][4];
    int prev = -1;
    for (int i = 0; i < nst; ++i) {
        const int s = i % kST;
        mbar_wait(full0 + 8 * s, (i / kST) & 1);
        const uint8_t *wst = ws + s * kStageW;
        const uint32_t xa = smem_u32(xs + s * kXB);
        frags(wst, c, 0, warp, lane, a0);
        mma4(acc, a0, xa, i == 0);
        if (prev >= 0) {  // the previous stage's second half has retired: a1 and its slot are free
            asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
            fence_frag(a1);
            if (tid == 0) mbar_arrive(empty0 + 8 * prev);
        }
        frags(wst, c, 1, warp, lane, a1);
        mma4(acc, a1, xa + kXB / 2, false);
        asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
        fence_frag(a0);
        prev = s;
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    fence_acc(acc);
    fence_frag(a1);
    asm volatile("griddepcontrol.wait;" ::: "memory");  // (the outputs' last readers are done)
    const int g = lane >> 2, t = lane & 3, M = P.M;
    const int rA = tile * kTR + 64 * c + 16 * warp + g, rB = rA + 8;
    const float sa = rA < J.n ? __ldg(J.sc + rA) : 0.0f, sb = rB < J.n ? __ldg(J.sc + rB) : 0.0f;
#pragma unroll
    for (int jn = 0; jn < kNV / 8; ++jn)
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int tok = 8 * jn + 2 * t + q;
            if (tok >= M) continue;
            if (rA < J.n) J.y[int64_t(tok) * J.n + rA] = acc[4 * jn + q] * sa;
            if (rB < J.n) J.y[int64_t(tok) * J.n + rB] = acc[4 * jn + 2 + q] * sb;
        }
#endif
}

// a thread per 16-byte piece of the copy: (tile, stage, warpgroup, half stage, warp, half, lane)
__global__ void i8f_kernel(uint8_t *dst, const int8_t *codes, int n, int K) {
    const int nst = K / kKS;
    const size_t pieces = size_t((n + kTR - 1) / kTR) * nst * (kStageW / 16);
    for (size_t p = size_t(blockIdx.x) * blockDim.x + threadIdx.x; p < pieces; p += size_t(gridDim.x) * blockDim.x) {
        const int lane = int(p % 32), hh = int(p / 32 % 2), w = int(p / 64 % 4), h = int(p / 256 % 2), cg = int(p / 512 % 2);
        const size_t ts = p / 1024;
        const int s = int(ts % nst), T = int(ts / nst);
        const int g = lane >> 2, t = lane & 3, rA = T * kTR + 64 * cg + 16 * w + g, rB = rA + 8;
        uint32_t word[4];
        for (int q = 0; q < 4; ++q) {  // words A_st, B_st for st = 2 hh + q / 2
            const int st = 2 * hh + q / 2, r = (q & 1) ? rB : rA, c0 = kKS * s + 64 * h + 16 * st + 2 * t;
            uint32_t v = 0;
            if (r < n) {
                const int8_t *row = codes + size_t(r) * K;
                v = uint32_t(uint8_t(row[c0])) | uint32_t(uint8_t(row[c0 + 1])) << 8 | uint32_t(uint8_t(row[c0 + 8])) << 16 |
                    uint32_t(uint8_t(row[c0 + 9])) << 24;
            }
            word[q] = v;
        }
        reinterpret_cast<uint4 *>(dst)[p] = make_uint4(word[0], word[1], word[2], word[3]);
    }
}

// a block a row: its largest magnitude, then the codes (lrintf of x / s, s = max / 127; 1 for a zero row)
__global__ void quant_kernel(int8_t *codes, float *scales, const uint16_t *w, int K) {
    __shared__ float red[32];
    const uint16_t *row = w + size_t(blockIdx.x) * K;
    auto val = [&](int c) { return __uint_as_float(uint32_t(row[c]) << 16); };
    float mx = 0.0f;
    for (int c = threadIdx.x; c < K; c += blockDim.x) mx = fmaxf(mx, fabsf(val(c)));
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
    __syncthreads();
    if (threadIdx.x < 32) {
        float m = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (threadIdx.x == 0) red[0] = m;
    }
    __syncthreads();
    const float s = red[0] > 0.0f ? red[0] / 127.0f : 1.0f, inv = 1.0f / s;
    for (int c = threadIdx.x; c < K; c += blockDim.x) codes[size_t(blockIdx.x) * K + c] = int8_t(__float2int_rn(val(c) * inv));
    if (threadIdx.x == 0) scales[blockIdx.x] = s;
}

__global__ void probe_kernel(int *out) {
#if SK_T8
    *out = 1;
#else
    *out = 0;
#endif
}

PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
    static PFN_cuTensorMapEncodeTiled_v12000 fn = [] {
        PFN_cuTensorMapEncodeTiled_v12000 f = nullptr;
        cudaDriverEntryPointQueryResult q{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", reinterpret_cast<void **>(&f), 12000, cudaEnableDefault, &q) !=
                cudaSuccess ||
            q != cudaDriverEntryPointSuccess)
            f = nullptr, cudaGetLastError();
        return f;
    }();
    return fn;
}

// x's tensor map (dims K x M, boxes of 32 rows x 64 columns), kept by (x, K, M): a step's inputs are
// buffers of fixed addresses
bool xmap(const __half *x, int K, int M, CUtensorMap &out) {
    static std::mutex mu;
    static std::map<std::tuple<const void *, int, int>, CUtensorMap> cache;
    std::lock_guard<std::mutex> lk(mu);
    const auto key = std::make_tuple(static_cast<const void *>(x), K, M);
    if (const auto it = cache.find(key); it != cache.end()) return out = it->second, true;
    PFN_cuTensorMapEncodeTiled_v12000 fn = encode_fn();
    if (!fn) return false;
    CUtensorMap m;
    const cuuint64_t dims[2] = {cuuint64_t(K), cuuint64_t(M)}, strides[1] = {cuuint64_t(K) * 2};
    const cuuint32_t box[2] = {64, cuuint32_t(kNV)}, es[2] = {1, 1};
    if (fn(&m, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, const_cast<__half *>(x), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
           CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        return false;
    if (cache.size() > 4096) cache.clear();
    cache.emplace(key, m);
    out = m;
    return true;
}

}  // namespace

bool available() {
    static const bool ok = [] {
        int *d = nullptr, h = 0;
        if (cudaMalloc(&d, sizeof(int)) != cudaSuccess) return cudaGetLastError(), false;
        probe_kernel<<<1, 1>>>(d);
        const bool good = cudaMemcpy(&h, d, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess && h == 1;
        cudaFree(d);
        cudaGetLastError();
        return good && encode_fn() != nullptr &&
               cudaFuncSetAttribute(thin8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(kSmem)) == cudaSuccess;
    }();
    return ok;
}

size_t i8f_bytes(int64_t n, int64_t K) { return size_t((n + kTR - 1) / kTR) * size_t(K) * kTR; }

void make_i8f(void *dst, const int8_t *codes, int64_t n, int64_t K, cudaStream_t s) {
    const size_t pieces = i8f_bytes(n, K) / 16;
    i8f_kernel<<<unsigned(std::min<size_t>((pieces + 255) / 256, 4096)), 256, 0, s>>>(static_cast<uint8_t *>(dst), codes, int(n), int(K));
}

void quant_rows(int8_t *codes, float *scales, const uint16_t *bf16, int64_t n, int64_t K, cudaStream_t s) {
    quant_kernel<<<unsigned(n), 256, 0, s>>>(codes, scales, bf16, int(K));
}

bool run(const Job *jobs, int nj, int M, bool pdl, cudaStream_t s) {
    if (nj < 1 || nj > kMaxJobs || M < 1 || M > kMaxRows || !available()) return false;
    Params P{};
    P.nj = nj, P.M = M;
    const __half *xs[kMaxX] = {};
    int nx = 0, blocks = 0;
    for (int i = 0; i < nj; ++i) {
        const Job &a = jobs[i];
        if (a.K % kKS || a.n < 1) return false;
        int xi = 0;
        while (xi < nx && xs[xi] != a.x) ++xi;
        if (xi == nx) {
            if (nx == kMaxX || !xmap(a.x, a.K, M, P.maps[nx])) return false;
            xs[nx++] = a.x;
        }
        P.j[i] = KJob{static_cast<const uint8_t *>(a.w), a.sc, a.y, a.n, a.K, xi, blocks};
        blocks += (a.n + kTR - 1) / kTR;
    }
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(unsigned(blocks)), cfg.blockDim = dim3(kThreads), cfg.dynamicSmemBytes = kSmem, cfg.stream = s;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization, at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at, cfg.numAttrs = pdl ? 1 : 0;
    return cudaLaunchKernelEx(&cfg, thin8_kernel, P) == cudaSuccess;
}

}  // namespace fulmen::thin8
