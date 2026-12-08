// SPDX-License-Identifier: Apache-2.0
// int4_gemm.cu - see int4_gemm.h.
//
// The GEMM kernel: persistent (one CTA per SM), warp-specialised. A tile is 256 weight rows of
// one expert x one pass (up to 128 of its tokens). Thread 0 (warpgroup 0) is the producer: per
// 128-column scale group (a stage) it loads the tile's weights, sixteen contiguous 1 KB runs
// (sixteen 16-row tiles x two 64-column chunks of int4_group.h's layout), with bulk copies, and
// the pass's 128 x 128 fp16 activation block with two TMA loads (128-byte swizzle), into a 4-stage
// mbarrier ring. Warpgroups 1 and 2 take 128 rows each, as two 64-row blocks (two accumulators).
// Per half stage (one 64-column chunk) a warp reads its two 16-row tiles' 512-byte chunk (one
// 16-byte load per lane each), unpacks each 32-bit word into the four f16x2 registers of one k16
// step's A fragment (the decode tile's int4x8_f16x2), multiplies them by the rows' group scale in
// fp16 (q * s rounded once; the decode tile folds the scale into its fp32 group sums instead),
// and issues eight wgmma.m64n128k16 with A from registers and the activation box from shared
// memory, fp32 accumulators. The fragments of one half are converted while the other half's
// wgmmas run (two register sets, wait_group 1). A tile's width is its pass's tokens rounded up to
// 32, 64, 96 or 128 (wgmma n32 .. n128 into one set of accumulator registers, a copy of the mainloop
// per width): at ~1700 tokens 128-token tiles left ~40% of the multiply-adds on padding. (Separate
// launches per width, as before, each had a tail: 1024 tokens took 502 us against 348 on 128 always.)
//
// Performance (H100, one layer of Qwen3-30B-A3B's experts): 8192 tokens 1473 us, 1024 tokens
// 326 us (the blockwise-fp8 CUTLASS GEMM: 1255 / 341). The 256-row tile halves the activation
// bytes per multiply-add (the activations are fp16, the weights int4). The GLU uses the fast
// sigmoid, and the producer hands each tile to the consumers through a shared-memory ring with one
// descriptor per activation box. The unpacking (LOP3, fp16 subtract and scale) is the largest
// share left, ~30%. Two alternatives measured no better and are not kept: a W4A8 form (int4 ->
// e4m3 in registers, fp8 wgmma) moves the same bytes per multiply-add; folding the group scale in
// fp32 as the decode tiles do doubles the epilogues and raises the L2 traffic.
//
// The k order. int4_group.h places k-slots 2t, 2t+1, 2t+8, 2t+9 of step s of chunk c at
// columns 64c + 16t + 4s .. +3 (so a decode lane's x for its four steps is one 32-byte run).
// wgmma reads B from shared memory in the canonical k order, so the activation rows are stored
// with every 64-column chunk permuted to match (chunk_pos), by the gather kernel for gate/up
// and by the gate/up epilogue for down.
//
// Epilogues, each warpgroup on its own. A warp's fragment rows g and g + 8 are matrix rows 16T + 2g
// and 16T + 2g + 1: gate and up of one GLU output (w1 is interleaved) or two adjacent outputs (w2).
// gate/up: per 32 tokens the fp32 sums staged in shared memory in chunk order (a warpgroup's 128
// rows give one 64-column chunk of the down GEMM's activations), then the GLU in a rolled loop,
// to fp16, 128-byte rows out (the code stays small: see consume). down: bf16 pairs staged as [token][128] per half tile, then 256-byte rows out. Rows
// past the pass's tokens are not written.

#include "int4_gemm.h"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>

#include <algorithm>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define SK_I4G 1  // this device pass has wgmma
#else
#define SK_I4G 0
#endif

namespace fulmen::int4_gemm {
namespace {

constexpr int kTM = 256;  // weight rows per tile: two consumer warpgroups x two 64-row blocks
constexpr int kTN = 128;  // tokens per tile: one pass (cuda_backend.cu's kGeRows)
constexpr int kKG = 128;  // columns per stage: one scale group
constexpr int kXBytes = kTN * kKG * 2;       // two 64-column TMA boxes of 128 rows x 128 bytes
constexpr int kOutBytes = 2 * kTN * 64 * 2;  // gate/up's staging: per warpgroup, 128 tokens x 64 fp16
// the producer warpgroup and two consumer warpgroups; setmaxnreg moves registers from the first to
// the others (40 / 232), which hold two accumulators and two fragment sets each
constexpr int kThreads = 384;

// The GLU's sigmoid on the fast intrinsics (ex2.approx and an approximate reciprocal, ~4
// instructions against ~40 for expf and a correct division): ncu put the accurate form at ~19% of
// the gate/up kernel's stall samples, in an epilogue the tensor cores sit out. Its ~1e-6 relative
// error vanishes in the fp16 rounding of the result.
__device__ __forceinline__ float sigm(float x) { return __fdividef(1.0f, 1.0f + __expf(-x)); }

// The capped GLU b1 tanh(g / b1) sigmoid(g) b2 tanh(u / b2) (Inkling 2's experts: b1 = 4, b2 = 25) on
// three special-function instructions, not ~8 (tanhf twice, the sigmoid, two correctly rounded
// divisions). With e = exp(-2|x|), tanh|x| = (1 - e) / (1 + e) (below |x| = 1/16 the series, where
// 1 - e cancels); exp(-|g|) is e1 squared when b1 = 4; one reciprocal serves the three quotients.
// Relative error ~2e-6 against double (the fp16 output's half ulp is 4.9e-4).
__device__ __forceinline__ float ex2a(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float rcpa(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float tanh_ser(float x) {
    const float x2 = x * x;
    return x * fmaf(x2, fmaf(x2, 2.0f / 15.0f, -1.0f / 3.0f), 1.0f);
}
__device__ __forceinline__ float glu_cap(float g, float u, float b1, float b2, float ib1, float ib2) {
    constexpr float kL2e = 1.4426950408889634f;
    const float ag = fabsf(g), au = fabsf(u);
    const float e1 = ex2a(-2.0f * kL2e * ib1 * ag);           // exp(-2|g| / b1)
    const float es = b1 == 4.0f ? e1 * e1 : ex2a(-kL2e * ag);  // exp(-|g|)
    const float eu = ex2a(-2.0f * kL2e * ib2 * au);           // exp(-2|u| / b2)
    const float A = 1.0f + e1, B = 1.0f + es, C = 1.0f + eu;
    const float R = rcpa(A * B * C);
    const float xg = g * ib1, xu = u * ib2;
    const float tg = fabsf(xg) < 0.0625f ? tanh_ser(xg) : copysignf((1.0f - e1) * B * C * R, g);
    const float tu = fabsf(xu) < 0.0625f ? tanh_ser(xu) : copysignf((1.0f - eu) * A * B * R, u);
    const float sg = (g >= 0.0f ? 1.0f : es) * A * C * R;  // 1 / (1 + exp(-g))
    return (b1 * tg) * sg * (b2 * tu);
}

// Position within its 64-column chunk at which column c of an activation row is stored: the
// k-slot that meets column c in int4_group.h's fragments (see the top). Step s's slots 2t + e
// and 8 + 2t + e are columns 16t + 4s + e and 16t + 4s + 2 + e.
__host__ __device__ __forceinline__ int chunk_pos(int c) {
    const int o = c >> 1, t = o >> 3, s = (o >> 1) & 3, h = o & 1;
    return 2 * (8 * s + t + 4 * h) + (c & 1);
}

// cuda_backend.cu's int4x8_f16x2 (the decode tile's unpack; keep the two alike): one packed word
// to its 8 values as the four f16x2 registers of an m16n8k16 / wgmma k16 A fragment (Marlin's
// and FasterTransformer's magic-number dequantization, Apache-2.0; NOTICE).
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
__device__ __forceinline__ uint32_t hmul2u(uint32_t a, __half2 b) {
    __half2 r = __hmul2(*reinterpret_cast<__half2 *>(&a), b);
    return *reinterpret_cast<uint32_t *>(&r);
}
// FP4G (kernels/formats.cuh's e2m1x8_f16x2, the decode tile's unpack; keep the two alike): one word of
// E2M1 codes to its eight values times 2^-14 as the four f16x2 registers, in int4x8_f16x2's order
__device__ __forceinline__ void e2m1x8_f16x2(uint32_t w, uint32_t (&h)[4]) {
    h[0] = w & 0x8E008E00u;
    h[1] = (w << 3) & 0x8E008E00u;
    h[2] = ((w << 9) & 0x0E000E00u) | ((w << 2) & 0x80008000u);
    h[3] = ((w << 6) & 0x0E000E00u) | ((w << 1) & 0x80008000u);
}
// an e4m3 byte as both halves of an f16x2 (exact)
__device__ __forceinline__ __half2 e4m3_h2(uint32_t byte) {
    uint32_t out;
    const unsigned short in = static_cast<unsigned short>((byte & 0xFFu) * 0x0101u);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(in));
    return *reinterpret_cast<const __half2 *>(&out);
}
// the two e4m3 of the low 16 bits (byte 0 the lower k) as an f16x2 (exact)
__device__ __forceinline__ uint32_t e4m3x2_u(uint32_t pair) {
    uint32_t out;
    const unsigned short in = static_cast<unsigned short>(pair & 0xFFFFu);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(in));
    return out;
}

// ---------------------------------------------------------------- sm90 primitives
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
// predicated rather than branched around: ptxas serialises wgmma near divergent paths (C7520)
__device__ __forceinline__ void mbar_arrive_if(uint32_t bar, bool pred) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, %1, 0;\n @p mbarrier.arrive.shared::cta.b64 _, [%0];\n}" ::"r"(bar),
        "r"(static_cast<int>(pred))
        : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
    asm volatile(
        "{\n .reg .pred p;\n WAIT:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT;\n}" ::"r"(bar),
        "r"(parity)
        : "memory");
}
__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap *map, uint32_t bar, int c0, int c1) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];" ::"r"(dst),
        "l"(reinterpret_cast<uint64_t>(map)), "r"(bar), "r"(c0), "r"(c1)
        : "memory");
}
__device__ __forceinline__ void bulk_load(uint32_t dst, const void *src, uint32_t bytes, uint32_t bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
                 "l"(src), "r"(bytes), "r"(bar)
                 : "memory");
}
__device__ __forceinline__ void named_sync(int id, int count) {
    asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(count) : "memory");
}
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wgmma_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }

// Shared-memory descriptor of a K-major operand with 128-byte swizzle (8-row atoms of 1 KB, the
// tile 1 KB aligned): stride byte offset 1 KB between 8-row groups, leading byte offset unused;
// a k16 step within the 128-byte row adds 32 bytes to the start address.
__device__ __forceinline__ uint64_t make_desc(uint32_t addr) {
    uint64_t d = 0;
    d |= static_cast<uint64_t>((addr & 0x3FFFFu) >> 4);
    d |= static_cast<uint64_t>(1) << 16;
    d |= static_cast<uint64_t>(1024 >> 4) << 32;
    d |= static_cast<uint64_t>(1) << 62;
    return d;
}

#define SK_D8(i) \
    "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3]), "+f"(d[i + 4]), "+f"(d[i + 5]), "+f"(d[i + 6]), "+f"(d[i + 7])
#define SK_D64 SK_D8(0), SK_D8(8), SK_D8(16), SK_D8(24), SK_D8(32), SK_D8(40), SK_D8(48), SK_D8(56)
#define SK_D48 SK_D8(0), SK_D8(8), SK_D8(16), SK_D8(24), SK_D8(32), SK_D8(40)
#define SK_D32 SK_D8(0), SK_D8(8), SK_D8(16), SK_D8(24)
#define SK_D16 SK_D8(0), SK_D8(8)

// D[64 x NV] (+)= A[64 x 16] B[NV x 16]^T: A from registers (fp16, the k16 fragment), B K-major in
// shared memory, fp32 accumulators. NV: the tile's width in tokens (32, 64, 96 or 128). Every width
// writes a prefix of one 64-register array: wgmma's accumulator for N columns is the first N / 2 of
// N = 128's (column block j of 8 in registers 4j .. 4j + 3), so the tiles of every width share the
// registers and one kernel runs them all.
template <int NV>
__device__ __forceinline__ void wgmma_rs(float (&d)[64], const uint32_t (&a)[4], uint64_t desc, int scale_d);
template <>
__device__ __forceinline__ void wgmma_rs<128>(float (&d)[64], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, %69, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, p, 1, 1, 0;\n}"
        : SK_D64
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
template <>
__device__ __forceinline__ void wgmma_rs<96>(float (&d)[64], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, %53, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n96k16.f32.f16.f16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, {%48,%49,%50,%51}, %52, p, 1, 1, 0;\n}"
        : SK_D48
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
template <>
__device__ __forceinline__ void wgmma_rs<64>(float (&d)[64], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, %37, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}"
        : SK_D32
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
template <>
__device__ __forceinline__ void wgmma_rs<32>(float (&d)[64], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, %21, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}"
        : SK_D16
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
// The compiler takes a wgmma's register operands as consumed at issue; the hardware reads the A
// fragments and writes the accumulators until wait_group retires it. These pin both at a point
// after the wait: the accumulators' reads stay below it, and the fragments' registers are not
// reused above it (CUTLASS's warpgroup_fence_operand).
__device__ __forceinline__ void fence_acc(float (&d)[64]) { asm volatile("" : SK_D64); }
#define SK_A4(b, i) "+r"(a[b][i][0]), "+r"(a[b][i][1]), "+r"(a[b][i][2]), "+r"(a[b][i][3])
__device__ __forceinline__ void fence_frag(uint32_t (&a)[2][4][4]) {
    asm volatile("" : SK_A4(0, 0), SK_A4(0, 1), SK_A4(0, 2), SK_A4(0, 3), SK_A4(1, 0), SK_A4(1, 1), SK_A4(1, 2), SK_A4(1, 3));
}
#undef SK_A4
#undef SK_D64
#undef SK_D48
#undef SK_D32
#undef SK_D16
#undef SK_D8

struct Params {
    const int32_t *meta, *exps, *start, *pass_u, *pass_b;
    const Backend::ExpertW *table;
    int w1;    // gate/up (w1, the GLU epilogue) or down (w2)
    int N, K;  // weight rows and columns
    void *out;
    int silu;
    float b1, b2;
    int out32;  // down: fp32 rows (else bf16)
    float ib1 = 0.0f, ib2 = 0.0f;  // the capped GLU's 1 / b1, 1 / b2
};

// The weight formats (template WF): 5 INT4G (int4_group.h; scales fp32 [K / 128][N] in Weight::scale),
// 8 FP4G (backend.h: E2M1 codes in the same fragment order, then an e4m3 scale per row per 16
// columns inside the matrix, then the factor; a lane's 16 columns of a chunk share a scale, so the
// scales change with the half stage, not the stage). FP4G's values come times 2^-14: the epilogue
// multiplies the sums by 2^14 and the factor. 9 FP8F (backend.h: e4m3 values in that order at 8 bits,
// FP4G's scales and factor): a stage's weights are twice the bytes, so three stages fit, not four.
constexpr int kInt4 = 5, kFp4 = 8, kFp8 = 9;
template <int WF>
struct Cfg {
    static constexpr int stages = WF == kFp8 ? 3 : 4;
    static constexpr int wbytes = WF == kFp8 ? kTM * kKG : kTM * kKG / 2;  // a stage's weights: sixteen 16-row tiles
    static constexpr int tbytes = wbytes / 16;                              // ... one tile's: two 64-column chunks
    static constexpr int tmul = WF == kFp8 ? 16 : 8;                        // a tile's bytes per column of K
    static constexpr size_t smem = 1024 + stages * (kXBytes + wbytes) + kOutBytes + 2 * stages * sizeof(uint64_t) + stages * 32;
};
static_assert(Cfg<kFp8>::smem <= 232448, "three FP8F stages fit the shared memory");

// A tile's width: VAR (the kernel for calls of up to FULMEN_I4G_VAR_PAIRS pairs), its pass's tokens rounded
// up to 32, 64, 96 or 128; else 128. A kernel holding several widths' mainloops has its wgmmas serialised
// by ptxas (C7511, too few registers for their pipeline: tried 64/128 only, and 240 registers for the
// consumers, the producer warpgroup at 24): its 128-token tiles ran ~9% slower (4500 tokens 1370 -> 1487 us)
// while the calls of a few hundred tokens, mostly narrow passes, gained more (384: 511 -> 380 us). So both.
template <bool VAR>
__device__ __forceinline__ int tile_width(int m) {
    if constexpr (VAR) return m > 96 ? 128 : m > 64 ? 96 : m > 32 ? 64 : 32;
    else return 128;
}

// One consumer warpgroup's half stage (one 64-column chunk: k16 steps 4h .. 4h + 3) for its two
// 64-row blocks: the lanes' words of the chunk to A fragments, scaled.
template <int WF>
__device__ __forceinline__ void frags(const uint8_t *wstage, const int (&lt)[2], int lane, int h, const __half2 (&sa)[2],
                                      const __half2 (&sb)[2], uint32_t (&a)[2][4][4]) {
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        if constexpr (WF == kFp8) {  // the lane's 32 bytes: step st's row A word, then row B's
            const uint4 *src = reinterpret_cast<const uint4 *>(wstage + lt[b] * Cfg<WF>::tbytes + h * (Cfg<WF>::tbytes / 2)) + 2 * lane;
            const uint4 u0 = src[0], u1 = src[1];
            const uint32_t ww[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
            for (int st = 0; st < 4; ++st) {
                const uint32_t wa = ww[2 * st], wb = ww[2 * st + 1];
                a[b][st][0] = hmul2u(e4m3x2_u(wa), sa[b]), a[b][st][1] = hmul2u(e4m3x2_u(wb), sb[b]);
                a[b][st][2] = hmul2u(e4m3x2_u(wa >> 16), sa[b]), a[b][st][3] = hmul2u(e4m3x2_u(wb >> 16), sb[b]);
            }
            continue;
        }
        const uint4 u = reinterpret_cast<const uint4 *>(wstage + lt[b] * Cfg<WF>::tbytes + h * (Cfg<WF>::tbytes / 2))[lane];
        const uint32_t ww[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            if constexpr (WF == kFp4) e2m1x8_f16x2(ww[st], a[b][st]);
            else int4x8_f16x2(ww[st], a[b][st]);
            a[b][st][0] = hmul2u(a[b][st][0], sa[b]), a[b][st][1] = hmul2u(a[b][st][1], sb[b]);
            a[b][st][2] = hmul2u(a[b][st][2], sa[b]), a[b][st][3] = hmul2u(a[b][st][3], sb[b]);
        }
    }
}
// ... and its eight wgmmas (four steps x two row blocks) against the chunk's activation box
template <int NV>
__device__ __forceinline__ void mmas(float (&acc)[2][64], const uint32_t (&a)[2][4][4], uint32_t xbox, bool first) {
    const uint64_t d0 = make_desc(xbox);  // a k16 step is 32 bytes on: +2 in the address field
    wgmma_fence();
#pragma unroll
    for (int st = 0; st < 4; ++st) {
#pragma unroll
        for (int b = 0; b < 2; ++b) wgmma_rs<NV>(acc[b], a[b][st], d0 + 2 * st, !(first && st == 0));
    }
    wgmma_commit();
}

// Consumer warpgroup c's half of the epilogue staging (gate/up's GLU chunk, down's bf16 rows).
__device__ __forceinline__ uint8_t *cs_os(uint8_t *os, int c) { return os + c * (kOutBytes / 2); }

// One tile for consumer warpgroup c: the mainloop over its K stages at the tile's width (one copy per
// width, chosen once a tile), then the epilogue over that width (rows past m are not written). it: the
// stages consumed so far (all tiles).
template <int WF, bool VAR>
__device__ __forceinline__ void consume(const Params &p, const uint8_t *xs, const uint8_t *ws, uint8_t *os, uint32_t full0,
                                        uint32_t empty0, int c, int tid, int &it, int r, int row0, int m, const void *sc,
                                        float fac, int nkg) {
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int lt[2] = {c * 8 + warp, c * 8 + 4 + warp};  // the warp's 16-row tile in each 64-row block
    float acc[2][64];
    uint32_t a0[2][4][4], a1[2][4][4];  // the two half stages' fragments: one is converted while the other's wgmmas run
    // INT4G: rows 2g, 2g + 1's fp32 scales of each stage; FP4G: the lane's scale word of each stage
    // (K bytes a 16-row tile, 128 a stage: rows A, B of chunk 0, then of chunk 1)
    const float *wscale = static_cast<const float *>(sc);
    const float *srow0 = wscale + r * kTM + lt[0] * 16 + 2 * g, *srow1 = wscale + r * kTM + lt[1] * 16 + 2 * g;
    const uint32_t *sw0 = reinterpret_cast<const uint32_t *>(static_cast<const uint8_t *>(sc) +
                                                             static_cast<int64_t>(r * (kTM / 16) + lt[0]) * p.K) + lane;
    const uint32_t *sw1 = reinterpret_cast<const uint32_t *>(static_cast<const uint8_t *>(sc) +
                                                             static_cast<int64_t>(r * (kTM / 16) + lt[1]) * p.K) + lane;
    int prev = -1;  // the stage whose second half may still run
    // FP4G / FP8F: each stage's scale words loaded a stage ahead (read as the stage starts, they were the
    // kernel's main stall at ~1700 tokens: ncu long scoreboard, the conversions waiting on them)
    uint32_t pw0 = 0, pw1 = 0;
    if constexpr (WF != kInt4) pw0 = __ldg(sw0), pw1 = __ldg(sw1);
    const int nv = tile_width<VAR>(m);
    auto mainloop = [&](auto width) {
    constexpr int NV = decltype(width)::value;
    for (int kg = 0; kg < nkg; ++kg, ++it) {
        const int s = it % Cfg<WF>::stages;
        const uint32_t ph = (it / Cfg<WF>::stages) & 1;
        __half2 sa0[2], sb0[2], sa1[2], sb1[2];  // the half stages' scales: rows A (2g), B (2g + 1) of each block
        if constexpr (WF != kInt4) {  // (FP4G, FP8F)
            const uint32_t w0 = pw0, w1 = pw1;
            if (kg + 1 < nkg) pw0 = __ldg(sw0 + (kg + 1) * 32), pw1 = __ldg(sw1 + (kg + 1) * 32);
            sa0[0] = e4m3_h2(w0), sb0[0] = e4m3_h2(w0 >> 8), sa1[0] = e4m3_h2(w0 >> 16), sb1[0] = e4m3_h2(w0 >> 24);
            sa0[1] = e4m3_h2(w1), sb0[1] = e4m3_h2(w1 >> 8), sa1[1] = e4m3_h2(w1 >> 16), sb1[1] = e4m3_h2(w1 >> 24);
        } else {
            const int64_t so = static_cast<int64_t>(kg) * p.N;
            const float2 sc0 = __ldg(reinterpret_cast<const float2 *>(srow0 + so));
            const float2 sc1 = __ldg(reinterpret_cast<const float2 *>(srow1 + so));
            sa0[0] = sa1[0] = __float2half2_rn(sc0.x), sa0[1] = sa1[1] = __float2half2_rn(sc1.x);
            sb0[0] = sb1[0] = __float2half2_rn(sc0.y), sb0[1] = sb1[1] = __float2half2_rn(sc1.y);
        }
        mbar_wait(full0 + 8 * s, ph);
        const uint8_t *wstage = ws + s * Cfg<WF>::wbytes;
        const uint32_t xa = smem_u32(xs + s * kXBytes);
        frags<WF>(wstage, lt, lane, 0, sa0, sb0, a0);  // a0 is free: the last wait retired its wgmmas
        mmas<NV>(acc, a0, xa, kg == 0);
        if (prev >= 0) {  // the previous stage's second half has retired: a1 and that stage are free
            asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
            fence_frag(a1);
            mbar_arrive_if(empty0 + 8 * prev, tid == 0);
        }
        frags<WF>(wstage, lt, lane, 1, sa1, sb1, a1);
        mmas<NV>(acc, a1, xa + kXBytes / 2, false);
        asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");  // this stage's first half
        fence_frag(a0);
        prev = s;
    }
    };
    if constexpr (VAR) {
        if (nv == 128) mainloop(std::integral_constant<int, 128>{});
        else if (nv == 96) mainloop(std::integral_constant<int, 96>{});
        else if (nv == 64) mainloop(std::integral_constant<int, 64>{});
        else mainloop(std::integral_constant<int, 32>{});
    } else {
        mainloop(std::integral_constant<int, 128>{});
    }
    wgmma_wait0();
    fence_acc(acc[0]);
    fence_acc(acc[1]);
    fence_frag(a1);
    mbar_arrive_if(empty0 + 8 * prev, tid == 0);
    if (p.w1) {  // a warpgroup's 128 rows are 64 GLU outputs: one 64-column chunk of down's activations
        // Per 32 tokens: the sums (gate, up) staged as fp32 [token 32][position 64][2] in down's chunk order
        // (16-byte units XOR-swizzled by the token: two wavefronts a store, the minimum), then a rolled loop,
        // a warp a token row and a lane two positions: the GLU and 4 bytes out (a warp's row 128 contiguous
        // bytes). Unrolled over every sum (64 capped GLUs inline, ~35 KB of code fetched again each tile) the
        // epilogue stalled on instruction fetch (ncu: no_instructions 49%) and took the gate/up kernel to
        // 2.4x its SiLU time.
        float *raw = reinterpret_cast<float *>(cs_os(os, c));
        const int ld = p.N / 2;  // inter
        __half *dst = static_cast<__half *>(p.out) + static_cast<int64_t>(row0) * ld + r * (kTM / 2) + c * 64;
        const int pos0 = chunk_pos((0 * 4 + warp) * 8 + g), pos1 = chunk_pos((1 * 4 + warp) * 8 + g);
#pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            if (32 * ch >= nv) break;
            named_sync(1 + c, 128);  // the staging is free: the last chunk's (tile's) reads are done
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const int pos = b ? pos1 : pos0;
#pragma unroll
                for (int nn = 0; nn < 4; ++nn) {
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const int n = 4 * ch + nn, tl = 8 * nn + 2 * t + e;  // (tl >> 1) & 3 == t: the swizzle
                        *reinterpret_cast<::float2 *>(raw + tl * 128 + (((pos >> 1) ^ t) << 2) + ((pos & 1) << 1)) =
                            make_float2(acc[b][4 * n + e], acc[b][4 * n + 2 + e]);
                    }
                }
            }
            named_sync(1 + c, 128);
#pragma unroll 1
            for (int i = 0; i < 8; ++i) {
                const int tl = 4 * i + warp, tok = 32 * ch + tl;
                const ::float4 v = *reinterpret_cast<const ::float4 *>(raw + tl * 128 + ((lane ^ ((tl >> 1) & 3)) << 2));
                float g0 = v.x, u0 = v.y, g1 = v.z, u1 = v.w;
                if constexpr (WF != kInt4) g0 *= fac, u0 *= fac, g1 *= fac, u1 *= fac;
                const float r0 = p.silu ? g0 * sigm(g0) * u0 : glu_cap(g0, u0, p.b1, p.b2, p.ib1, p.ib2);
                const float r1 = p.silu ? g1 * sigm(g1) * u1 : glu_cap(g1, u1, p.b1, p.b2, p.ib1, p.ib2);
                if (tok < m) *reinterpret_cast<__half2 *>(dst + static_cast<int64_t>(tok) * ld + 2 * lane) = __floats2half2_rn(r0, r1);
            }
        }
    } else if (p.out32) {  // down as fp32 rows: as below, [32 tokens][128] floats a part (the staging's 16 KB)
        ::float2 *o = reinterpret_cast<::float2 *>(cs_os(os, c));
        constexpr int TH = 32, H = 128 / TH;
#pragma unroll
        for (int h = 0; h < H; ++h) {
            if (TH * h >= nv) break;
            named_sync(1 + c, 128);
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const int wd = (b * 4 + warp) * 8 + g;  // the lane's column pair within the 128
#pragma unroll
                for (int n = 0; n < TH / 8; ++n) {
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const int tl = 8 * n + 2 * t + e, nn = h * (TH / 8) + n;
                        float lo = acc[b][4 * nn + e], hi = acc[b][4 * nn + 2 + e];
                        if constexpr (WF != kInt4) lo *= fac, hi *= fac;
                        // a row: 32 chunks of 16 bytes (two column pairs each), XOR-swizzled by the token
                        o[tl * 64 + ((((wd >> 1) ^ tl) & 31) << 1) + (wd & 1)] = make_float2(lo, hi);
                    }
                }
            }
            named_sync(1 + c, 128);
            const int rows = min(TH, m - h * TH);
            float *dst = static_cast<float *>(p.out) + static_cast<int64_t>(row0 + h * TH) * p.N + r * kTM + c * 128;
            for (int i = tid; i < rows * 32; i += 128) {
                const int row = i >> 5, part = i & 31;
                *reinterpret_cast<uint4 *>(dst + static_cast<int64_t>(row) * p.N + part * 4) =
                    reinterpret_cast<const uint4 *>(o)[row * 32 + ((part ^ row) & 31)];
            }
        }
    } else {  // down: the warpgroup's 128 output columns staged as bf16 [64 tokens][128] (a half of
              // the tile at a time; 16-byte chunks XOR-swizzled by the token against bank conflicts),
              // then copied out a 16-byte store per lane: compile-time staging offsets in place of a
              // 64-bit address and a predicate per 4-byte global store (ncu: down's largest line)
        uint32_t *o = reinterpret_cast<uint32_t *>(cs_os(os, c));
        constexpr int TH = 64, H = 128 / TH;  // tokens per half, halves
#pragma unroll
        for (int h = 0; h < H; ++h) {
            if (TH * h >= nv) break;
            named_sync(1 + c, 128);  // the staging is free: the warpgroup is past the last copy-out
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const int wd = (b * 4 + warp) * 8 + g;  // the lane's column pair within the 128
#pragma unroll
                for (int n = 0; n < TH / 8; ++n) {
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const int tl = 8 * n + 2 * t + e, nn = h * (TH / 8) + n;  // token in the half, sums
                        float lo = acc[b][4 * nn + e], hi = acc[b][4 * nn + 2 + e];
                        if constexpr (WF != kInt4) lo *= fac, hi *= fac;
                        const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
                        o[tl * 64 + ((((wd >> 2) ^ tl) & 15) << 2) + (wd & 3)] = *reinterpret_cast<const uint32_t *>(&v);
                    }
                }
            }
            named_sync(1 + c, 128);
            const int rows = min(TH, m - h * TH);
            __nv_bfloat16 *dst =
                static_cast<__nv_bfloat16 *>(p.out) + static_cast<int64_t>(row0 + h * TH) * p.N + r * kTM + c * 128;
            for (int i = tid; i < rows * 16; i += 128) {  // a row: 16 chunks of 16 bytes
                const int row = i >> 4, part = i & 15;
                *reinterpret_cast<uint4 *>(dst + static_cast<int64_t>(row) * p.N + part * 8) =
                    reinterpret_cast<const uint4 *>(o)[row * 16 + ((part ^ row) & 15)];
            }
        }
    }
}

// What the producer tells the consumers about the tile whose first stage sits in a ring slot
// (r < 0: no more tiles). Resolving it themselves cost each tile a chain of four or five dependent
// global loads (pass -> group -> expert -> weight -> scales: ncu's long-scoreboard stalls at the
// down kernel's tile starts, ~5% of it); the producer resolves it anyway, ahead of time.
struct TileInfo {
    int r, row0, m;
    const void *sc;  // INT4G: Weight::scale; FP4G: the matrix's scales
    float fac;       // FP4G: 2^14 times the matrix's factor
};

// Every tile of the call, each at its pass's width (tile_width); the activation boxes are 128 rows
// whatever the width (a narrower tile's wgmmas read their first rows). xmap: the activations' tensor
// map with boxes of 128 rows.
template <int WF, bool VAR>
__global__ void __launch_bounds__(kThreads, 1) gemm_kernel(const __grid_constant__ CUtensorMap xmap, const Params p) {
#if SK_I4G
    extern __shared__ uint8_t smem_raw[];
    uint8_t *smem = reinterpret_cast<uint8_t *>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t{1023});
    uint8_t *xs = smem;                    // [stage][box 2][128 rows][128 bytes], swizzled
    uint8_t *ws = xs + Cfg<WF>::stages * kXBytes;  // [stage][tile 16][chunk 2][lane 32][16 bytes (FP8F: 32)]
    uint8_t *os = ws + Cfg<WF>::stages * Cfg<WF>::wbytes;  // gate/up's staging: [warpgroup 2][token 128][64]
    uint64_t *bars = reinterpret_cast<uint64_t *>(os + kOutBytes);
    volatile TileInfo *tinfo = reinterpret_cast<volatile TileInfo *>(bars + 2 * Cfg<WF>::stages);  // [stage]
    const uint32_t full0 = smem_u32(bars), empty0 = smem_u32(bars + Cfg<WF>::stages);
    if (threadIdx.x == 0) {
        for (int s = 0; s < Cfg<WF>::stages; ++s) {
            mbar_init(full0 + 8 * s, 1);   // the producer's expect_tx (or its end-of-tiles arrive)
            mbar_init(empty0 + 8 * s, 2);  // one arrive per consumer warpgroup
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    const int R = p.N / kTM, nkg = p.K / kKG, total = p.meta[1] * R;
    const int wg = threadIdx.x >> 7, tid = threadIdx.x & 127;
    // the tile's pass, its first row and tokens
    auto pass_of = [&](int tile, int &r, int &u, int &row0, int &m) {
        const int q = tile / R;
        r = tile - q * R, u = p.pass_u[q], row0 = p.pass_b[q], m = min(kTN, p.start[u + 1] - row0);
    };
    if (wg == 0) {
        // (VAR: 24 / 240, ~1-2% faster than 40 / 232 for its several mainloops; the one-width kernel as it was)
        if constexpr (VAR) asm volatile("setmaxnreg.dec.sync.aligned.u32 24;");
        else asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
        if (tid != 0) return;
        asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(&xmap)) : "memory");
        const int64_t tb = static_cast<int64_t>(p.K) * Cfg<WF>::tmul;  // bytes of a 16-row tile
        int it = 0;
        for (int tile = blockIdx.x; tile < total; tile += gridDim.x) {
            int r, u, row0, m;
            pass_of(tile, r, u, row0, m);
            const Weight &w = p.w1 ? p.table[p.exps[u]].w1 : p.table[p.exps[u]].w2;
            const uint8_t *wt = static_cast<const uint8_t *>(w.data) + static_cast<int64_t>(r) * (kTM / 16) * tb;
            for (int kg = 0; kg < nkg; ++kg, ++it) {
                const int s = it % Cfg<WF>::stages;
                const uint32_t ph = (it / Cfg<WF>::stages) & 1, full = full0 + 8 * s;
                mbar_wait(empty0 + 8 * s, ph ^ 1);
                if (kg == 0) {  // the tile's first stage carries its description (released by the arrive below)
                    tinfo[s].r = r, tinfo[s].row0 = row0, tinfo[s].m = m;
                    if constexpr (WF == kFp4) {
                        const uint8_t *base = static_cast<const uint8_t *>(w.data);
                        const int64_t codes = static_cast<int64_t>(p.N) * p.K / 2;
                        tinfo[s].sc = base + codes;
                        tinfo[s].fac = 16384.0f * __ldg(reinterpret_cast<const float *>(base + codes + codes / 8));
                    } else if constexpr (WF == kFp8) {  // (the scales and factor after the values, FP4G's way)
                        const uint8_t *base = static_cast<const uint8_t *>(w.data);
                        const int64_t vals = static_cast<int64_t>(p.N) * p.K;
                        tinfo[s].sc = base + vals;
                        tinfo[s].fac = __ldg(reinterpret_cast<const float *>(base + vals + vals / 16));
                    } else {
                        tinfo[s].sc = w.scale, tinfo[s].fac = 1.0f;
                    }
                }
                mbar_expect_tx(full, kTN * kKG * 2 + Cfg<WF>::wbytes);
                const uint32_t xd = smem_u32(xs + s * kXBytes), wd = smem_u32(ws + s * Cfg<WF>::wbytes);
                tma_load_2d(xd, &xmap, full, kg * kKG, row0);
                tma_load_2d(xd + kXBytes / 2, &xmap, full, kg * kKG + 64, row0);
                constexpr int TB = Cfg<WF>::tbytes;  // a tile's bytes of the stage
                for (int i = 0; i < kTM / 16; ++i) bulk_load(wd + i * TB, wt + i * tb + kg * TB, TB, full);
            }
        }
        // the end: the next slot carries r = -1, its phase completed by a plain arrive
        const int s = it % Cfg<WF>::stages;
        mbar_wait(empty0 + 8 * s, ((it / Cfg<WF>::stages) & 1) ^ 1);
        tinfo[s].r = -1;
        mbar_arrive(full0 + 8 * s);
        return;
    }
    if constexpr (VAR) asm volatile("setmaxnreg.inc.sync.aligned.u32 240;");
    else asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
    const int c = wg - 1;
    int it = 0;
    for (;;) {  // the producer's tiles in its order: wait for each one's first stage, read what it is
        const int s = it % Cfg<WF>::stages;
        mbar_wait(full0 + 8 * s, (it / Cfg<WF>::stages) & 1);
        const int r = tinfo[s].r;
        if (r < 0) break;
        consume<WF, VAR>(p, xs, ws, os, full0, empty0, c, tid, it, r, tinfo[s].row0, tinfo[s].m,
                        const_cast<const void *>(tinfo[s].sc), tinfo[s].fac, nkg);
    }
#endif
}

// Two columns of x as an f16x2 register, rounded as cuda_backend.cu's f16x2 (clamped to +-65504,
// nearest even: the decode tiles' x): from fp16 (copied) or bf16 rows.
__device__ __forceinline__ uint32_t f16x2_of(float lo, float hi) {
    const __half2 v = __floats2half2_rn(fminf(fmaxf(lo, -65504.0f), 65504.0f), fminf(fmaxf(hi, -65504.0f), 65504.0f));
    return *reinterpret_cast<const uint32_t *>(&v);
}
__device__ __forceinline__ uint32_t pair_f16(const __half *p) { return *reinterpret_cast<const uint32_t *>(p); }
__device__ __forceinline__ uint32_t pair_f16(const uint16_t *p) {
    const uint32_t u = *reinterpret_cast<const uint32_t *>(p);
    return f16x2_of(__uint_as_float(u << 16), __uint_as_float(u & 0xFFFF0000u));
}
__device__ __forceinline__ uint32_t pair_f16(const float *p) {
    const ::float2 v = *reinterpret_cast<const ::float2 *>(p);
    return f16x2_of(v.x, v.y);
}

// A block per pair-list row (rows past the routed ones return): x's row of the pair's token as
// fp16, each 64-column chunk in chunk_pos order; a thread per 4-byte output unit.
template <typename XT>
__global__ void gather_kernel(__half *xs, const XT *__restrict__ x, const int32_t *meta, const int32_t *start,
                              const int32_t *plist, int k, int width) {
    const int i = blockIdx.x;
    if (i >= start[meta[0]]) return;
    const XT *src = x + static_cast<int64_t>(plist[i] / k) * width;
    uint32_t *dst = reinterpret_cast<uint32_t *>(xs + static_cast<int64_t>(i) * width);
    for (int v = threadIdx.x; v < width / 2; v += blockDim.x) {
        // output unit v = 32 c + 8 s + t + 4 h holds columns 2 (8 t + 2 s + h) .. + 1 of chunk c
        const int pp = v & 7, s = (v >> 3) & 3, t = pp & 3, h = pp >> 2;
        dst[v] = pair_f16(src + 2 * ((v & ~31) + 8 * t + 2 * s + h));
    }
}

__global__ void probe_kernel(int *out) {
    *out = SK_I4G;
}

// ---------------------------------------------------------------- host
void check(cudaError_t e, const char *what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("int4_gemm: ") + what + ": " + cudaGetErrorString(e));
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

// fp16 [rows][cols] (cols contiguous), boxes of 64 columns x box_rows rows, 128-byte swizzle; rows
// past the tensor read as zeros. Cached per (pointer, shape, box): the buffers live across calls.
CUtensorMap act_map(const __half *ptr, int64_t rows, int64_t cols, int box_rows) {
    struct Entry {
        const void *ptr;
        int64_t rows, cols;
        int box_rows;
        CUtensorMap map;
    };
    static std::mutex mu;
    static std::vector<Entry> cache;
    std::lock_guard<std::mutex> lock(mu);
    for (const Entry &e : cache)
        if (e.ptr == ptr && e.rows == rows && e.cols == cols && e.box_rows == box_rows) return e.map;
    CUtensorMap m;
    const cuuint64_t dims[2] = {static_cast<cuuint64_t>(cols), static_cast<cuuint64_t>(rows)};
    const cuuint64_t strides[1] = {static_cast<cuuint64_t>(cols) * 2};
    const cuuint32_t box[2] = {64, static_cast<cuuint32_t>(box_rows)}, estride[2] = {1, 1};
    const CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, const_cast<__half *>(ptr), dims, strides, box,
                                   estride, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                   CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) throw std::runtime_error("int4_gemm: cuTensorMapEncodeTiled failed (" + std::to_string(r) + ")");
    if (cache.size() >= 64) cache.clear();
    cache.push_back(Entry{ptr, rows, cols, box_rows, m});
    return m;
}

int sm_count() {
    static const int n = [] {
        int dev = 0, v = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev);
        return v > 0 ? v : 132;
    }();
    return n;
}

template <int WF>
void run(const __half *act, int64_t rows, const Lists &L, const Backend::ExpertW *table, bool w1, int64_t N, int64_t K,
         void *out, bool silu, float b1, float b2, bool out32, cudaStream_t s) {
    static const bool attr = [] {
        for (const void *k : {(const void *)gemm_kernel<WF, false>, (const void *)gemm_kernel<WF, true>})
            check(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(Cfg<WF>::smem)),
                  "smem attribute");
        return true;
    }();
    (void)attr;
    Params p{L.meta, L.exps, L.start, L.pass_u, L.pass_b, table, w1 ? 1 : 0, static_cast<int>(N), static_cast<int>(K),
             out, silu ? 1 : 0, b1, b2, out32 ? 1 : 0};
    p.ib1 = b1 != 0.0f ? 1.0f / b1 : 0.0f, p.ib2 = b2 != 0.0f ? 1.0f / b2 : 0.0f;
    const int64_t tiles = static_cast<int64_t>(L.maxp) * (N / kTM);
    const unsigned grid = static_cast<unsigned>(std::min<int64_t>(tiles, sm_count()));
    if (grid == 0) return;
    // one launch; calls of up to FULMEN_I4G_VAR_PAIRS (10240: ~1280 tokens) pairs at each pass's width
    // (kbench at Inkling 2's shapes: 384 tokens -26%, 512 -18%, 1024 -5%, 1700 +2%), larger ones at 128
    static const int64_t var_pairs = [] {
        const char *e = std::getenv("FULMEN_I4G_VAR_PAIRS");
        return e && *e ? std::atoll(e) : int64_t(10240);
    }();
    if (static_cast<int64_t>(L.pairs) <= var_pairs)
        gemm_kernel<WF, true><<<grid, kThreads, Cfg<WF>::smem, s>>>(act_map(act, rows, K, 128), p);
    else
        gemm_kernel<WF, false><<<grid, kThreads, Cfg<WF>::smem, s>>>(act_map(act, rows, K, 128), p);
    check(cudaGetLastError(), w1 ? "gate/up" : "down");
}
void run_fmt(WFmt fmt, const __half *act, int64_t rows, const Lists &L, const Backend::ExpertW *table, bool w1, int64_t N,
             int64_t K, void *out, bool silu, float b1, float b2, bool out32, cudaStream_t s) {
    if (fmt == WFmt::FP4G) run<kFp4>(act, rows, L, table, w1, N, K, out, silu, b1, b2, out32, s);
    else if (fmt == WFmt::FP8F) run<kFp8>(act, rows, L, table, w1, N, K, out, silu, b1, b2, out32, s);
    else run<kInt4>(act, rows, L, table, w1, N, K, out, silu, b1, b2, out32, s);
}

}  // namespace

bool available() {
    static const bool ok = [] {
        int dev = 0, major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess)
            return false;
        if (major != 9 || !encode_fn()) return false;
        int *d = nullptr, h = 0;
        if (cudaMalloc(&d, sizeof(int)) != cudaSuccess) return false;
        probe_kernel<<<1, 1>>>(d);
        const bool ran = cudaMemcpy(&h, d, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess;
        cudaFree(d);
        return ran && h == 1;
    }();
    return ok;
}

bool shape_ok(int64_t width, int64_t inter) {
    return width % kKG == 0 && inter % kKG == 0 && (2 * inter) % kTM == 0 && width % kTM == 0;
}

void gather(__half *xs, const void *x, XType xt, const Lists &L, int k, int64_t width, int64_t pairs, cudaStream_t s) {
    if (pairs <= 0) return;
    const unsigned g = static_cast<unsigned>(pairs);
    const int w = static_cast<int>(width);
    if (xt == XType::F16) gather_kernel<<<g, 128, 0, s>>>(xs, static_cast<const __half *>(x), L.meta, L.start, L.plist, k, w);
    else if (xt == XType::F32) gather_kernel<<<g, 128, 0, s>>>(xs, static_cast<const float *>(x), L.meta, L.start, L.plist, k, w);
    else gather_kernel<<<g, 128, 0, s>>>(xs, static_cast<const uint16_t *>(x), L.meta, L.start, L.plist, k, w);
    check(cudaGetLastError(), "gather");
}

void gate_up(__half *s16, const __half *xs, int64_t rows, const Lists &L, const Backend::ExpertW *table, int64_t width,
             int64_t inter, bool silu, float b1, float b2, cudaStream_t s, WFmt fmt) {
    run_fmt(fmt, xs, rows, L, table, true, 2 * inter, width, s16, silu, b1, b2, false, s);
}

void down(void *dn, const __half *s16, int64_t rows, const Lists &L, const Backend::ExpertW *table, int64_t width,
          int64_t inter, cudaStream_t s, WFmt fmt, bool out32) {
    run_fmt(fmt, s16, rows, L, table, false, width, inter, dn, true, 0.0f, 0.0f, out32, s);
}

}  // namespace fulmen::int4_gemm
