// SPDX-License-Identifier: Apache-2.0
// kv8_attn.h - decode attention over the plain e4m3 KV cache (DType::FP8E4M3, FlashAttention-3's pages:
// [page][16][Hkv][128], every value at scale 1) on Hopper's wgmma, kv4_attn.cu's structure: a producer
// warp streams stages of the cache's pages into shared memory (a TMA box of 16 rows x 128 bytes a page,
// 128-byte swizzle), two compute warpgroups each take half of every stage and feed the keys and values to
// wgmma as its register (A) operand with the operands swapped (S^T = K q^T, O^T = V^T P^T), widened from
// e4m3 to fp16 in registers (one cvt a pair, exact). Q and P stay fp16: FlashAttention-3's fp8 kernel takes
// all three operands in e4m3, so its accurate form (HiLo) splits Q and P in two and runs four GEMMs a tile;
// this one runs two at fp16's precision. The query heads of the block's rows are wgmma's N. See
// kv8_attn.cu.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace fulmen::kv8wg {

// Built for sm_90a and running on it (FULMEN_KV8_WG=0: off).
bool available();

struct Params {
    uint16_t *out;             // bf16 [row][Hq][128]
    float *part;               // the splits' partials [row][Hq][zs][130] (zs > 1)
    unsigned *cnt;             // split counters [row][Hkv], zero between calls (zs > 1)
    const float *q;            // [row][Hq][128] (normed, RoPE'd), read when q16 is null
    const uint16_t *q16;       // its bf16 rows, else null
    const int32_t *tok_slot, *tok_pos, *pt;
    int64_t max_pages;
    int row0, rows;            // the rows [row0, row0 + rows)
    int Hq, Hkv;
    float scale_log2;          // softmax scale times log2(e)
    int zs;                    // splits at most (grid z)
    int cols;                  // the kernel's N (cols_for)
    bool pdl;                  // launched as a programmatic dependent
};

// N for blocks of up to `rows` rows of a sequence with G query heads each: 8 or 16 (a block takes N / G
// rows; longer runs take several blocks). 0: G > 16.
int cols_for(int G, int rows);
// Blocks per SM the kernel runs at, and the positions of its stages (for the split policy).
int blocks_per_sm(int cols);
int stage_keys(int cols);
// Launches the kernel over the layer's pools kc / vc (n_pages pages of 16 positions, head_dim 128);
// false: nothing launched (not available, or a shape it does not take).
bool run(const Params &p, const void *kc, const void *vc, int64_t n_pages, cudaStream_t s);

}  // namespace fulmen::kv8wg
