// SPDX-License-Identifier: Apache-2.0
// kv4_attn.h - decode attention over the int4 KV cache (kv_int4.h) on Hopper's wgmma, after Zhang, "Fast
// 4-bit KV-cache decoding on Hopper GPUs" (arXiv 2611.30027): a producer warp streams 256-position stages
// of the cache's page blocks into shared memory with bulk copies; two compute warpgroups each take half of
// every stage, decode the keys and values in registers and feed them to wgmma as the A operand with the
// operands swapped (S^T = K q^T, O^T = V^T P^T). The query heads of up to several rows of one sequence are
// wgmma's N dimension, so a step's draft checks read the cache once, not once per row pair. See
// kv4_attn.cu.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace fulmen::kv4wg {

// Built for sm_90a and running on it (FULMEN_KV4_WG=0: off).
bool available();

struct Params {
    float *out;                // [row][Hq][128]
    float *part;               // the splits' partials [row][Hq][zs][130] (zs > 1)
    unsigned *cnt;             // split counters [row][Hkv], zero between calls (zs > 1)
    const float *q;            // [row][Hq][128] (normed, RoPE'd)
    const uint8_t *kc, *vc;    // the layer's K and V pools (kv_int4.h)
    int64_t ring_off;          // kv4_ring_offset of the pools
    const int32_t *tok_slot, *tok_pos, *pt;
    int64_t max_pages;
    int row0, rows;            // the rows [row0, row0 + rows)
    int Hq, Hkv;
    float scale_log2;          // softmax scale times log2(e)
    int zs;                    // splits at most (grid z)
    int cols;                  // the kernel's N (cols_for)
    bool pdl;                  // launched as a programmatic dependent
};

// N for blocks of up to `rows` rows of a sequence with G query heads each: 8, 16, 32 or 72 (a block takes
// N / G rows; longer runs take several blocks). 0: G > 72.
int cols_for(int G, int rows);
// Blocks per SM the kernel runs at (for the split policy).
int blocks_per_sm(int cols);
// Launches the kernel; false: nothing launched (not available, or a shape it does not take).
bool run(const Params &p, cudaStream_t s);

}  // namespace fulmen::kv4wg
