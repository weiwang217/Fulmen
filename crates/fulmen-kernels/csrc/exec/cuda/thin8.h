// SPDX-License-Identifier: Apache-2.0
// thin8.h - dense products of a few rows (decode steps of 17 to 32) on int8 weights with a scale per row,
// on Hopper's wgmma: the weights as the A operand converted from int8 in registers, x (fp16 rows) as B by
// TMA, fp32 sums times the row scale. Several products (each its own x, weights and output) in one launch,
// a block to 128 rows of one of them over all of K. See thin8.cu.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace fulmen::thin8 {

constexpr int kMaxJobs = 8, kMaxX = 4, kMaxRows = 32;

// Built for sm_90a and the driver exports cuTensorMapEncodeTiled.
bool available();

// The kernel's copy of int8 codes [n][K] (row-major, K % 128 == 0): rows padded to 128 (zero codes).
size_t i8f_bytes(int64_t n, int64_t K);
void make_i8f(void *dst, const int8_t *codes, int64_t n, int64_t K, cudaStream_t s);
// int8 codes and a scale per row (the row's largest magnitude is 127, as the executor's quant8) of a
// bf16 matrix [n][K]
void quant_rows(int8_t *codes, float *scales, const uint16_t *bf16, int64_t n, int64_t K, cudaStream_t s);

struct Job {
    const void *w;     // make_i8f's copy
    const float *sc;   // [n]
    const __half *x;   // [M][K]
    float *y;          // [M][n]
    int n, K;
};
// y_j = (x_j W_j^T) * sc_j for nj <= kMaxJobs products of M <= kMaxRows rows, at most kMaxX distinct x;
// pdl: launched as a programmatic dependent (the weights stream in before the kernel before is done).
// False: not run (nothing launched).
bool run(const Job *jobs, int nj, int M, bool pdl, cudaStream_t s);

}  // namespace fulmen::thin8
