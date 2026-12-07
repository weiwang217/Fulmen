// SPDX-License-Identifier: Apache-2.0
// ink2_kernels.inc - Inkling 2's step as data-parallel kernels, one source for every device.
//
// A kernel is a function of (its parameters P, its buffers, the thread's place in a grid); every
// thread writes its own outputs. The text is Metal's shading language where that is also C++:
// metal/ink2_metal.mm compiles it as is, ink2_kernels_cxx.h compiles it as C++ for CUDA
// (cuda/ink2_cuda.cu) and for the host (ink2_emu.cpp, the tests' device), giving float4 and the
// other names their meaning. The includer defines:
//   KERNEL, FN        a kernel, a helper function
//   BUF(n), TPG       a kernel parameter's buffer index, its thread position (attributes in MSL)
//   TABLE, constant, DEVICE   a constant table, MSL's address spaces (DEVICE: MSL's device)
//   TT                the rows of activations a thread of a tiled kernel takes
//   ACT / ACT4, KV / KV4   the type of activations and of the cache pools' elements (half or float)
// What the kernels compute, and why they are cut the way they are: metal/ink2_metal.mm.

// TT (rows of activations a thread takes), ACT / ACT4 (activations: half or float) and KV / KV4 (the
// cache pools' element: half or float) are given at compile time
struct P { uint a[16]; float f[4]; };

#define W2F(a, b) as_type<float4>(uint4((a) << 16, (a) & 0xFFFF0000u, (b) << 16, (b) & 0xFFFF0000u))
FN float hsum(float4 v) { return v.x + v.y + v.z + v.w; }
FN float bf(ushort u) { return as_type<float>(uint(u) << 16); }
FN float sigm(float x) { return 1.0f / (1.0f + exp(-x)); }
FN float4 sigm4(float4 x) { return 1.0f / (1.0f + exp(-x)); }

// the row of a (slot, position, kv head) in a pool [page][kv head][position in page]
FN uint kvrow(DEVICE const int *pt, uint slot, uint pos, uint kh, uint Hk, uint page, uint maxp) {
    return (uint(pt[slot * maxp + pos / page]) * Hk + kh) * page + pos % page;
}

// ---- dense matrices -------------------------------------------------------------------------
// y[s + t][n] = W[n] . x[s + t]: thread (n, tile). a: K, ldy, N; f0: softcap (0: none). The
// products in the activations' type (half: 11 bits each, against bf16's 8), the sums in float.
KERNEL void gemm(constant P &p BUF(0), DEVICE const uint *w BUF(1), DEVICE const ACT4 *x BUF(2),
                 DEVICE float *y BUF(3), uint2 gid TPG) {
    const uint K4 = p.a[0] / 4, ldy = p.a[1], N = p.a[2], s = gid.y * TT, wo = gid.x * (p.a[0] / 2);
    float acc[TT];
    for (uint t = 0; t < TT; ++t) acc[t] = 0.0f;
    for (uint i = 0; i < K4; ++i) {
        const uint a = w[wo + 2 * i], b = w[wo + 2 * i + 1];
        const ACT4 wv = ACT4(W2F(a, b));
        const uint xo = s * K4 + i;
        for (uint t = 0; t < TT; ++t) {
            const float4 pr = float4(wv * x[xo + t * K4]);
            acc[t] += (pr.x + pr.y) + (pr.z + pr.w);
        }
    }
    const uint m = min(uint(TT), N - s);
    const float cap = p.f[0];
    for (uint t = 0; t < m; ++t) y[(s + t) * ldy + gid.x] = cap > 0.0f ? tanh(acc[t] / cap) * cap : acc[t];
}

// A few tiles of activations: a thread walks ~12 ns an element, and a few tiles leave the GPU a
// thread or so a matrix row, so the row is cut into chunks of 256 columns (thread (n, chunk, tile)
// -> part[tile][n][chunk][t]) and gsumt adds them up. a: K, nc, -, rows
KERNEL void gemmc(constant P &p BUF(0), DEVICE const uint *w BUF(1), DEVICE const ACT4 *x BUF(2),
                  DEVICE float *part BUF(3), uint3 gid TPG) {
    const uint K4 = p.a[0] / 4, c0 = gid.y * 64, c1 = min(K4, c0 + 64), wo = gid.x * (p.a[0] / 2), xb = gid.z * TT * K4;
    float acc[TT];
    for (uint t = 0; t < TT; ++t) acc[t] = 0.0f;
    for (uint i = c0; i < c1; ++i) {
        const uint a = w[wo + 2 * i], b = w[wo + 2 * i + 1];
        const ACT4 wv = ACT4(W2F(a, b));
        for (uint t = 0; t < TT; ++t) {
            const float4 pr = float4(wv * x[xb + i + t * K4]);
            acc[t] += (pr.x + pr.y) + (pr.z + pr.w);
        }
    }
    const uint o = ((gid.z * p.a[3] + gid.x) * p.a[1] + gid.y) * TT;
    for (uint t = 0; t < TT; ++t) part[o + t] = acc[t];
}
// The same two with W as int8 and a scale per matrix row (W[n][k] = sc[n] * w[n][k]): half the
// bytes of bf16 to read. The codes are exact in half.
KERNEL void gemm8(constant P &p BUF(0), DEVICE const uint *w BUF(1), DEVICE const ACT4 *x BUF(2),
                  DEVICE float *y BUF(3), DEVICE const float *sc BUF(4), uint2 gid TPG) {
    const uint K4 = p.a[0] / 4, ldy = p.a[1], N = p.a[2], s = gid.y * TT, wo = gid.x * K4;
    float acc[TT];
    for (uint t = 0; t < TT; ++t) acc[t] = 0.0f;
    for (uint i = 0; i < K4; ++i) {
        const ACT4 wv = ACT4(as_type<char4>(w[wo + i]));
        const uint xo = s * K4 + i;
        for (uint t = 0; t < TT; ++t) {
            const float4 pr = float4(wv * x[xo + t * K4]);
            acc[t] += (pr.x + pr.y) + (pr.z + pr.w);
        }
    }
    const uint m = min(uint(TT), N - s);
    const float cap = p.f[0], f = sc[gid.x];
    for (uint t = 0; t < m; ++t) y[(s + t) * ldy + gid.x] = cap > 0.0f ? tanh(acc[t] * f / cap) * cap : acc[t] * f;
}
KERNEL void gemmc8(constant P &p BUF(0), DEVICE const uint *w BUF(1), DEVICE const ACT4 *x BUF(2),
                   DEVICE float *part BUF(3), DEVICE const float *sc BUF(4), uint3 gid TPG) {
    const uint K4 = p.a[0] / 4, c0 = gid.y * 64, c1 = min(K4, c0 + 64), wo = gid.x * K4, xb = gid.z * TT * K4;
    float acc[TT];
    for (uint t = 0; t < TT; ++t) acc[t] = 0.0f;
    for (uint i = c0; i < c1; ++i) {
        const ACT4 wv = ACT4(as_type<char4>(w[wo + i]));
        for (uint t = 0; t < TT; ++t) {
            const float4 pr = float4(wv * x[xb + i + t * K4]);
            acc[t] += (pr.x + pr.y) + (pr.z + pr.w);
        }
    }
    const uint o = ((gid.z * p.a[3] + gid.x) * p.a[1] + gid.y) * TT;
    const float f = sc[gid.x];
    for (uint t = 0; t < TT; ++t) part[o + t] = acc[t] * f;
}
// y[r][n] = the sum of row n's chunks for activation row r: thread (n, r). a[1]: nc, a[2]: ldy,
// a[3]: rows; f0: softcap
KERNEL void gsumt(constant P &p BUF(0), DEVICE const float *part BUF(1), DEVICE float *y BUF(2),
                  uint2 gid TPG) {
    const uint o = (((gid.y / TT) * p.a[3] + gid.x) * p.a[1]) * TT + gid.y % TT;
    float s = 0.0f;
    for (uint c = 0; c < p.a[1]; ++c) s += part[o + c * TT];
    y[gid.y * p.a[2] + gid.x] = p.f[0] > 0.0f ? tanh(s / p.f[0]) * p.f[0] : s;
}

// ---- norms ------------------------------------------------------------------------------------
// part[r][c] = the sum of squares of chunk c (256 wide) of x[r]: thread (c, r). a: W, nc
KERNEL void sspart(constant P &p BUF(0), DEVICE const float4 *x BUF(1), DEVICE float *part BUF(2),
                   uint2 gid TPG) {
    const uint W4 = p.a[0] / 4, c0 = gid.x * 64, c1 = min(W4, c0 + 64);
    float4 s = float4(0.0f);
    for (uint j = c0; j < c1; ++j) {
        const float4 v = x[gid.y * W4 + j];
        s += v * v;
    }
    part[gid.y * p.a[1] + gid.x] = hsum(s);
}

// y = x * rsqrt(mean(x^2) + eps) * w, as activations: thread (j / 4, r). a: W, nc; f0: eps
KERNEL void rms_act(constant P &p BUF(0), DEVICE const float4 *x BUF(1), DEVICE const float *part BUF(2),
                    DEVICE const float4 *w BUF(3), DEVICE ACT4 *y BUF(4), uint2 gid TPG) {
    const uint W4 = p.a[0] / 4, nc = p.a[1];
    float ss = 0.0f;
    for (uint c = 0; c < nc; ++c) ss += part[gid.y * nc + c];
    const float s = rsqrt(ss / float(p.a[0]) + p.f[0]);
    y[gid.y * W4 + gid.x] = ACT4(x[gid.y * W4 + gid.x] * s * w[gid.x]);
}

// ---- block attention residuals ----------------------------------------------------------------
#define PICK(i) ((i) == 0 ? s0 : (i) == 1 ? s1 : (i) == 2 ? s2 : (i) == 3 ? s3 : (i) == 4 ? s4 : s5)
// part[r * n + i][c] = {sum of squares, dot with each query} of chunk c of source i's row r:
// thread (c, r * n + i). a: H, n, nq, nc
KERNEL void ares_part(constant P &p BUF(0), DEVICE const float4 *qv BUF(1), DEVICE float *part BUF(2),
                      DEVICE const float4 *s0 BUF(3), DEVICE const float4 *s1 BUF(4),
                      DEVICE const float4 *s2 BUF(5), DEVICE const float4 *s3 BUF(6),
                      DEVICE const float4 *s4 BUF(7), DEVICE const float4 *s5 BUF(8),
                      uint2 gid TPG) {
    const uint H4 = p.a[0] / 4, n = p.a[1], nq = p.a[2], nc = p.a[3];
    const uint r = gid.y / n, i = gid.y % n, c0 = gid.x * 64, c1 = min(H4, c0 + 64);
    DEVICE const float4 *s = PICK(i);
    const uint q1 = min(1u, nq - 1) * H4, q2 = min(2u, nq - 1) * H4, q3 = min(3u, nq - 1) * H4;
    float4 ss = float4(0.0f), d0 = float4(0.0f), d1 = float4(0.0f), d2 = float4(0.0f), d3 = float4(0.0f);
    for (uint j = c0; j < c1; ++j) {
        const float4 v = s[r * H4 + j];
        ss += v * v;
        d0 += v * qv[j];
        d1 += v * qv[q1 + j];
        d2 += v * qv[q2 + j];
        d3 += v * qv[q3 + j];
    }
    const uint o = (gid.y * nc + gid.x) * 5;
    part[o] = hsum(ss), part[o + 1] = hsum(d0), part[o + 2] = hsum(d1), part[o + 3] = hsum(d2), part[o + 4] = hsum(d3);
}

// wts[r][q][i] = softmax_i(query q . norm(source i) / sqrt(H)) / rms(source i): thread (q, r)
KERNEL void ares_wts(constant P &p BUF(0), DEVICE const float *part BUF(1), DEVICE float *wts BUF(2),
                     uint2 gid TPG) {
    const uint n = p.a[1], nq = p.a[2], nc = p.a[3], r = gid.y, q = gid.x;
    float lg[6], rm[6];
    float mx = -INFINITY;
    for (uint i = 0; i < n; ++i) {
        float ss = 0.0f, d = 0.0f;
        for (uint c = 0; c < nc; ++c) {
            const uint o = ((r * n + i) * nc + c) * 5;
            ss += part[o], d += part[o + 1 + q];
        }
        rm[i] = rsqrt(ss / float(p.a[0]) + 1e-6f);
        lg[i] = d * rm[i] * p.f[0];
        mx = max(mx, lg[i]);
    }
    float sum = 0.0f;
    for (uint i = 0; i < n; ++i) lg[i] = exp(lg[i] - mx), sum += lg[i];
    for (uint i = 0; i < n; ++i) wts[(r * nq + q) * 8 + i] = lg[i] / sum * rm[i];
}

// out q = sum_i wts[r][q][i] * source i: thread (j / 4, r)
KERNEL void ares_mix(constant P &p BUF(0), DEVICE const float *wts BUF(1),
                     DEVICE const float4 *s0 BUF(2), DEVICE const float4 *s1 BUF(3),
                     DEVICE const float4 *s2 BUF(4), DEVICE const float4 *s3 BUF(5),
                     DEVICE const float4 *s4 BUF(6), DEVICE const float4 *s5 BUF(7),
                     DEVICE float4 *o0 BUF(8), DEVICE float4 *o1 BUF(9), DEVICE float4 *o2 BUF(10),
                     DEVICE float4 *o3 BUF(11), uint2 gid TPG) {
    const uint H4 = p.a[0] / 4, n = p.a[1], nq = p.a[2], r = gid.y, at = r * H4 + gid.x;
    const uint w0 = r * nq * 8, w1 = (r * nq + min(1u, nq - 1)) * 8, w2 = (r * nq + min(2u, nq - 1)) * 8, w3 = (r * nq + min(3u, nq - 1)) * 8;
    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    for (uint i = 0; i < n; ++i) {
        const float4 v = PICK(i)[at];
        a0 += wts[w0 + i] * v, a1 += wts[w1 + i] * v, a2 += wts[w2 + i] * v, a3 += wts[w3 + i] * v;
    }
    o0[at] = a0;
    if (nq > 1) o1[at] = a1;
    if (nq > 2) o2[at] = a2;
    if (nq > 3) o3[at] = a3;
}

// ---- message gates ----------------------------------------------------------------------------
// cat[row] = [norm(h) | norm(msg)] as activations (the gate's low-rank map is then a matrix like
// any other): thread (j / 4, row). a: H, nc; f0: eps
KERNEL void gate_cat(constant P &p BUF(0), DEVICE const float4 *h BUF(1), DEVICE const float4 *msg BUF(2),
                     DEVICE const float *hp BUF(3), DEVICE const float *mp BUF(4), DEVICE ACT4 *cat BUF(5),
                     uint2 gid TPG) {
    const uint H = p.a[0], H4 = H / 4, nc = p.a[1], row = gid.y;
    float ssh = 0.0f, ssm = 0.0f;
    for (uint c = 0; c < nc; ++c) ssh += hp[row * nc + c], ssm += mp[row * nc + c];
    cat[row * 2 * H4 + gid.x] = ACT4(h[row * H4 + gid.x] * rsqrt(ssh / float(H) + p.f[0]));
    cat[row * 2 * H4 + H4 + gid.x] = ACT4(msg[row * H4 + gid.x] * rsqrt(ssm / float(H) + p.f[0]));
}

// out = (1 - tanh(Wf g)) h + tanh(Wg g) msg: thread (j, row). a: H, R
KERNEL void gate_mix(constant P &p BUF(0), DEVICE const ushort *wf BUF(1), DEVICE const ushort *wg BUF(2),
                     DEVICE const float *g BUF(3), DEVICE const float *h BUF(4), DEVICE const float *msg BUF(5),
                     DEVICE float *out BUF(6), uint2 gid TPG) {
    const uint H = p.a[0], R = p.a[1], row = gid.y, j = gid.x;
    float f = 0.0f, gn = 0.0f;
    if (R % 4 == 0) {
        float4 f4 = float4(0.0f), g4 = float4(0.0f);
        for (uint r = 0; r < R; r += 4) {
            const float4 gr = float4(g[row * R + r], g[row * R + r + 1], g[row * R + r + 2], g[row * R + r + 3]);
            f4 += float4(bf(wf[j * R + r]), bf(wf[j * R + r + 1]), bf(wf[j * R + r + 2]), bf(wf[j * R + r + 3])) * gr;
            g4 += float4(bf(wg[j * R + r]), bf(wg[j * R + r + 1]), bf(wg[j * R + r + 2]), bf(wg[j * R + r + 3])) * gr;
        }
        f = hsum(f4), gn = hsum(g4);
    } else {
        for (uint r = 0; r < R; ++r) {
            const float gr = g[row * R + r];
            f += bf(wf[j * R + r]) * gr, gn += bf(wg[j * R + r]) * gr;
        }
    }
    out[row * H + j] = (1.0f - tanh(f)) * h[row * H + j] + tanh(gn) * msg[row * H + j];
}

// in -> activations: thread (j / 4, row). a: W
KERNEL void toact(constant P &p BUF(0), DEVICE const float4 *x BUF(1), DEVICE ACT4 *y BUF(2),
                  uint2 gid TPG) {
    y[gid.y * (p.a[0] / 4) + gid.x] = ACT4(x[gid.y * (p.a[0] / 4) + gid.x]);
}
// out = (1 - tanh(f)) h + tanh(gn) msg: thread (j / 4, row). a: H
KERNEL void gate_fin(constant P &p BUF(0), DEVICE const float4 *f BUF(1), DEVICE const float4 *gn BUF(2),
                     DEVICE const float4 *h BUF(3), DEVICE const float4 *msg BUF(4), DEVICE float4 *out BUF(5),
                     uint2 gid TPG) {
    const uint at = gid.y * (p.a[0] / 4) + gid.x;
    out[at] = (1.0f - tanh(f[at])) * h[at] + tanh(gn[at]) * msg[at];
}

// ---- attention --------------------------------------------------------------------------------
// queries scaled, clipped per head, grown with the position (tau), as activations by kv head:
// qh[kh][row * G + g]. thread (hq, row). a: D, G, Hq, N, use_tau; f0: clip
KERNEL void qpost(constant P &p BUF(0), DEVICE const float4 *q BUF(1), DEVICE const float4 *sc BUF(2),
                  DEVICE const float *tau BUF(3), DEVICE ACT4 *qh BUF(4), uint2 gid TPG) {
    const uint D4 = p.a[0] / 4, G = p.a[1], Hq = p.a[2], N = p.a[3], hq = gid.x, row = gid.y, base = (row * Hq + hq) * D4;
    float4 ss = float4(0.0f);
    for (uint i = 0; i < D4; ++i) {
        const float4 v = q[base + i] * sc[hq * D4 + i];
        ss += v * v;
    }
    float s = min(1.0f, p.f[0] / (sqrt(hsum(ss)) + 1e-6f));
    if (p.a[4] != 0) s *= tau[row];
    const uint ob = ((hq / G) * N * G + row * G + hq % G) * D4;
    for (uint i = 0; i < D4; ++i) qh[ob + i] = ACT4(q[base + i] * sc[hq * D4 + i] * s);
}

// the relative states scaled, clipped, grown, in place: thread (hq, row). a: dr, Hq, use_tau; f0: clip
KERNEL void relpost(constant P &p BUF(0), DEVICE float4 *rel BUF(1), DEVICE const float4 *sc BUF(2),
                    DEVICE const float *tau BUF(3), uint2 gid TPG) {
    const uint R4 = p.a[0] / 4, Hq = p.a[1], hq = gid.x, row = gid.y, base = (row * Hq + hq) * R4;
    float4 ss = float4(0.0f);
    for (uint i = 0; i < R4; ++i) {
        const float4 v = rel[base + i] * sc[hq * R4 + i];
        ss += v * v;
    }
    float s = min(1.0f, p.f[0] / (sqrt(hsum(ss)) + 1e-6f));
    if (p.a[2] != 0) s *= tau[row];
    for (uint i = 0; i < R4; ++i) rel[base + i] = rel[base + i] * sc[hq * R4 + i] * s;
}

// B[row * Hq + hq][dist] = rel . proj[:, dist]: thread (dist / 4, row * Hq + hq). a: dr, ext, ldB
KERNEL void relbias(constant P &p BUF(0), DEVICE const float *rel BUF(1), DEVICE const float *proj BUF(2),
                    DEVICE float4 *B BUF(3), uint2 gid TPG) {
    const uint dr = p.a[0], ext = p.a[1], last = dr * ext - 1;
    float4 s = float4(0.0f);
    for (uint a = 0; a < dr; ++a) {
        const uint o = a * ext + gid.x * 4;
        s += rel[gid.y * dr + a] * float4(proj[min(o, last)], proj[min(o + 1, last)], proj[min(o + 2, last)], proj[min(o + 3, last)]);
    }
    B[gid.y * (p.a[2] / 4) + gid.x] = s;
}

// The short convolution over each sequence's rows: y = (sum_j w_j * ctx + x) * norm (+ add), ctx
// the sequence's K - 1 rows before the step (hist) then the step's. Static: tap j on ctx row
// t + j; dynamic: lag j on ctx row t + K - 1 - j with weight taps[j] + dyn[row][head][j].
// thread (c / 4, row). a: C, K, dynamic, heads, slot stride, state offset, add; f0: norm
KERNEL void sconv(constant P &p BUF(0), DEVICE const float4 *x BUF(1), DEVICE float4 *y BUF(2),
                  DEVICE const float4 *taps BUF(3), DEVICE const float *dyn BUF(4),
                  DEVICE const float4 *add BUF(5), DEVICE const float4 *hist BUF(6),
                  DEVICE const uint4 *rowinfo BUF(7), uint2 gid TPG) {
    const uint C4 = p.a[0] / 4, K = p.a[1], K1 = K - 1, row = gid.y, c4 = gid.x;
    const uint4 ri = rowinfo[row];
    const uint first = ri.z, t = row - first, hb = (ri.x * p.a[4] + p.a[5]) / 4;
    const bool dy = p.a[2] != 0;
    const uint hd = dy ? (c4 * 4) / (p.a[0] / p.a[3]) : 0;
    float4 o = float4(0.0f);
    for (uint j = 0; j < K; ++j) {
        const uint ci = dy ? t + K1 - j : t + j;
        const float4 v = ci >= K1 ? x[(first + ci - K1) * C4 + c4] : hist[hb + ci * C4 + c4];
        float4 w = taps[j * C4 + c4];
        if (dy) w += dyn[row * p.a[3] * K + hd * K + j];
        o += w * v;
    }
    o = (o + x[row * C4 + c4]) * p.f[0];
    if (p.a[6] != 0) o += add[row * C4 + c4];
    y[row * C4 + c4] = o;
}

// a sequence's history after the step: the last K - 1 rows of [hist, x]. thread (c / 4, segment).
// a: C, K, slot stride, state offset
KERNEL void hist_update(constant P &p BUF(0), DEVICE const float4 *x BUF(1), DEVICE float4 *hist BUF(2),
                        DEVICE const uint4 *segs BUF(3), uint2 gid TPG) {
    const uint C4 = p.a[0] / 4, K1 = p.a[1] - 1;
    const uint4 sg = segs[gid.y];
    const uint hb = (sg.x * p.a[2] + p.a[3]) / 4, first = sg.y, n = sg.z;
    for (uint j = 0; j < K1; ++j)
        hist[hb + j * C4 + gid.x] = n + j >= K1 ? x[(first + n + j - K1) * C4 + gid.x] : hist[hb + (j + n) * C4 + gid.x];
}

// The rows a rejected draft puts back: the last min(n, U) + K - 1 rows of [hist, x] of each
// sequence with two rows or more (before hist_update). thread (c / 4, segment).
// a: C, K, slot stride, state offset, undo stride, undo offset, U
KERNEL void hist_save(constant P &p BUF(0), DEVICE const float4 *x BUF(1), DEVICE const float4 *hist BUF(2),
                      DEVICE const uint4 *segs BUF(3), DEVICE float4 *undo BUF(4),
                      uint2 gid TPG) {
    const uint C4 = p.a[0] / 4, K1 = p.a[1] - 1;
    const uint4 sg = segs[gid.y];
    const uint first = sg.y, n = sg.z;
    if (n < 2) return;
    const uint hb = (sg.x * p.a[2] + p.a[3]) / 4, ub = (sg.x * p.a[4] + p.a[5]) / 4, m = min(n, p.a[6]) + K1, r0 = n + K1 - m;
    for (uint j = 0; j < m; ++j) {
        const uint row = r0 + j;
        undo[ub + j * C4 + gid.x] = row >= K1 ? x[(first + row - K1) * C4 + gid.x] : hist[hb + row * C4 + gid.x];
    }
}

// The history after each row that ends a cache page, by page (before hist_update): the K - 1 rows
// of [hist, x] up to it. ends: [slot, first row of its segment, row, page]. thread (c / 4, end).
// a: C, K, slot stride, state offset
KERNEL void tail_save(constant P &p BUF(0), DEVICE const float4 *x BUF(1), DEVICE const float4 *hist BUF(2),
                      DEVICE const uint4 *ends BUF(3), DEVICE float4 *tails BUF(4),
                      uint2 gid TPG) {
    const uint C4 = p.a[0] / 4, K1 = p.a[1] - 1;
    const uint4 e = ends[gid.y];
    const uint hb = (e.x * p.a[2] + p.a[3]) / 4, tb = (e.w * p.a[2] + p.a[3]) / 4, t = e.z - e.y;
    for (uint j = 0; j < K1; ++j) {
        const uint row = t + 1 + j;  // in [hist, x]
        tails[tb + j * C4 + gid.x] = row >= K1 ? x[(e.y + row - K1) * C4 + gid.x] : hist[hb + row * C4 + gid.x];
    }
}

// keys clipped (mode 0: f0 the threshold) or values normalised (mode 1: f0 eps) per kv head, into
// the pool: thread (kh, row). a: D, Hk, page, maxp, mode
KERNEL void kvstore(constant P &p BUF(0), DEVICE const float4 *src BUF(1), DEVICE KV4 *pool BUF(2),
                    DEVICE const uint4 *rowinfo BUF(3), DEVICE const int *pt BUF(4),
                    uint2 gid TPG) {
    const uint D4 = p.a[0] / 4, Hk = p.a[1], kh = gid.x, row = gid.y, base = (row * Hk + kh) * D4;
    float4 ss = float4(0.0f);
    for (uint i = 0; i < D4; ++i) ss += src[base + i] * src[base + i];
    const float s = p.a[4] == 0 ? min(1.0f, p.f[0] / (sqrt(hsum(ss)) + 1e-6f)) : rsqrt(hsum(ss) / float(p.a[0]) + p.f[0]);
    const uint4 ri = rowinfo[row];
    const uint ob = kvrow(pt, ri.x, ri.y, kh, Hk, p.a[2], p.a[3]) * D4;
    for (uint i = 0; i < D4; ++i) pool[ob + i] = KV4(src[base + i] * s);
}

// The scoring of one sequence's n rows (positions pos0 ..) against its keys k0 .. k0 + nk.
// a: G, nk, ldT, ext, window, pos0, k0, Hq, ldB, first, nch, nG, D, slot, page, maxp; f0: scale;
// f1: Hk, f2: N * G (the queries' rows a kv head) as floats
struct Rng { uint lo, hi; };
FN Rng rng(uint pos, uint k0, uint window) {
    Rng r;
    r.hi = pos - k0;
    r.lo = (window > 0 && pos + 1 > window + k0) ? pos + 1 - window - k0 : 0;
    return r;
}

// S[kh][i][t] = q_i . k_t: thread (t, tile of TT queries, kh)
KERNEL void attn_qk(constant P &p BUF(0), DEVICE const KV4 *pool BUF(1), DEVICE const ACT4 *qh BUF(2),
                    DEVICE float *S BUF(3), DEVICE const int *pt BUF(4), uint3 gid TPG) {
    const uint G = p.a[0], ldT = p.a[2], k0 = p.a[6], first = p.a[9], nG = p.a[11], D4 = p.a[12] / 4;
    const uint Hk = uint(p.f[1]), NG = uint(p.f[2]), kh = gid.z, s = gid.y * TT;
    const uint ka = kvrow(pt, p.a[13], k0 + gid.x, kh, Hk, p.a[14], p.a[15]) * D4;
    const uint qb = (kh * NG + first * G + s) * D4;
    float acc[TT];
    for (uint t = 0; t < TT; ++t) acc[t] = 0.0f;
    for (uint i = 0; i < D4; ++i) {
        const ACT4 kv = ACT4(pool[ka + i]);
        for (uint t = 0; t < TT; ++t) {
            const float4 pr = float4(kv * qh[qb + i + t * D4]);
            acc[t] += (pr.x + pr.y) + (pr.z + pr.w);
        }
    }
    const uint m = min(uint(TT), nG - s);
    for (uint t = 0; t < m; ++t) S[(kh * nG + s + t) * ldT + gid.x] = acc[t];
}

// scores scaled, the bias by distance added, each chunk's maximum: thread (chunk of 64 keys, i, kh)
KERNEL void sm_a(constant P &p BUF(0), DEVICE float *S BUF(1), DEVICE const float *B BUF(2),
                 DEVICE float *cm BUF(3), uint3 gid TPG) {
    const uint G = p.a[0], nk = p.a[1], ldT = p.a[2], ext = p.a[3], Hq = p.a[7], nch = p.a[10], nG = p.a[11];
    const uint i = gid.y, kh = gid.z, r = i / G, hq = kh * G + i % G;
    const Rng g = rng(p.a[5] + r, p.a[6], p.a[4]);
    const uint base = (kh * nG + i) * ldT, bo = ((p.a[9] + r) * Hq + hq) * p.a[8];
    const uint t0 = max(g.lo, gid.x * 64), t1 = min(g.hi + 1, min(nk, gid.x * 64 + 64));
    float mx = -INFINITY;
    for (uint t = t0; t < t1; ++t) {
        const uint dist = g.hi - t;
        float v = S[base + t] * p.f[0];
        if (dist < ext) v += B[bo + dist];
        S[base + t] = v;
        mx = max(mx, v);
    }
    cm[(kh * nG + i) * nch + gid.x] = mx;
}

// exp(score - max) (0 outside the row's keys), each chunk's sum: thread (chunk, i, kh)
KERNEL void sm_b(constant P &p BUF(0), DEVICE float *S BUF(1), DEVICE const float *sink BUF(2),
                 DEVICE const float *cm BUF(3), DEVICE float *cs BUF(4), uint3 gid TPG) {
    const uint G = p.a[0], nk = p.a[1], ldT = p.a[2], Hq = p.a[7], nch = p.a[10], nG = p.a[11];
    const uint i = gid.y, kh = gid.z, r = i / G, hq = kh * G + i % G;
    const Rng g = rng(p.a[5] + r, p.a[6], p.a[4]);
    const uint base = (kh * nG + i) * ldT, ci = (kh * nG + i) * nch;
    float mx = sink[(p.a[9] + r) * Hq + hq];
    for (uint c = 0; c < nch; ++c) mx = max(mx, cm[ci + c]);
    const uint c0 = gid.x * 64, c1 = min(nk, c0 + 64);
    float sum = 0.0f;
    for (uint t = c0; t < c1; ++t) {
        float e = 0.0f;
        if (t >= g.lo && t <= g.hi) e = exp(S[base + t] - mx), sum += e;
        S[base + t] = e;
    }
    cs[ci + gid.x] = sum;
}

// den[kh][i] = 1 / (the sink's share + the sum): the sink takes probability and adds nothing.
// thread (i, kh)
KERNEL void sm_den(constant P &p BUF(0), DEVICE const float *sink BUF(1), DEVICE const float *cm BUF(2),
                   DEVICE const float *cs BUF(3), DEVICE float *den BUF(4), uint2 gid TPG) {
    const uint G = p.a[0], Hq = p.a[7], nch = p.a[10], nG = p.a[11];
    const uint i = gid.x, kh = gid.y, r = i / G, hq = kh * G + i % G, ci = (kh * nG + i) * nch;
    const float sk = sink[(p.a[9] + r) * Hq + hq];
    float mx = sk, sum = 0.0f;
    for (uint c = 0; c < nch; ++c) mx = max(mx, cm[ci + c]), sum += cs[ci + c];
    den[kh * nG + i] = 1.0f / (exp(sk - mx) + sum);
}

// the sequence's values k0 .. as contiguous rows per kv head (for MPS): thread (d / 4, t, kh).
// a[1]: nk, a[2]: floats a row of vg
KERNEL void kv_gather(constant P &p BUF(0), DEVICE const KV4 *pool BUF(1), DEVICE const int *pt BUF(2),
                      DEVICE float4 *vg BUF(3), uint3 gid TPG) {
    const uint D4 = p.a[12] / 4, Hk = uint(p.f[1]);
    vg[(gid.z * p.a[1] + gid.y) * (p.a[2] / 4) + gid.x] =
        float4(pool[kvrow(pt, p.a[13], p.a[6] + gid.y, gid.z, Hk, p.a[14], p.a[15]) * D4 + gid.x]);
}

// xo[row][hq] = den * O[kh][i] * sigmoid(og), as activations (O = E V with E the unnormalised
// exp scores): thread (d / 4, i, kh). a[2]: floats a row of O
KERNEL void ogate(constant P &p BUF(0), DEVICE const float4 *O BUF(1), DEVICE const float4 *og BUF(2),
                  DEVICE ACT4 *xo BUF(3), DEVICE const float *den BUF(4), uint3 gid TPG) {
    const uint G = p.a[0], Hq = p.a[7], nG = p.a[11], D4 = p.a[12] / 4;
    const uint i = gid.y, kh = gid.z, at = ((p.a[9] + i / G) * Hq + kh * G + i % G) * D4 + gid.x;
    xo[at] = ACT4(O[(kh * nG + i) * (p.a[2] / 4) + gid.x] * den[kh * nG + i] * sigm4(og[at]));
}

// part[kh][i][chunk] = den * sum over the chunk's keys of e * v: thread (chunk, i * D/4 + d/4, kh)
KERNEL void pv1(constant P &p BUF(0), DEVICE const float *S BUF(1), DEVICE const KV4 *pool BUF(2),
                DEVICE const int *pt BUF(3), DEVICE const float *den BUF(4), DEVICE float4 *part BUF(5),
                uint3 gid TPG) {
    const uint nk = p.a[1], ldT = p.a[2], k0 = p.a[6], nch = p.a[10], nG = p.a[11], D4 = p.a[12] / 4;
    const uint Hk = uint(p.f[1]), i = gid.y / D4, d4 = gid.y % D4, kh = gid.z, base = (kh * nG + i) * ldT;
    const uint page = p.a[14], t1 = min(nk, gid.x * 64 + 64);
    float4 acc = float4(0.0f);
    for (uint t = gid.x * 64; t < t1;) {
        const uint pos = k0 + t, in_page = pos % page, cnt = min(t1 - t, page - in_page);
        const uint vb = ((uint(pt[p.a[13] * p.a[15] + pos / page]) * Hk + kh) * page + in_page) * D4 + d4;
        for (uint j = 0; j < cnt; ++j) acc += S[base + t + j] * float4(pool[vb + j * D4]);
        t += cnt;
    }
    part[((kh * nG + i) * nch + gid.x) * D4 + d4] = acc * den[kh * nG + i];
}

// xo[row][hq] = (sum of the chunks) * sigmoid(og), as activations: thread (d / 4, i, kh)
KERNEL void pv2(constant P &p BUF(0), DEVICE const float4 *part BUF(1), DEVICE const float4 *og BUF(2),
                DEVICE ACT4 *xo BUF(3), uint3 gid TPG) {
    const uint G = p.a[0], Hq = p.a[7], nch = p.a[10], nG = p.a[11], D4 = p.a[12] / 4;
    const uint i = gid.y, kh = gid.z, at = ((p.a[9] + i / G) * Hq + kh * G + i % G) * D4 + gid.x;
    float4 acc = float4(0.0f);
    for (uint c = 0; c < nch; ++c) acc += part[((kh * nG + i) * nch + c) * D4 + gid.x];
    xo[at] = ACT4(acc * sigm4(og[at]));
}


// ---- the draft head (DSpark: a block of mask rows attending to features of the target) ----------
// taps[row][t] = src[row] (the target's stream entering a visit): thread (j / 4, row). a: H, t
KERNEL void tapcopy(constant P &p BUF(0), DEVICE const float4 *src BUF(1), DEVICE float4 *taps BUF(2),
                    uint2 gid TPG) {
    const uint H4 = p.a[0] / 4;
    taps[(gid.y * 4 + p.a[1]) * H4 + gid.x] = src[gid.y * H4 + gid.x];
}
KERNEL void tapcopy_act(constant P &p BUF(0), DEVICE const ACT4 *src BUF(1), DEVICE float4 *taps BUF(2),
                        uint2 gid TPG) {
    const uint H4 = p.a[0] / 4;
    taps[(gid.y * 4 + p.a[1]) * H4 + gid.x] = float4(src[gid.y * H4 + gid.x]);
}
// The taps of rows[i] mixed by alpha and RMS-normalised with gain w, as activations: mixpart the
// sums of squares by chunk (thread (c, i)), mixapply the rows (thread (j / 4, i)). a: H, nc; f0: eps
FN float4 tapmix(DEVICE const float4 *taps, DEVICE const float *al, uint row, uint H4, uint j) {
    return taps[(row * 4) * H4 + j] * al[0] + taps[(row * 4 + 1) * H4 + j] * al[1] + taps[(row * 4 + 2) * H4 + j] * al[2] +
           taps[(row * 4 + 3) * H4 + j] * al[3];
}
KERNEL void mixpart(constant P &p BUF(0), DEVICE const float4 *taps BUF(1), DEVICE const float *al BUF(2),
                    DEVICE const uint *rows BUF(3), DEVICE float *part BUF(4), uint2 gid TPG) {
    const uint H4 = p.a[0] / 4, c0 = gid.x * 64, c1 = min(H4, c0 + 64), row = rows[gid.y];
    float4 s = float4(0.0f);
    for (uint j = c0; j < c1; ++j) {
        const float4 v = tapmix(taps, al, row, H4, j);
        s += v * v;
    }
    part[gid.y * p.a[1] + gid.x] = hsum(s);
}
KERNEL void mixapply(constant P &p BUF(0), DEVICE const float4 *taps BUF(1), DEVICE const float *al BUF(2),
                     DEVICE const uint *rows BUF(3), DEVICE const float *part BUF(4),
                     DEVICE const float4 *w BUF(5), DEVICE ACT4 *out BUF(6), uint2 gid TPG) {
    const uint H4 = p.a[0] / 4, nc = p.a[1];
    float ss = 0.0f;
    for (uint c = 0; c < nc; ++c) ss += part[gid.y * nc + c];
    out[gid.y * H4 + gid.x] = ACT4(tapmix(taps, al, rows[gid.y], H4, gid.x) * rsqrt(ss / float(p.a[0]) + p.f[0]) * w[gid.x]);
}

// A head's vector normalised (RMS, gain w [D]) and rotated by its position (RoPE, halves): the
// angle of pair i at position pos is pos * theta^(-i / (D/2)).
// normrope_k: f32 [row][heads][D] -> dst, the same layout (a[4] = 0), or -> the pool's row of
// (slot, position) (a[4] = 1; rowinfo = [slot, position, ..]). thread (head, row).
// a: D, heads, page, maxp, to pool; f0: eps, f1: log(theta)
#define NORMROPE                                                                                  \
    const uint D = p.a[0], hw = D / 2, hd = gid.x, row = gid.y, base = (row * p.a[1] + hd) * D; \
    float ss = 0.0f;                                                                              \
    for (uint i = 0; i < D; ++i) ss += src[base + i] * src[base + i];                             \
    const float inv = rsqrt(ss / float(D) + p.f[0]);                                              \
    const float pos = float(rowinfo[row].y);
KERNEL void normrope_k(constant P &p BUF(0), DEVICE const float *src BUF(1), DEVICE const float *w BUF(2),
                       DEVICE const uint4 *rowinfo BUF(3), DEVICE const int *pt BUF(4), DEVICE float *dst BUF(5),
                       DEVICE KV *pool BUF(6), uint2 gid TPG) {
    NORMROPE
    const bool tp = p.a[4] != 0;
    const uint ob = tp ? kvrow(pt, rowinfo[row].x, rowinfo[row].y, hd, p.a[1], p.a[2], p.a[3]) * D : base;
    for (uint i = 0; i < hw; ++i) {
        const float ang = pos * exp(-p.f[1] * float(i) / float(hw)), c = cos(ang), sn = sin(ang);
        const float x1 = src[base + i] * inv * w[i], x2 = src[base + hw + i] * inv * w[hw + i];
        const float o1 = x1 * c - x2 * sn, o2 = x2 * c + x1 * sn;
        if (tp) pool[ob + i] = KV(o1), pool[ob + hw + i] = KV(o2);
        else dst[ob + i] = o1, dst[ob + hw + i] = o2;
    }
}
// normrope_q: the queries as activations by kv head, qh[kh][row * G + g]. a: D, heads, G, N
KERNEL void normrope_q(constant P &p BUF(0), DEVICE const float *src BUF(1), DEVICE const float *w BUF(2),
                       DEVICE const uint4 *rowinfo BUF(3), DEVICE ACT *qh BUF(4), uint2 gid TPG) {
    NORMROPE
    const uint G = p.a[2], ob = ((hd / G) * p.a[3] * G + row * G + hd % G) * D;
    for (uint i = 0; i < hw; ++i) {
        const float ang = pos * exp(-p.f[1] * float(i) / float(hw)), c = cos(ang), sn = sin(ang);
        const float x1 = src[base + i] * inv * w[i], x2 = src[base + hw + i] * inv * w[hw + i];
        qh[ob + i] = ACT(x1 * c - x2 * sn), qh[ob + hw + i] = ACT(x2 * c + x1 * sn);
    }
}
// values as they are into the pool: thread (d / 4, kh, row). a: D, Hk, page, maxp
KERNEL void kvcopy(constant P &p BUF(0), DEVICE const float4 *src BUF(1), DEVICE KV4 *pool BUF(2),
                   DEVICE const uint4 *rowinfo BUF(3), DEVICE const int *pt BUF(4), uint3 gid TPG) {
    const uint D4 = p.a[0] / 4, Hk = p.a[1];
    const uint4 ri = rowinfo[gid.z];
    pool[kvrow(pt, ri.x, ri.y, gid.y, Hk, p.a[2], p.a[3]) * D4 + gid.x] = KV4(src[(gid.z * Hk + gid.y) * D4 + gid.x]);
}
// The block's own keys after the context's in the scores: S[kh][i][nk + j] = q_i . k_j.
// thread (j, i, kh). a as the scoring's (a[1] = the context's keys + the block's, a[9] = the
// block's first row); f3: the block's rows
KERNEL void dblock_qk(constant P &p BUF(0), DEVICE const ACT *qh BUF(1), DEVICE const float *kb BUF(2),
                      DEVICE float *S BUF(3), uint3 gid TPG) {
    const uint G = p.a[0], ldT = p.a[2], first = p.a[9], nG = p.a[11], D = p.a[12], B = uint(p.f[3]);
    const uint Hk = uint(p.f[1]), NG = uint(p.f[2]), j = gid.x, i = gid.y, kh = gid.z;
    const uint qb = (kh * NG + first * G + i) * D, kbase = ((first + j) * Hk + kh) * D;
    float acc = 0.0f;
    for (uint d = 0; d < D; ++d) acc += float(qh[qb + d]) * kb[kbase + d];
    S[(kh * nG + i) * ldT + (p.a[1] - B) + j] = acc;
}
// xo[row][hq] = the context's part (pv1's chunks) + den * sum_j e_j v_j over the block's rows, as
// activations: thread (d / 4, i, kh). a[10]: the context's chunks
KERNEL void dpv2(constant P &p BUF(0), DEVICE const float4 *part BUF(1), DEVICE const float *S BUF(2),
                 DEVICE const float4 *vb BUF(3), DEVICE const float *den BUF(4), DEVICE ACT4 *xo BUF(5),
                 uint3 gid TPG) {
    const uint G = p.a[0], ldT = p.a[2], Hq = p.a[7], first = p.a[9], nch = p.a[10], nG = p.a[11], D4 = p.a[12] / 4;
    const uint Hk = uint(p.f[1]), B = uint(p.f[3]), i = gid.y, kh = gid.z, nk = p.a[1] - B;
    float4 acc = float4(0.0f);
    for (uint c = 0; c < nch; ++c) acc += part[((kh * nG + i) * nch + c) * D4 + gid.x];
    float4 blk = float4(0.0f);
    for (uint j = 0; j < B; ++j) blk += S[(kh * nG + i) * ldT + nk + j] * vb[((first + j) * Hk + kh) * D4 + gid.x];
    xo[((first + i / G) * Hq + kh * G + i % G) * D4 + gid.x] = ACT4(acc + blk * den[kh * nG + i]);
}
// out = a + b: thread (j / 4, row). a: W
KERNEL void add2(constant P &p BUF(0), DEVICE const float4 *a BUF(1), DEVICE const float4 *b BUF(2),
                 DEVICE float4 *out BUF(3), uint2 gid TPG) {
    const uint at = gid.y * (p.a[0] / 4) + gid.x;
    out[at] = a[at] + b[at];
}
// act = silu(gate) * up: thread (j / 4, row). a: W
KERNEL void silu_mul(constant P &p BUF(0), DEVICE const float4 *g BUF(1), DEVICE const float4 *u BUF(2),
                     DEVICE ACT4 *act BUF(3), uint2 gid TPG) {
    const uint at = gid.y * (p.a[0] / 4) + gid.x;
    act[at] = ACT4(g[at] * sigm4(g[at]) * u[at]);
}
// cat[r] = [h of the block row sel[r] | f[r / k]] (the recurrent head's inputs of a draft):
// thread (j / 4, r). a: H, k
KERNEL void dcat(constant P &p BUF(0), DEVICE const ACT4 *h BUF(1), DEVICE const uint *sel BUF(2),
                 DEVICE const ACT4 *f BUF(3), DEVICE ACT4 *cat BUF(4), uint2 gid TPG) {
    const uint H4 = p.a[0] / 4;
    cat[gid.y * 2 * H4 + gid.x] = h[sel[gid.y] * H4 + gid.x];
    cat[gid.y * 2 * H4 + H4 + gid.x] = f[(gid.y / p.a[1]) * H4 + gid.x];
}
// The recurrent head, draft i of every block: u = Ws [state | w1[prev]] + cond: thread (r, s).
// a: rank, k, i, 3 * rank
KERNEL void mk_step(constant P &p BUF(0), DEVICE const ushort *ws BUF(1), DEVICE const float *state BUF(2),
                    DEVICE const ushort *w1 BUF(3), DEVICE const uint *prev BUF(4), DEVICE const float *cond BUF(5),
                    DEVICE float *u BUF(6), DEVICE const float *rb BUF(7), uint2 gid TPG) {
    const uint R = p.a[0], r = gid.x, sq = gid.y, tok = prev[sq];
    float4 acc = float4(0.0f);
    for (uint c = 0; c < R; c += 4) {
        acc += float4(bf(ws[r * 2 * R + c]), bf(ws[r * 2 * R + c + 1]), bf(ws[r * 2 * R + c + 2]), bf(ws[r * 2 * R + c + 3])) *
               float4(state[sq * R + c], state[sq * R + c + 1], state[sq * R + c + 2], state[sq * R + c + 3]);
        acc += float4(bf(ws[r * 2 * R + R + c]), bf(ws[r * 2 * R + R + c + 1]), bf(ws[r * 2 * R + R + c + 2]), bf(ws[r * 2 * R + R + c + 3])) *
               float4(bf(w1[tok * R + c]), bf(w1[tok * R + c + 1]), bf(w1[tok * R + c + 2]), bf(w1[tok * R + c + 3]));
    }
    u[sq * p.a[3] + r] = hsum(acc) + cond[(sq * p.a[1] + p.a[2]) * p.a[3] + r] + rb[r];
}
// state = g state + (1 - g) tanh(cand), latent = tanh(out): thread (c, s). a: rank, -, -, 3 * rank
KERNEL void mk_gate(constant P &p BUF(0), DEVICE const float *u BUF(1), DEVICE float *state BUF(2),
                    DEVICE ACT *latent BUF(3), uint2 gid TPG) {
    const uint R = p.a[0], c = gid.x, sq = gid.y;
    const float g = sigm(u[sq * p.a[3] + c]);
    state[sq * R + c] = g * state[sq * R + c] + (1.0f - g) * tanh(u[sq * p.a[3] + R + c]);
    latent[sq * R + c] = ACT(tanh(u[sq * p.a[3] + 2 * R + c]));
}
// The draft: argmax over the vocabulary of base[s * k + i] + low[s] + bias. mk_max1 a chunk of 256
// (thread (chunk, s)), mk_max2 the chunks (thread (s)): the token into prev and out[s * k + i],
// and its probability under the softcapped logits into conf (how far to trust the chain).
// a: V, k, i, chunks; f0: the logits' softcap
KERNEL void mk_max1(constant P &p BUF(0), DEVICE const float *base BUF(1), DEVICE const float *low BUF(2),
                    DEVICE const float *bias BUF(3), DEVICE float *cv BUF(4), DEVICE uint *ci BUF(5),
                    DEVICE float *cs BUF(6), uint2 gid TPG) {
    const uint V = p.a[0], sq = gid.y, v0 = gid.x * 256, v1 = min(V, v0 + 256), bo = (sq * p.a[1] + p.a[2]) * V;
    float best = -INFINITY, sum = 0.0f;
    uint at = v0;
    for (uint v = v0; v < v1; ++v) {
        const float x = base[bo + v] + low[sq * V + v] + bias[v];
        if (x > best) best = x, at = v;
        sum += exp(tanh(x / p.f[0]) * p.f[0] - p.f[0]);  // (capped logits are at most the cap)
    }
    cv[sq * p.a[3] + gid.x] = best, ci[sq * p.a[3] + gid.x] = at, cs[sq * p.a[3] + gid.x] = sum;
}
KERNEL void mk_max2(constant P &p BUF(0), DEVICE const float *cv BUF(1), DEVICE const uint *ci BUF(2),
                    DEVICE uint *prev BUF(3), DEVICE uint *out BUF(4), DEVICE const float *cs BUF(5),
                    DEVICE float *conf BUF(6), uint gid TPG) {
    float best = -INFINITY, sum = 0.0f;
    uint at = 0;
    for (uint c = 0; c < p.a[3]; ++c) {
        if (cv[gid * p.a[3] + c] > best) best = cv[gid * p.a[3] + c], at = ci[gid * p.a[3] + c];
        sum += cs[gid * p.a[3] + c];
    }
    prev[gid] = at, out[gid * p.a[1] + p.a[2]] = at;
    conf[gid * p.a[1] + p.a[2]] = exp(tanh(best / p.f[0]) * p.f[0] - p.f[0]) / sum;
}

// ---- routing ----------------------------------------------------------------------------------
// expert e's rank by sigmoid(logit) + bias (ties: the lower index); the first k into idx.
// thread (e, row). a: E, k
KERNEL void route_rank(constant P &p BUF(0), DEVICE const float *lg BUF(1), DEVICE const float *bias BUF(2),
                       DEVICE uint *idx BUF(3), uint2 gid TPG) {
    const uint E = p.a[0], e = gid.x, row = gid.y;
    const float me = sigm(lg[row * E + e]) + bias[e];
    uint rank = 0;
    for (uint o = 0; o < E; ++o) {
        const float so = sigm(lg[row * E + o]) + bias[o];
        rank += (so > me || (so == me && o < e)) ? 1u : 0u;
    }
    if (rank < p.a[1]) idx[row * p.a[1] + rank] = e;
}

// wt[row][j] = score_j / sum of the chosen scores * route_scale: thread (j, row). a: E, k; f0: scale
KERNEL void route_wt(constant P &p BUF(0), DEVICE const float *lg BUF(1), DEVICE const uint *idx BUF(2),
                     DEVICE float *wt BUF(3), uint2 gid TPG) {
    const uint E = p.a[0], k = p.a[1], row = gid.y;
    float sum = 1e-20f;
    for (uint j = 0; j < k; ++j) sum += sigm(lg[row * E + idx[row * k + j]]);
    wt[row * k + gid.x] = sigm(lg[row * E + idx[row * k + gid.x]]) / sum * p.f[0];
}

// The (row, choice) pairs by expert, in four dispatches of short threads. An expert's tokens go in
// tiles of 16, its last ones in the smallest tile that holds them (12, 8, 4 or 2): a tile's kernel
// computes all its tokens, so a tile 9 of 16 full wastes as much as it uses. Items are [expert,
// first x row, first y row, count], by tile class in cnt[5] = {16, 12, 8, 4, 2}.
// xcount: cc[e][c] = pairs of chunk c (64 pairs) routed to e. thread (c, e). a: pairs, E, k, nch
KERNEL void xcount(constant P &p BUF(0), DEVICE const uint *idx BUF(1), DEVICE uint *cc BUF(2),
                   uint2 gid TPG) {
    uint n = 0;
    for (uint i = gid.x * 64; i < min(p.a[0], gid.x * 64 + 64); ++i) n += idx[i] == gid.y ? 1u : 0u;
    cc[gid.y * p.a[3] + gid.x] = n;
}
// xprefix: cc[e][c] <- the pairs of e before chunk c; tot[e]. thread (e)
KERNEL void xprefix(constant P &p BUF(0), DEVICE uint *cc BUF(1), DEVICE uint *tot BUF(2),
                    uint gid TPG) {
    uint run = 0;
    for (uint c = 0; c < p.a[3]; ++c) {
        const uint v = cc[gid * p.a[3] + c];
        cc[gid * p.a[3] + c] = run;
        run += v;
    }
    tot[gid] = run;
}
FN uint4 tiles_of(uint c) {  // {tiles of 16, class of the last tile (1..4 = 12, 8, 4, 2; 0 none), -, -}
    const uint rem = c % 16;
    uint n16 = c / 16, cls = 0;
    if (rem > 12) n16 += 1;
    else if (rem > 8) cls = 1;
    else if (rem > 4) cls = 2;
    else if (rem > 2) cls = 3;
    else if (rem > 0) cls = 4;
    return uint4(n16, cls, 0, 0);
}
// xstart: start[e], and e's items. thread (e)
KERNEL void xstart(constant P &p BUF(0), DEVICE const uint *tot BUF(1), DEVICE uint *start BUF(2),
                   DEVICE uint *it16 BUF(3), DEVICE uint *it12 BUF(4), DEVICE uint *it8 BUF(5),
                   DEVICE uint *it4 BUF(6), DEVICE uint *it2 BUF(7), DEVICE uint *cnt BUF(8),
                   uint gid TPG) {
    uint st = 0, b16 = 0, b12 = 0, b8 = 0, b4 = 0, b2 = 0;
    for (uint e = 0; e < gid; ++e) {
        const uint4 t = tiles_of(tot[e]);
        st += tot[e], b16 += t.x;
        b12 += t.y == 1 ? 1u : 0u, b8 += t.y == 2 ? 1u : 0u, b4 += t.y == 3 ? 1u : 0u, b2 += t.y == 4 ? 1u : 0u;
    }
    start[gid] = st;
    const uint c = tot[gid];
    const uint4 t = tiles_of(c);
    uint s = st;
    for (uint f = 0; f < t.x; ++f) {
        const uint m = min(16u, st + c - s);
        it16[4 * (b16 + f)] = gid, it16[4 * (b16 + f) + 1] = s, it16[4 * (b16 + f) + 2] = s, it16[4 * (b16 + f) + 3] = m;
        s += m;
    }
    const uint m = st + c - s;
    if (t.y == 1) it12[4 * b12] = gid, it12[4 * b12 + 1] = s, it12[4 * b12 + 2] = s, it12[4 * b12 + 3] = m;
    if (t.y == 2) it8[4 * b8] = gid, it8[4 * b8 + 1] = s, it8[4 * b8 + 2] = s, it8[4 * b8 + 3] = m;
    if (t.y == 3) it4[4 * b4] = gid, it4[4 * b4 + 1] = s, it4[4 * b4 + 2] = s, it4[4 * b4 + 3] = m;
    if (t.y == 4) it2[4 * b2] = gid, it2[4 * b2 + 1] = s, it2[4 * b2 + 2] = s, it2[4 * b2 + 3] = m;
    if (gid + 1 == p.a[1]) {
        cnt[0] = b16 + t.x, cnt[1] = b12 + (t.y == 1 ? 1u : 0u), cnt[2] = b8 + (t.y == 2 ? 1u : 0u);
        cnt[3] = b4 + (t.y == 3 ? 1u : 0u), cnt[4] = b2 + (t.y == 4 ? 1u : 0u);
    }
}
// xslot: slot_of[pair], prow[slot] = the pair's row. thread (pair)
KERNEL void xslot(constant P &p BUF(0), DEVICE const uint *idx BUF(1), DEVICE const uint *cc BUF(2),
                  DEVICE const uint *start BUF(3), DEVICE uint *slot_of BUF(4), DEVICE uint *prow BUF(5),
                  uint gid TPG) {
    const uint e = idx[gid], c = gid / 64;
    uint rank = 0;
    for (uint i = c * 64; i < gid; ++i) rank += idx[i] == e ? 1u : 0u;
    const uint s = start[e] + cc[e * p.a[3] + c] + rank;
    slot_of[gid] = s, prow[s] = gid / p.a[2];
}

// a few rows: every pair an item of its own, in pair order (x13 reads the row's x, x2 the pair's
// GLU output). thread (pair). a: k
KERNEL void pairs(constant P &p BUF(0), DEVICE const uint *idx BUF(1), DEVICE uint *ita BUF(2),
                  DEVICE uint *itb BUF(3), uint gid TPG) {
    ita[4 * gid] = idx[gid], ita[4 * gid + 1] = gid / p.a[0], ita[4 * gid + 2] = gid, ita[4 * gid + 3] = 1;
    itb[4 * gid] = idx[gid], itb[4 * gid + 1] = gid, itb[4 * gid + 2] = gid, itb[4 * gid + 3] = 1;
}

// dst[i] = src[rows[i]] (activations): thread (j / 4, i). a: W
KERNEL void rowgather(constant P &p BUF(0), DEVICE const ACT4 *src BUF(1), DEVICE const uint *rows BUF(2),
                      DEVICE ACT4 *dst BUF(3), uint2 gid TPG) {
    const uint W4 = p.a[0] / 4;
    dst[gid.y * W4 + gid.x] = src[rows[gid.y] * W4 + gid.x];
}

// ---- experts ----------------------------------------------------------------------------------
// One thread per (row n of an expert's matrix, item): the row is read and decoded once for the
// item's tokens. NVFP4: a byte is two E2M1 codes (the even element in the low nibble), an e4m3
// scale per 16 values, a factor per expert. MXFP8: e4m3 values, 2^(s - 127) per 32. The _b forms
// read bytes (stacks not on a 4-byte boundary).
// a: K, rows, ldy, which count, a fixed item count (0: cnt[which])
TABLE float e2m1[16] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0};

#define XHEAD                                                                                              \
    if (gid.y >= (p.a[4] != 0 ? p.a[4] : cnt[p.a[3]])) return;                                             \
    const uint e = items[4 * gid.y], xs = items[4 * gid.y + 1], ys = items[4 * gid.y + 2], m = items[4 * gid.y + 3]; \
    const uint n = gid.x, K = p.a[0], row = e * p.a[1] + n, K4 = K / 4;                                    \
    float acc[TT];                                                                                         \
    for (uint t = 0; t < TT; ++t) acc[t] = 0.0f;
#define XARGS(WT)                                                                                          \
    constant P &p BUF(0), DEVICE const WT *w BUF(1), DEVICE const uchar *sc BUF(2),   \
    DEVICE const float *fac BUF(3), DEVICE const ACT4 *x BUF(4), DEVICE float *y BUF(5), \
    DEVICE const uint *items BUF(6), DEVICE const float *lut BUF(7), DEVICE const uint *cnt BUF(8), \
    uint2 gid TPG

KERNEL void xrows_nv(XARGS(uint)) {
    XHEAD
    const uint wo = row * (K / 8), so = row * (K / 16);
    for (uint b = 0; b < K / 16; ++b) {
        const float scale = lut[sc[so + b]];
        for (uint h = 0; h < 2; ++h) {
            uint c = w[wo + 2 * b + h];
            for (uint i = 0; i < 2; ++i) {
                // the products in the activations' type (the codes are exact in half), the block's
                // scale in float: folded into half weights it overflows (6 * 448 * x)
                const ACT4 wv = ACT4(float4(e2m1[c & 15u], e2m1[(c >> 4) & 15u], e2m1[(c >> 8) & 15u], e2m1[(c >> 12) & 15u]));
                c >>= 16;
                const uint xo = xs * K4 + 4 * b + 2 * h + i;
                for (uint t = 0; t < TT; ++t) {
                    const float4 pr = float4(wv * x[xo + t * K4]);
                    acc[t] += scale * ((pr.x + pr.y) + (pr.z + pr.w));
                }
            }
        }
    }
    const float f = fac[e];
    for (uint t = 0; t < m; ++t) y[(ys + t) * p.a[2] + n] = acc[t] * f;
}

KERNEL void xrows_mx(XARGS(uint)) {
    XHEAD
    const uint wo = row * (K / 4), so = row * (K / 32);
    for (uint b = 0; b < K / 32; ++b) {
        const float scale = exp2(float(sc[so + b]) - 127.0f);
        for (uint i = 0; i < 8; ++i) {
            const uint c = w[wo + 8 * b + i];
            const float4 wv = float4(lut[c & 255u], lut[(c >> 8) & 255u], lut[(c >> 16) & 255u], lut[c >> 24]) * scale;
            const uint xo = xs * K4 + 8 * b + i;
            for (uint t = 0; t < TT; ++t) acc[t] += dot(wv, float4(x[xo + t * K4]));
        }
    }
    for (uint t = 0; t < m; ++t) y[(ys + t) * p.a[2] + n] = acc[t] * fac[e];
}

KERNEL void xrows_nv_b(XARGS(uchar)) {
    XHEAD
    const uint wo = row * (K / 2), so = row * (K / 16);
    for (uint b = 0; b < K / 16; ++b) {
        const float scale = lut[sc[so + b]];
        for (uint i = 0; i < 4; ++i) {
            const uint b0 = w[wo + 8 * b + 2 * i], b1 = w[wo + 8 * b + 2 * i + 1];
            const float4 wv = float4(e2m1[b0 & 15u], e2m1[b0 >> 4], e2m1[b1 & 15u], e2m1[b1 >> 4]) * scale;
            const uint xo = xs * K4 + 4 * b + i;
            for (uint t = 0; t < TT; ++t) acc[t] += dot(wv, float4(x[xo + t * K4]));
        }
    }
    const float f = fac[e];
    for (uint t = 0; t < m; ++t) y[(ys + t) * p.a[2] + n] = acc[t] * f;
}

KERNEL void xrows_mx_b(XARGS(uchar)) {
    XHEAD
    const uint wo = row * K, so = row * (K / 32);
    for (uint b = 0; b < K / 32; ++b) {
        const float scale = exp2(float(sc[so + b]) - 127.0f);
        for (uint i = 0; i < 8; ++i) {
            const uint o = wo + 32 * b + 4 * i;
            const float4 wv = float4(lut[w[o]], lut[w[o + 1]], lut[w[o + 2]], lut[w[o + 3]]) * scale;
            const uint xo = xs * K4 + 8 * b + i;
            for (uint t = 0; t < TT; ++t) acc[t] += dot(wv, float4(x[xo + t * K4]));
        }
    }
    for (uint t = 0; t < m; ++t) y[(ys + t) * p.a[2] + n] = acc[t] * fac[e];
}

// gu [pairs][2 * I] (gate i, up i adjacent) -> act [pairs][I]: thread (i, pair). a: I; f0, f1: caps
KERNEL void glu(constant P &p BUF(0), DEVICE const float *gu BUF(1), DEVICE ACT *act BUF(2),
                uint2 gid TPG) {
    const uint I = p.a[0], i = gid.x, r = gid.y;
    const float g = gu[r * 2 * I + 2 * i], u = gu[r * 2 * I + 2 * i + 1];
    act[r * I + i] = ACT(tanh(g / p.f[0]) * p.f[0] * sigm(g) * (tanh(u / p.f[1]) * p.f[1]));
}

// out[row] = sum_j wt[row][j] * y2[the pair's slot]: thread (c / 4, row). a: H, k, identity slots
KERNEL void combine(constant P &p BUF(0), DEVICE const float4 *y2 BUF(1), DEVICE const float *wt BUF(2),
                    DEVICE const uint *slot_of BUF(3), DEVICE float4 *out BUF(4),
                    uint2 gid TPG) {
    const uint H4 = p.a[0] / 4, k = p.a[1], row = gid.y;
    float4 acc = float4(0.0f);
    for (uint j = 0; j < k; ++j) {
        const uint s = p.a[2] != 0 ? row * k + j : slot_of[row * k + j];
        acc += wt[row * k + j] * y2[s * H4 + gid.x];
    }
    out[row * H4 + gid.x] = acc;
}
