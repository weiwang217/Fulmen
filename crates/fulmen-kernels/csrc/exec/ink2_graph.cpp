// SPDX-License-Identifier: Apache-2.0
// ink2_graph.cpp - Inkling 2's step as dispatches of ink2_kernels.inc: the part of ink2_gpu.h that
// is the same for every device.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

#include "fulmen_kernels.h"
#include "ink2_gpu.h"

namespace fulmen {

// a float as fp16 bits, nearest even (as the device's __float2half_rn)
static uint16_t f16_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u, ex = (x >> 23) & 0xffu;
    uint32_t mn = x & 0x7fffffu;
    if (ex == 0xffu) return uint16_t(sign | 0x7c00u | (mn ? 0x200u : 0u));
    const int32_t e = int32_t(ex) - 127 + 15;
    if (e >= 31) return uint16_t(sign | 0x7c00u);
    if (e <= 0) {  // subnormal (or zero)
        if (e < -10) return uint16_t(sign);
        mn |= 0x800000u;
        const int sh = 14 - e;
        uint32_t hm = mn >> sh;
        const uint32_t rem = mn & ((1u << sh) - 1u), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (hm & 1u))) ++hm;
        return uint16_t(sign | hm);
    }
    uint32_t h = sign | (uint32_t(e) << 10) | (mn >> 13);
    const uint32_t rem = mn & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return uint16_t(h);
}

namespace {

using Buf = Ink2Gpu::Buf;
using PC = Ink2Gpu::PC;
using FB = Ink2Gpu::FB;
using LayerBufs = Ink2Gpu::LayerBufs;
using Stack = Ink2Gpu::Stack;

constexpr int kPad = 16;  // rows of padding after activations: a tile reads all its rows

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// ------------------------------------------------------------------------------------- the graph
struct Step {
    Step(Ink2Gpu *m_, const sk_step_plan &pl_, int64_t n, int64_t h, int64_t k) : m(m_), pl(pl_), N(n), H(h), K(k) {}
    Ink2Gpu *m;
    const sk_step_plan &pl;
    int64_t N, H, K;
    Buf rowinfo, segs, pt, tau;
    int64_t max_keys = 0;  // the longest context a row of the step sees
    int64_t max_seg = 0;   // the most rows a sequence has in the step
    // attntc's splits of the keys: about this many blocks, at least this many keys a split
    // (FULMEN_INK2_ATC_BLOCKS, FULMEN_INK2_ATC_KEYS)
    static int64_t env_or(const char *n, int64_t d) {
        const char *e = std::getenv(n);
        return e && *e ? std::atoll(e) : d;
    }
    int64_t atc_blocks = env_or("FULMEN_INK2_ATC_BLOCKS", 256), atc_keys = env_or("FULMEN_INK2_ATC_KEYS", 128);
    bool gm_on = env_or("FULMEN_INK2_GATES_MAT", 1) != 0;  // gates_mat (FULMEN_INK2_GATES_MAT=0: a gate's chain at a time)
    // convmix for steps whose sequences have at most this many rows (FULMEN_INK2_CONVMIX_ROWS)
    int64_t cm_max = [] {
        const char *e = std::getenv("FULMEN_INK2_CONVMIX_ROWS");
        return e && *e ? std::atoll(e) : 4;
    }();
    bool drafts = false;   // a sequence has two rows or more: they may end in drafts
    Buf taps, ident;        // with a draft head: the features [N][4][H] of the step's rows; 0 .. N - 1
    int exec_i = 0;        // visits run so far
    Buf ends;               // the rows that end a cache page (kept for the prefix cache)
    int64_t n_ends = 0;
    Buf rng;                // FULMEN_INK2_RANGE: the stream's largest |h| after each visit
    Buf chk;                // FULMEN_INK2_ATTNPF_CHECK: attnpf against attntc, by visit

    const sk_ink2_dims &d() const { return m->M.d; }
    size_t asz() const { return m->asz; }

    // attention by attntc (decode rows, drafts and prompt chunks on tensor cores), and its splits of
    // the keys (FULMEN_INK2_ATC_SEG: segments of up to this many rows only, the rest on the matrix
    // path: 16 was the old default; prompt chunks on attntc took a 2.7k-token prompt's first token
    // 743 -> 509 ms, and later 12k / 20k-token ones 4055 / 8309 -> 1836 / 3237 ms)
    int64_t atc_seg = env_or("FULMEN_INK2_ATC_SEG", int64_t(1) << 40);
    bool attn_tc(const Ink2GpuLayer &L) const {
        return m->has("attntc") && L.d == 128 && d().d_rel == 16 && L.hq / L.hk <= 16 && m->kvsz == 2 && max_seg <= atc_seg;
    }
    int64_t atc_splits(const Ink2GpuLayer &L) const {
        const int64_t G = L.hq / L.hk, RT = 16 / G, MT = (max_seg + RT - 1) / RT, units = int64_t(pl.n_segs) * L.hk * MT;
        const int64_t keys = !L.sliding ? max_keys : std::min<int64_t>(max_keys, d().window + max_seg);
        return std::max<int64_t>(1, std::min<int64_t>((atc_blocks + units - 1) / units, (keys + atc_keys - 1) / atc_keys));
    }
    // A step whose launches follow from this key alone (the tables and inputs are uploaded before
    // them), so a recording of one replays for another with the same key; empty: none such
    // (FULMEN_INK2_GRAPH_ROWS: steps of up to this many rows, 0 none)
    std::vector<int64_t> graph_key() const {
        static const int64_t most = env_or("FULMEN_INK2_GRAPH_ROWS", 64);
        std::vector<int64_t> k;
        if (N > most || max_seg > 16 || !sconv_fused() || (n_ends > 0 && !tails_fused())) return k;
        k = {N, pl.n_rows, pl.n_segs, drafts, n_ends};
        for (const Ink2GpuLayer &L : m->M.layers) {
            if (!attn_tc(L)) return {};
            k.push_back(atc_splits(L));
        }
        for (int i = 0; i < pl.n_segs; ++i) k.push_back(pl.segs[3 * i + 2]);
        return k;
    }

    // y [N][rows] = x [N][cols] W^T
    void gemm(const void *w, int64_t rows, int64_t cols, Buf x, Buf y, int64_t n, float cap = 0.0f) {
        PC p;
        p.a[0] = uint32_t(cols), p.a[1] = uint32_t(rows), p.a[2] = uint32_t(n), p.f[0] = cap;
        const auto q = m->w8.find(w);
        const bool w8 = q != m->w8.end();
        Buf W = w8 ? m->ref(q->second.first, size_t(rows * cols)) : m->ref(w, size_t(rows * cols) * 2);
        Buf sc = w8 ? m->ref(q->second.second, size_t(rows) * 4) : W;
        if (m->dense(W, w8, sc, rows, cols, x, y, n, cap)) {
            if (m->per_kernel) {  // (by shape: FULMEN_INK2_PROF=3)
                char label[64];
                std::snprintf(label, sizeof label, "%s %lldx%lld n%lld", w8 ? "dense8" : "dense", static_cast<long long>(rows),
                              static_cast<long long>(cols), static_cast<long long>(n));
                m->ran(label);
            } else {
                m->ran(w8 ? "dense8" : "dense");
            }
            return;
        }
        if (n == 1 || (n <= 64 && rows < 16384)) {
            // a few tiles: chunks of the columns, then their sums. (For a lone row, one thread a
            // whole matrix row was 10% slower even for the 3072-row matrices; for 2 to 64 rows the
            // unchunked tiles ran at a third of their rate. The output head has rows enough.)
            const int t = n == 1 ? 1 : n <= 2 ? 2 : n <= 4 ? 4 : n <= 8 ? 8 : n <= 12 ? 12 : 16;
            const int64_t nc = (cols + 255) / 256, tiles = (n + t - 1) / t;
            Buf part = m->sb("gemm_part", size_t(tiles * rows * nc * t) * 4);
            p.a[1] = uint32_t(nc), p.a[2] = uint32_t(rows), p.a[3] = uint32_t(rows);
            if (w8) m->run("gemmc8", t, p, {W, x, part, sc}, size_t(rows), size_t(nc), size_t(tiles));
            else m->run("gemmc", t, p, {W, x, part}, size_t(rows), size_t(nc), size_t(tiles));
            m->run("gsumt", t, p, {part, y}, size_t(rows), size_t(n));
            return;
        }
        if (w8) m->run("gemm8", 16, p, {W, x, y, sc}, size_t(rows), size_t((n + 15) / 16));
        else m->run("gemm", 16, p, {W, x, y}, size_t(rows), size_t((n + 15) / 16));
    }

    Buf vec(const float *p, int64_t n) { return m->ref(p, size_t(n) * 4); }

    Buf ss(Buf x, const char *name) {
        const int64_t nc = (H + 255) / 256;
        Buf part = m->sb(name, size_t(N * nc) * 4);
        PC p;
        p.a[0] = uint32_t(H), p.a[1] = uint32_t(nc);
        m->run("sspart", 0, p, {x, part}, size_t(nc), size_t(N));
        return part;
    }

    // x normalised with gain w, as activations
    void rms(Buf x, const float *w, Buf out) {
        if (m->has("norm")) {  // {x, w, y}; a: H, y as fp16; f0: eps. A block a row.
            PC p;
            p.a[0] = uint32_t(H), p.a[1] = out.h16, p.f[0] = d().rms_eps;
            m->run("norm", 0, p, {x, vec(w, H), out}, size_t(H / 4), size_t(N));
            return;
        }
        Buf part = ss(x, "rms_part");
        PC p;
        p.a[0] = uint32_t(H), p.a[1] = uint32_t((H + 255) / 256), p.f[0] = d().rms_eps;
        m->run("rms_act", 0, p, {x, part, vec(w, H), out}, size_t(H / 4), size_t(N));
    }

    std::vector<FB> ares(const float *queries, int nq, const std::vector<FB> &blocks, const FB &partial) {
        const int64_t n = int64_t(blocks.size()) + 1, nc = (H + 255) / 256;
        std::vector<Buf> src;
        for (const FB &b : blocks) src.push_back(*b);
        src.push_back(*partial);
        while (src.size() < 6) src.push_back(src.back());
        std::vector<FB> out;
        for (int i = 0; i < nq; ++i) out.push_back(m->take());
        PC p;
        p.a[0] = uint32_t(H), p.a[1] = uint32_t(n), p.a[2] = uint32_t(nq), p.a[3] = uint32_t(nc);
        p.f[0] = 1.0f / std::sqrt(float(H));
        if (aresb()) {  // the same, a warp to a row (prompt chunks): a[3] the rows
            PC pb = p;
            pb.a[3] = uint32_t(N);
            m->run("aresb", 0, pb,
                {vec(queries, nq * H), src[0], src[1], src[2], src[3], src[4], src[5], *out[0], *out[size_t(std::min(1, nq - 1))],
                 *out[size_t(std::min(2, nq - 1))], *out[size_t(std::min(3, nq - 1))]},
                256, size_t((N + 7) / 8));
            return out;
        }
        if (m->has("ares")) {  // the three below in one: {queries, 6 sources, 4 outputs}. Four blocks a row.
            m->run("ares", 0, p,
                {vec(queries, nq * H), src[0], src[1], src[2], src[3], src[4], src[5], *out[0], *out[size_t(std::min(1, nq - 1))],
                 *out[size_t(std::min(2, nq - 1))], *out[size_t(std::min(3, nq - 1))]},
                size_t((H / 4 + 3) / 4), size_t(4 * N));
            return out;
        }
        Buf part = m->sb("ares_part", size_t(N * n * nc) * 5 * 4), wts = m->sb("ares_wts", size_t(N * nq) * 8 * 4);
        m->run("ares_part", 0, p, {vec(queries, nq * H), part, src[0], src[1], src[2], src[3], src[4], src[5]}, size_t(nc),
            size_t(N * n));
        m->run("ares_wts", 0, p, {part, wts}, size_t(nq), size_t(N));
        m->run("ares_mix", 0, p,
            {wts, src[0], src[1], src[2], src[3], src[4], src[5], *out[0], *out[size_t(std::min(1, nq - 1))],
             *out[size_t(std::min(2, nq - 1))], *out[size_t(std::min(3, nq - 1))]},
            size_t(H / 4), size_t(N));
        return out;
    }

    // Gates which[0 .. n) of a layer visit (independent of one another), when the device has its own
    // two kernels for a gate (gatedn: the norms and the down matrix, a block to a row of it; gateup:
    // the forget and gain matrices and the mix, a thread to a row): each kernel once for all
    // of them. False: it has not (or the step has too many rows for them), and nothing was dispatched.
    bool gates(const Ink2GpuLayer &L, const int *which, int n, const FB *hs, const FB *msgs, FB *outs) {
        const int64_t R = d().gate_rank;
        if (!m->has("gatedn") || !m->has("gateup") || N > 16 || R > 64 || R % 8 || H % 4) return false;
        static const char *const names[4] = {"gate_g0", "gate_g1", "gate_g2", "gate_g3"};
        Buf g[4];
        for (int i = 0; i < n; ++i) g[i] = m->sb(names[i], size_t(N * R) * 4), outs[i] = m->take();
        PC p;
        p.a[0] = uint32_t(H), p.a[1] = uint32_t(R), p.a[2] = uint32_t(N), p.f[0] = d().rms_eps;
        m->batch(true);
        for (int i = 0; i < n; ++i)
            m->run("gatedn", 0, p, {*hs[i], *msgs[i], m->ref(L.c_down[which[i]], size_t(R * 2 * H) * 2), g[i]}, 256, size_t(R));
        m->batch(false), m->batch(true);
        for (int i = 0; i < n; ++i)
            m->run("gateup", 0, p,
                {g[i], m->ref(L.c_forget[which[i]], size_t(H * R) * 2), m->ref(L.c_gain[which[i]], size_t(H * R) * 2), *hs[i], *msgs[i],
                 *outs[i]},
                128, size_t((H + 127) / 128));
        m->batch(false);
        return true;
    }

    // ares whose outputs only the norms read: the device's aresn writes them normalised (gains[i],
    // into outs[i]) in the same block. False: it has none, and nothing was dispatched.
    bool ares_norm(const float *queries, int nq, const std::vector<FB> &blocks, const FB &partial, const float *const *gains,
                   const Buf *outs) {
        if (!m->has("aresn") || H / 4 > 4 * 1024 || blocks.empty()) return false;
        const int64_t n = int64_t(blocks.size()) + 1;
        std::vector<Buf> src;
        for (const FB &b : blocks) src.push_back(*b);
        src.push_back(*partial);
        while (src.size() < 6) src.push_back(src.back());
        PC p;
        p.a[0] = uint32_t(H), p.a[1] = uint32_t(n), p.a[2] = uint32_t(nq), p.f[0] = 1.0f / std::sqrt(float(H)), p.f[1] = d().rms_eps;
        auto o = [&](int i) { return outs[std::min(i, nq - 1)]; };
        auto g = [&](int i) { return vec(gains[std::min(i, nq - 1)], H); };
        const bool b1 = aresb();  // (a warp a row, 8 rows a block: aresnb; a[3] the rows, a[4] fp16 outputs)
        p.a[3] = uint32_t(N), p.a[4] = outs[0].h16;
        m->run(b1 ? "aresnb" : "aresn", 0, p,
            {vec(queries, nq * H), src[0], src[1], src[2], src[3], src[4], src[5], o(0), o(1), o(2), o(3), g(0), g(1), g(2), g(3)},
            b1 ? size_t(256) : size_t((H / 4 + 3) / 4), b1 ? size_t((N + 7) / 8) : size_t(4 * N));  // (else four blocks a row)
        return true;
    }
    // ares / aresn a warp to a row: steps of at least FULMEN_INK2_ARESB_ROWS rows (64)
    bool aresb() const {
        static const int64_t from = env_or("FULMEN_INK2_ARESB_ROWS", 64);
        return N >= from && m->has("aresb") && m->has("aresnb");
    }
    // A step's GEMM inputs as fp16 rows, written so by their producers (norm, aresn / aresnb, convmix,
    // gatecat, gatefn, attntc's xo) for the device's fp16 products: the same numbers (dense rounded them
    // to fp16 itself), without its conversion pass. Steps of at least dense16_rows() rows (its cuBLAS
    // products; FULMEN_INK2_XH=0 none).
    bool xh() const {
        const int64_t from = m->dense16_rows();
        return from > 0 && N >= from && m->has("norm") && m->has("gatecat") && m->has("gatefn") && m->has("aresn");
    }
    Buf h16(Buf b, bool on) const {
        b.h16 = on;
        return b;
    }

    // The gates' matrix path for n of them at once (steps of more rows than gatedn takes): each phase
    // one batch for all of them (gatecat one launch; the down, then the forget and gain products
    // batched, which the device runs as one batched GEMM a shape: at 32 rows a visit's three q / k / v
    // gates were three chains of ~7 kernels each). toact is a copy where activations are f32 (skipped).
    // False: not taken (nothing dispatched).
    // gains, normed: the outputs normalised with their gains into normed[i] (gatefn: the blend and
    // the norm in one launch for all; outs is then not written)
    bool gates_mat(const Ink2GpuLayer &L, const int *which, int n, const FB *hs, const FB *msgs, FB *outs,
                   const float *const *gains = nullptr, const Buf *normed = nullptr) {
        const int64_t R = d().gate_rank, nc = (H + 255) / 256;
        if (!m->has("gatecat") || N < 2 || R % 4 || n > 4 || n < 1) return false;
        static const char *const ng[4] = {"gm_g0", "gm_g1", "gm_g2", "gm_g3"}, *const nk[4] = {"gm_cat0", "gm_cat1", "gm_cat2", "gm_cat3"};
        static const char *const na[4] = {"gm_ga0", "gm_ga1", "gm_ga2", "gm_ga3"}, *const nf[4] = {"gm_f0", "gm_f1", "gm_f2", "gm_f3"};
        static const char *const nn[4] = {"gm_n0", "gm_n1", "gm_n2", "gm_n3"};
        Buf g[4], cat[4], ga[4], f[4], gn[4];
        const bool copy = asz() != 4;  // (toact converts f32 to the activations' type)
        for (int i = 0; i < n; ++i) {
            g[i] = m->sb(ng[i], size_t(N * R) * 4), cat[i] = m->sb(nk[i], size_t(N + kPad) * size_t(2 * H) * asz());
            ga[i] = copy ? m->sb(na[i], size_t(N + kPad) * size_t(R) * asz()) : g[i];
            f[i] = m->sb(nf[i], size_t(N * H) * 4), gn[i] = m->sb(nn[i], size_t(N * H) * 4);
            if (!normed) outs[i] = m->take();
        }
        PC p;
        const bool ch = xh();  // (cat as fp16: only c_down reads it)
        for (int i = 0; i < n; ++i) cat[i].h16 = ch;
        p.a[0] = uint32_t(H), p.a[1] = uint32_t(nc), p.a[2] = ch, p.f[0] = d().rms_eps;
        m->batch(true);
        for (int i = 0; i < n; ++i) m->run("gatecat", 0, p, {*hs[i], *msgs[i], cat[i]}, size_t(H / 4), size_t(N));
        m->batch(false);
        m->batch(true);
        for (int i = 0; i < n; ++i) gemm(L.c_down[which[i]], R, 2 * H, cat[i], g[i], N);
        m->batch(false);
        if (copy) {
            PC t;
            t.a[0] = uint32_t(R);
            for (int i = 0; i < n; ++i) m->run("toact", 0, t, {g[i], ga[i]}, size_t(R / 4), size_t(N));
        }
        m->batch(true);
        for (int i = 0; i < n; ++i) gemm(L.c_forget[which[i]], H, R, ga[i], f[i], N), gemm(L.c_gain[which[i]], H, R, ga[i], gn[i], N);
        m->batch(false);
        if (normed) {
            PC q;
            q.a[0] = uint32_t(H), q.a[1] = normed[0].h16, q.f[0] = d().rms_eps;  // (a[1]: the outputs as fp16)
            m->batch(true);
            for (int i = 0; i < n; ++i) m->run("gatefn", 0, q, {f[i], gn[i], *hs[i], *msgs[i], vec(gains[i], H), normed[i]}, size_t(H / 4), size_t(N));
            m->batch(false);
            return true;
        }
        p.a[1] = uint32_t(R);
        for (int i = 0; i < n; ++i) m->run("gate_fin", 0, p, {f[i], gn[i], *hs[i], *msgs[i], *outs[i]}, size_t(H / 4), size_t(N));
        return true;
    }

    FB gate(const Ink2GpuLayer &L, int which, const FB &h, const FB &msg) {
        FB fused;
        if (gates(L, &which, 1, &h, &msg, &fused)) return fused;
        if (gm_on && gates_mat(L, &which, 1, &h, &msg, &fused)) return fused;
        const int64_t R = d().gate_rank, nc = (H + 255) / 256;
        Buf g = m->sb("gate_g", size_t(N * R) * 4);
        Buf cat = m->sb("gate_cat", size_t(N + kPad) * size_t(2 * H) * asz());
        FB out = m->take();
        PC p;
        p.a[0] = uint32_t(H), p.a[1] = uint32_t(nc), p.a[2] = 0, p.f[0] = d().rms_eps;
        const bool own = m->has("gatecat");  // the two sums of squares and gate_cat: {h, msg, cat}. A block a row.
        if (own) {
            m->run("gatecat", 0, p, {*h, *msg, cat}, size_t(H / 4), size_t(N));
        } else {
            Buf hp = ss(*h, "gate_hp"), mp = ss(*msg, "gate_mp");
            m->run("gate_cat", 0, p, {*h, *msg, hp, mp, cat}, size_t(H / 4), size_t(N));
        }
        gemm(L.c_down[which], R, 2 * H, cat, g, N);
        p.a[1] = uint32_t(R);
        // (gate_mix walks a thread down the rank: where the device has kernels of its own, a lone
        // row's gates are matrices too)
        if ((N > 1 || own) && R % 4 == 0) {  // the two gates as matrices over the step's rows
            Buf ga = m->sb("gate_ga", size_t(N + kPad) * size_t(R) * asz()), f = m->sb("gate_f", size_t(N * H) * 4);
            Buf gn = m->sb("gate_gn", size_t(N * H) * 4);
            PC t;
            t.a[0] = uint32_t(R);
            m->run("toact", 0, t, {g, ga}, size_t(R / 4), size_t(N));
            m->batch(true);
            gemm(L.c_forget[which], H, R, ga, f, N), gemm(L.c_gain[which], H, R, ga, gn, N);
            m->batch(false);
            m->run("gate_fin", 0, p, {f, gn, *h, *msg, *out}, size_t(H / 4), size_t(N));
        } else {
            m->run("gate_mix", 0, p,
                {m->ref(L.c_forget[which], size_t(H * R) * 2), m->ref(L.c_gain[which], size_t(H * R) * 2), g, *h, *msg, *out},
                size_t(H), size_t(N));
        }
        return out;
    }

    // a gate, then its output normalised with gain w into out (in one where gates_mat and gatefn take it)
    void gate_norm(const Ink2GpuLayer &L, int which, const FB &h, const FB &msg, const float *w, Buf out) {
        FB fused;
        if (gates(L, &which, 1, &h, &msg, &fused)) {
            rms(*fused, w, out);
            return;
        }
        if (gm_on && m->has("gatefn") && gates_mat(L, &which, 1, &h, &msg, &fused, &w, &out)) return;
        rms(*gate(L, which, h, msg), w, out);
    }

    // state `which` of a visit: 0 keys, 1 values, 2 attention output, 3 mlp output
    uint32_t state_off(int vis, int which, int64_t Ck) const {
        const int64_t K1 = K - 1;
        const int64_t off[4] = {0, Ck * K1, 2 * Ck * K1, 2 * Ck * K1 + H * K1};
        return uint32_t(m->M.vis_off[size_t(vis)] + off[which]);
    }

    // the device's sconvh (sconv, hist_save and hist_update in one: a thread takes a sequence's rows
    // in turn) for steps whose sequences have few rows
    bool sconv_fused() const { return m->has("sconvh") && max_seg <= 32 && K <= 8; }
    // ... which also saves the tails of the pages the step ends (tail_save; at most 4 a segment)
    bool tails_fused() const { return sconv_fused() && m->M.o.page >= 8; }

    // The device's convmix: the hidden stream's convolution (as sconv: x, y, add, kx) and then the
    // AttnRes mix of [blocks..., y] with queries (nq <= 3) into outs, each normalised with its gain
    // when norm (ares_norm), else as they are (ares). For steps whose sequences have few rows (a
    // cluster takes a segment's rows in turn). False: not taken, nothing dispatched.
    bool convmix(Buf x, Buf y, const float *taps, int vis, int which, int64_t Ck, Buf add, int64_t kx, const float *queries, int nq,
                 const std::vector<FB> &blocks, const float *const *gains, const Buf *outs, bool norm) {
        if (!m->has("convmix") || !sconv_fused() || K > 4 || kx > 8 || max_seg > cm_max || (n_ends > 0 && !tails_fused()) || nq < 1 || nq > 3 ||
            blocks.size() > 5 || H / 4 > 4 * 1024 || H % 4)
            return false;
        PC p = p2(H, vis, which, Ck);  // a: C, K, slot stride, state offset
        const int64_t rows = K - 1 + m->M.undo_rows;
        p.a[4] = add.ok(), p.a[5] = drafts, p.a[6] = uint32_t(m->M.undo_stride), p.a[7] = uint32_t(int64_t(p.a[3]) / (K - 1) * rows);
        p.a[8] = uint32_t(m->M.undo_rows), p.a[9] = uint32_t(kx), p.a[10] = uint32_t(n_ends > 0 ? n_ends : 0);
        p.a[11] = uint32_t(blocks.size()), p.a[12] = uint32_t(nq), p.a[13] = norm, p.a[14] = norm && outs[0].h16;  // (a[14]: fp16 mixes)
        p.f[0] = 1.0f / std::sqrt(float(K + 1)), p.f[1] = 1.0f / std::sqrt(float(H)), p.f[2] = d().rms_eps;
        Buf conv = m->ref(m->M.conv, 4), undo = drafts ? m->ref(m->M.undo, 4) : conv;
        const bool tl = n_ends > 0;
        auto blk = [&](size_t i) { return blocks.empty() ? y : *blocks[std::min(i, blocks.size() - 1)]; };
        auto out = [&](int i) { return outs[std::min(i, nq - 1)]; };
        auto gain = [&](int i) { return norm ? vec(gains[std::min(i, nq - 1)], H) : y; };
        // (convmix1: one query, half the registers; convmix1g: its mix's norm from the first sums' Gram
        // matrix, a cluster barrier fewer a row: 32 rows 14.92 -> 14.72 ms, 8 rows 9.38 -> 9.46)
        const bool gram = nq == 1 && pl.n_segs >= 16 && m->has("convmix1g");
        m->run(nq == 1 ? (gram ? "convmix1g" : "convmix1") : "convmix", 0, p,
            {x, y, vec(taps, K * H), add.ok() ? add : x, conv, segs, undo, tl ? ends : x, tl ? m->ref(m->M.tails, 4) : x,
             vec(queries, nq * H), blk(0), blk(1), blk(2), blk(3), blk(4), out(0), out(1), out(2), gain(0), gain(1), gain(2)},
            size_t((H / 4 + 3) / 4), size_t(4 * pl.n_segs));
        return true;
    }

    // phase 1: what reads the history before the step changes it (tail_save); 2: the rest. (With
    // the fused kernel, two convolutions' phases 1 then their phases 2 batch the latter.)
    // kx > 0 (the fused kernel only, no tail_save this step): x holds kx rows a row, summed in order
    // pool (the fused kernel only): the attention's keys (pmode 1, f the clip) or values (2, f the eps)
    // also into the half cache, as kvput puts them
    void sconv(Buf x, Buf y, const float *taps, Buf dyn, int heads, int vis, int which, int64_t C, int64_t Ck, Buf add, int phase = 3,
               int64_t kx = 0, Buf pool = Buf(), int pmode = 0, float pf = 0.0f) {
        if (kx && (!sconv_fused() || (n_ends > 0 && !tails_fused()))) {
            m->failed = true, m->why = "an unsummed convolution input without the fused kernel";
            return;
        }
        if (sconv_fused()) {
            if ((phase & 1) && n_ends > 0 && !tails_fused())
                m->run("tail_save", 0, p2(C, vis, which, Ck), {x, m->ref(m->M.conv, 4), ends, m->ref(m->M.tails, 4)}, size_t(C / 4),
                    size_t(n_ends));
            if (!(phase & 2)) return;
            PC p = p2(C, vis, which, Ck);  // a: C, K, slot stride, state offset
            p.a[4] = p.a[2], p.a[5] = p.a[3];
            p.a[2] = dyn.ok(), p.a[3] = uint32_t(std::max(1, heads)), p.a[6] = add.ok(), p.a[7] = drafts;
            const int64_t rows = K - 1 + m->M.undo_rows;
            p.a[8] = uint32_t(m->M.undo_stride), p.a[9] = uint32_t(int64_t(p.a[5]) / (K - 1) * rows), p.a[10] = uint32_t(m->M.undo_rows);
            p.a[11] = uint32_t(kx);
            p.f[0] = 1.0f / std::sqrt(float(dyn.ok() ? 2 * K + 1 : K + 1));
            Buf conv = m->ref(m->M.conv, 4), undo = drafts ? m->ref(m->M.undo, 4) : conv;
            const size_t nch = size_t((C / 4 + 127) / 128);
            if (pool.ok()) {
                p.a[12] = uint32_t(pmode), p.a[13] = uint32_t(m->M.o.page), p.a[14] = uint32_t(m->M.o.max_pages_per_seq);
                p.a[15] = uint32_t(C / 128), p.f[1] = pf;
            }
            const bool tl = tails_fused() && n_ends > 0;
            if (tl) p.f[2] = float(n_ends);
            m->run("sconvh", 0, p,
                {x, y, vec(taps, K * C), dyn.ok() ? dyn : x, add.ok() ? add : x, conv, segs, undo, pool.ok() ? pool : x, rowinfo, pt,
                 tl ? ends : x, tl ? m->ref(m->M.tails, 4) : x},
                128, size_t(pl.n_segs) * nch);
            return;
        }
        if (!(phase & 2)) return;  // (the kernels below in order, in phase 2)
        PC p;
        p.a[0] = uint32_t(C), p.a[1] = uint32_t(K), p.a[2] = dyn.ok(), p.a[3] = uint32_t(std::max(1, heads));
        p.a[4] = uint32_t(m->M.vis_off.back()), p.a[5] = state_off(vis, which, Ck), p.a[6] = add.ok();
        p.f[0] = 1.0f / std::sqrt(float(dyn.ok() ? 2 * K + 1 : K + 1));
        Buf conv = m->ref(m->M.conv, 4);
        m->run("sconv", 0, p, {x, y, vec(taps, K * C), dyn.ok() ? dyn : x, add.ok() ? add : x, conv, rowinfo}, size_t(C / 4),
            size_t(N));
        if (n_ends > 0)
            m->run("tail_save", 0, p2(C, vis, which, Ck), {x, conv, ends, m->ref(m->M.tails, 4)}, size_t(C / 4),
                size_t(n_ends));
        if (drafts) {
            PC u = p2(C, vis, which, Ck);
            const int64_t rows = K - 1 + m->M.undo_rows;
            u.a[4] = uint32_t(m->M.undo_stride), u.a[5] = uint32_t(int64_t(u.a[3]) / (K - 1) * rows), u.a[6] = uint32_t(m->M.undo_rows);
            // histsave: hist_save, a block to (segment, saved row)
            if (m->has("histsave")) m->run("histsave", 0, u, {x, conv, segs, m->ref(m->M.undo, 4)}, size_t(C / 4), size_t(pl.n_segs * rows));
            else m->run("hist_save", 0, u, {x, conv, segs, m->ref(m->M.undo, 4)}, size_t(C / 4), size_t(pl.n_segs));
        }
        m->run("hist_update", 0, p2(C, vis, which, Ck), {x, conv, segs}, size_t(C / 4), size_t(pl.n_segs));
    }
    PC p2(int64_t C, int vis, int which, int64_t Ck) const {
        PC p;
        p.a[0] = uint32_t(C), p.a[1] = uint32_t(K), p.a[2] = uint32_t(m->M.vis_off.back()), p.a[3] = state_off(vis, which, Ck);
        return p;
    }

    // the attention's output before `o`, as activations in xo [N][Cq]
    void attention(const Ink2GpuLayer &L, int vis, Buf xq, Buf xk, Buf xv, Buf xo) {
        const int64_t Hq = L.hq, Hk = L.hk, D = L.d, G = Hq / Hk, Cq = Hq * D, Ck = Hk * D, dr = d().d_rel, ext = L.extent;
        const bool full = !L.sliding;
        Buf q = m->sb("q", size_t(N * Cq) * 4), og = m->sb("og", size_t(N * Cq) * 4), k = m->sb("k", size_t(N * Ck) * 4);
        Buf v = m->sb("v", size_t(N * Ck) * 4), rel = m->sb("rel", size_t(N * Hq * dr) * 4), sink = m->sb("sink", size_t(N * Hq) * 4);
        Buf kc = m->sb("kc", size_t(N * Ck) * 4), vc = m->sb("vc", size_t(N * Ck) * 4);
        Buf qh = m->sb("qh", size_t(Hk * N * G + kPad) * size_t(D) * asz());
        Buf dk, dv;
        m->batch(true);
        gemm(L.q, Cq, H, xq, q, N), gemm(L.og, Cq, H, xq, og, N), gemm(L.k, Ck, H, xk, k, N), gemm(L.v, Ck, H, xv, v, N);
        gemm(L.rel, Hq * dr, H, xq, rel, N), gemm(L.sink, Hq, H, xq, sink, N);
        if (full) {
            dk = m->sb("dk", size_t(N * Hk * K) * 4), dv = m->sb("dv", size_t(N * Hk * K) * 4);
            gemm(L.k_wp, Hk * K, H, xk, dk, N), gemm(L.v_wp, Hk * K, H, xv, dv, N);
        }
        m->batch(false);
        m->mark("attention: matrices");
        PC p;
        p.a[0] = uint32_t(D), p.a[1] = uint32_t(G), p.a[2] = uint32_t(Hq), p.a[3] = uint32_t(N), p.a[4] = full, p.f[0] = d().qk_clip;
        // headclip: qpost and relpost a thread to 4 elements, a block a row: {in, scales, tau, out};
        // a: width of a head, G, Hq, N, use tau, in place; f0: clip
        // attntc (below) scales and clips the queries and relative states itself
        const bool tc = attn_tc(L);
        const bool hc = m->has("headclip") && Cq / 4 <= 1024 && Hq * dr / 4 <= 1024;
        if (tc) {
        } else if (hc) {
            PC h;
            h.a[0] = uint32_t(D), h.a[1] = uint32_t(G), h.a[2] = uint32_t(Hq), h.a[3] = uint32_t(N), h.a[4] = full, h.f[0] = d().qk_clip;
            // (one launch when a head's two widths give blocks of one size; else two)
            m->batch(true);
            // (a block's threads past its heads do nothing: the two with the same threads, one launch)
            const size_t th = size_t(std::max(Cq, Hq * dr) / 4);
            m->run("headclip", 0, h, {q, vec(L.q_scale, Cq), tau, qh}, th, size_t(N));
            h.a[0] = uint32_t(dr), h.a[1] = 1, h.a[5] = 1, h.f[0] = d().rel_clip;
            m->run("headclip", 0, h, {rel, vec(L.rel_scale, Hq * dr), tau, rel}, th, size_t(N));
            m->batch(false);
        } else {
            m->run("qpost", 0, p, {q, vec(L.q_scale, Cq), tau, qh}, size_t(Hq), size_t(N));
            p = PC();
            p.a[0] = uint32_t(dr), p.a[1] = uint32_t(Hq), p.a[2] = full, p.f[0] = d().rel_clip;
            m->run("relpost", 0, p, {rel, vec(L.rel_scale, Hq * dr), tau}, size_t(Hq), size_t(N));
        }
        const int64_t nb = std::min<int64_t>(ext, max_keys), ldB = (nb + 3) / 4 * 4;
        // every run on the device's attn1 (no run long enough for the matrix products): it makes the
        // bias by distance itself from rel and the projection, and relbias is not needed
        // (attntc makes the bias itself too)
        const bool own_bias = tc || (m->has("attn12") && D <= 128 && dr <= 32 && (max_seg < m->pv_min || !m->qk_mm || asz() != 4));
        Buf B = own_bias ? rel : m->sb("bias", size_t(N * Hq * ldB) * 4);
        p = PC();
        p.a[0] = uint32_t(dr), p.a[1] = uint32_t(ext), p.a[2] = uint32_t(ldB);
        if (!own_bias) m->run("relbias", 0, p, {rel, vec(L.rel_proj, dr * ext), B}, size_t(ldB / 4), size_t(N * Hq));
        const size_t pool_bytes = size_t(m->M.o.n_pages) * size_t(m->M.o.page) * size_t(Ck) * m->kvsz;
        Buf kp = m->ref(m->M.kpool[size_t(vis)], pool_bytes), vp = m->ref(m->M.vpool[size_t(vis)], pool_bytes);
        // the fused convolution puts the keys and values into the half cache itself (no kvput)
        const bool put = sconv_fused() && m->kvsz == 2 && D == 128 && Ck % 128 == 0 && m->has("kvput");
        // (the two convolutions are independent: with the fused kernel, one launch)
        for (int ph : {1, 2}) {
            if (ph == 2) m->batch(true);
            const Buf pk = put && ph == 2 ? kp : Buf(), pv = put && ph == 2 ? vp : Buf();
            if (full) {
                sconv(k, kc, L.k_static, dk, int(Hk), vis, 0, Ck, Ck, Buf(), ph, 0, pk, 1, d().qk_clip);
                sconv(v, vc, L.v_static, dv, int(Hk), vis, 1, Ck, Ck, Buf(), ph, 0, pv, 2, d().rms_eps);
            } else {
                sconv(k, kc, L.k_conv, Buf(), 0, vis, 0, Ck, Ck, Buf(), ph, 0, pk, 1, d().qk_clip);
                sconv(v, vc, L.v_conv, Buf(), 0, vis, 1, Ck, Ck, Buf(), ph, 0, pv, 2, d().rms_eps);
            }
            if (ph == 2) m->batch(false);
        }
        p = PC();
        p.a[0] = uint32_t(D), p.a[1] = uint32_t(Hk), p.a[2] = uint32_t(m->M.o.page), p.a[3] = uint32_t(m->M.o.max_pages_per_seq);
        p.a[4] = 0, p.f[0] = d().qk_clip;
        // kvput: kvstore a thread to 4 elements, a block a row
        const bool kvp = m->has("kvput") && Ck / 4 <= 1024;
        const char *store = kvp ? "kvput" : "kvstore";
        const size_t sx = size_t(kvp ? Ck / 4 : Hk);
        if (!put) {
            m->batch(true);
            m->run(store, 0, p, {kc, kp, rowinfo, pt}, sx, size_t(N));
            p.a[4] = 1, p.f[0] = d().rms_eps;
            m->run(store, 0, p, {vc, vp, rowinfo, pt}, sx, size_t(N));
            m->batch(false);
        }
        m->mark("attention: q, k, v");
        // attntc: every segment's scores and values in one launch, on tensor cores (segments of up to
        // 16 rows: decoding rows and drafts). Splits of the keys: ~256 blocks, at least 128 keys a split
        // (512 and 64: a warp took one tile of 16 keys at c=8, 300 keys; 600-token decode at c=8 750 -> 780 tok/s)
        if (tc) {
            auto run_tc = [&](Buf out) {
                const int64_t RT = 16 / G, MT = (max_seg + RT - 1) / RT, units = int64_t(pl.n_segs) * Hk * MT, S = atc_splits(L);
                // the splits' partials (maxima and sums, then sums); a count a tile, zero between uses
                Buf part = m->sb("atc_part", size_t(units * S) * (32 + 16 * size_t(D)) * 4), cnt = m->sb("atc_cnt", size_t(units) * 4);
                PC a;
                a.a[0] = uint32_t(G), a.a[1] = uint32_t(Hq), a.a[2] = uint32_t(Hk), a.a[3] = uint32_t(N * G), a.a[4] = uint32_t(m->M.o.page);
                a.a[5] = uint32_t(m->M.o.max_pages_per_seq), a.a[6] = uint32_t(full ? 0 : d().window), a.a[7] = uint32_t(ext);
                a.a[8] = uint32_t(S), a.a[9] = uint32_t(MT), a.a[10] = uint32_t(RT), a.a[11] = uint32_t(units), a.a[12] = full;
                a.a[13] = out.h16;
                a.f[0] = 1.0f / std::sqrt(float(D)), a.f[1] = d().qk_clip, a.f[2] = d().rel_clip;
                m->run("attntc", 0, a,
                    {kp, q, vp, pt, rel, vec(L.rel_proj, dr * ext), sink, og, out, segs, rowinfo, part, vec(L.q_scale, Cq),
                     vec(L.rel_scale, Hq * dr), tau, cnt},
                    128, size_t(units * S));
            };
            // attnpf: steps with a segment of FULMEN_INK2_ATTNPF_ROWS rows or more (prompt chunks): a query head
            // and 64 rows a block (attntc's tiles of 16 / G rows read every key again per tile)
            static const int64_t pf_rows = env_or("FULMEN_INK2_ATTNPF_ROWS", int64_t(128));
            if (m->has("attnpf") && max_seg >= pf_rows) {
                const int64_t MT = (max_seg + 63) / 64;
                std::vector<uint16_t> &tab = m->proj16[L.rel_proj];
                if (tab.empty()) {  // [distance][16] as fp16 (h2pack's rounding: nearest even)
                    tab.resize(size_t(ext) * 16);
                    for (int64_t dd = 0; dd < ext; ++dd)
                        for (int k = 0; k < 16; ++k) tab[size_t(dd) * 16 + size_t(k)] = f16_bits(L.rel_proj[size_t(k) * size_t(ext) + size_t(dd)]);
                }
                PC a;
                a.a[0] = uint32_t(G), a.a[1] = uint32_t(Hq), a.a[2] = uint32_t(Hk), a.a[3] = uint32_t(N * G), a.a[4] = uint32_t(m->M.o.page);
                a.a[5] = uint32_t(m->M.o.max_pages_per_seq), a.a[6] = uint32_t(full ? 0 : d().window), a.a[7] = uint32_t(ext);
                a.a[9] = uint32_t(MT), a.a[12] = full, a.a[13] = xo.h16;
                a.f[0] = 1.0f / std::sqrt(float(D)), a.f[1] = d().qk_clip, a.f[2] = d().rel_clip;
                m->run("attnpf", 0, a,
                    {kp, q, vp, pt, rel, vec(L.rel_proj, dr * ext), sink, og, xo, segs, rowinfo, m->ref(tab.data(), tab.size() * 2),
                     vec(L.q_scale, Cq), vec(L.rel_scale, Hq * dr), tau, kp},
                    128, size_t(int64_t(pl.n_segs) * Hq * MT));
                if (chk.ok() && m->has("absdiff")) {  // FULMEN_INK2_ATTNPF_CHECK: attntc beside it, the largest difference by visit
                    Buf xo2 = m->sb("xo_chk", size_t(N * Cq) * (xo.h16 ? 2 : 4));
                    xo2.h16 = xo.h16;
                    run_tc(xo2);
                    PC c;
                    c.a[0] = uint32_t(N * Cq), c.a[1] = uint32_t(vis & 63), c.a[2] = xo.h16;
                    m->run("absdiff", 0, c, {xo, xo2, chk}, 256, 64);
                }
                m->mark("attention: scoring");
                return;
            }
            run_tc(xo);
            m->mark("attention: scoring");
            return;
        }
        // a sequence's rows in runs of 256 at most (the scores of a run are [rows][keys])
        // runs for the device's own three kernels: collected, then each kernel for all the runs
        // (every sequence's in one launch, not three launches a sequence)
        struct OwnRun {
            PC a;
            size_t cm, part, cnt, b1;  // offsets in the runs' shared buffers (bytes); blocks
        };
        std::vector<OwnRun> runs;
        size_t oC = 0, oP = 0, oN = 0;
        for (int s = 0; s < pl.n_segs; ++s)
          for (int64_t at = 0; at < pl.segs[3 * s + 2]; at += 256) {
            const int64_t slot = pl.segs[3 * s], first = pl.segs[3 * s + 1] + at, n = std::min<int64_t>(256, pl.segs[3 * s + 2] - at);
            const int64_t pos0 = pl.positions[first];
            const int64_t k0 = full ? 0 : std::max<int64_t>(0, pos0 + 1 - d().window), nk = pos0 + n - k0, nG = n * G;
            const int64_t ldT = int64_t(m->row_floats(size_t(nk))), nch = (nk + 63) / 64;
            PC a;
            a.a[0] = uint32_t(G), a.a[1] = uint32_t(nk), a.a[2] = uint32_t(ldT), a.a[3] = uint32_t(nb);
            a.a[4] = uint32_t(full ? 0 : d().window), a.a[5] = uint32_t(pos0), a.a[6] = uint32_t(k0), a.a[7] = uint32_t(Hq);
            a.a[8] = uint32_t(ldB), a.a[9] = uint32_t(first), a.a[10] = uint32_t(nch), a.a[11] = uint32_t(nG), a.a[12] = uint32_t(D);
            a.a[13] = uint32_t(slot), a.a[14] = uint32_t(m->M.o.page), a.a[15] = uint32_t(m->M.o.max_pages_per_seq);
            a.f[0] = 1.0f / std::sqrt(float(D)), a.f[1] = float(Hk), a.f[2] = float(N * G);
            const bool qk_mm = n >= m->pv_min && m->qk_mm && asz() == 4;
            if (m->has("attn12") && D <= 128 && !qk_mm) {
                // the six below in two, the keys in a[10] chunks; a block is (chunk, query, kv
                // head), for the last (query, kv head). Chunks of 256 keys at most, and of 64 while
                // the blocks stay under ~2048: a decoding row's 24 blocks walked ~16 keys a warp
                // one after another (11 us a visit at 300 keys)
                const int64_t nc =
                    std::max((nk + 255) / 256, std::min((nk + 63) / 64, std::max<int64_t>(1, 2048 / std::max<int64_t>(1, Hk * nG))));
                a.a[10] = uint32_t(nc);
                if (own_bias) a.a[8] = uint32_t(ext), a.f[3] = float(dr);
                runs.push_back({a, oC, oP, oN, size_t(Hk * nG * nc)});
                oC += size_t(Hk * nG * nc) * 4, oP += size_t(Hk * nG * nc * D) * 4, oN += size_t(Hk * nG) * 4;
                continue;
            }
            Buf S = m->sb("S", size_t(Hk * nG * ldT) * 4), cm = m->sb("cm", size_t(Hk * nG * nch) * 4);
            Buf cs = m->sb("cs", size_t(Hk * nG * nch) * 4), den = m->sb("den", size_t(Hk * nG) * 4);
            const int qt = nG <= 4 ? 4 : 16;
            bool scored = false;
            if (qk_mm) {  // the keys gathered into rows, like the values below
                const int64_t ldK = int64_t(m->row_floats(size_t(D)));
                Buf kg = m->sb("kg", size_t(Hk * nk * ldK) * 4);
                PC gp = a;
                gp.a[2] = uint32_t(ldK);
                m->run("kv_gather", 0, gp, {kp, pt, kg}, size_t(D / 4), size_t(nk), size_t(Hk));
                Buf q0 = qh;
                q0.off += size_t(first * G) * size_t(D) * 4;
                scored = m->scores_mm(kg, q0, S, Hk, nG, nk, D, ldT, ldK, N * G);
                if (scored) m->ran("scores (matrix product)");
            }
            if (!scored) m->run("attn_qk", qt, a, {kp, qh, S, pt}, size_t(nk), size_t((nG + qt - 1) / qt), size_t(Hk));
            m->run("sm_a", 0, a, {S, B, cm}, size_t(nch), size_t(nG), size_t(Hk));
            m->run("sm_b", 0, a, {S, sink, cm, cs}, size_t(nch), size_t(nG), size_t(Hk));
            m->run("sm_den", 0, a, {sink, cm, cs, den}, size_t(nG), size_t(Hk));
            const int64_t ldD = int64_t(m->row_floats(size_t(D)));
            Buf vg, O;
            bool mm = false;
            if (n >= m->pv_min) {  // a prompt chunk: P V by the device's matrix product over the values gathered into rows
                vg = m->sb("vg", size_t(Hk * nk * ldD) * 4), O = m->sb("O", size_t(Hk * nG * ldD) * 4);
                PC gp = a;
                gp.a[2] = uint32_t(ldD);
                m->run("kv_gather", 0, gp, {vp, pt, vg}, size_t(D / 4), size_t(nk), size_t(Hk));
                mm = m->matmul(S, vg, O, Hk, nG, nk, D, ldT, ldD);
            }
            if (mm) {
                PC gp = a;
                gp.a[2] = uint32_t(ldD);
                m->run("ogate", 0, gp, {O, og, xo, den}, size_t(D / 4), size_t(nG), size_t(Hk));
            } else {
                Buf part = m->sb("pv_part", size_t(Hk * nG * nch * D) * 4);
                m->run("pv1", 0, a, {S, vp, pt, den, part}, size_t(nch), size_t(nG * D / 4), size_t(Hk));
                m->run("pv2", 0, a, {part, og, xo}, size_t(D / 4), size_t(nG), size_t(Hk));
            }
        }
        if (!runs.empty()) {
            // (cnt: a count per (query, kv head), zero between uses: the last chunk block of each
            // combines the chunks and zeroes it)
            Buf cm = m->sb("cm_runs", oC), cs = m->sb("cs_runs", oC), part = m->sb("pv_runs", oP), cnt = m->sb("cnt_runs", oN);
            auto at = [](Buf b, size_t off) {
                b.off += off;
                return b;
            };
            m->batch(true);
            for (const OwnRun &r : runs)
                m->run("attn12", 0, r.a,
                    {kp, qh, B, vp, pt, rel, vec(L.rel_proj, dr * ext), at(cm, r.cm), at(cs, r.cm), at(part, r.part), sink, og, xo,
                     at(cnt, r.cnt)},
                    512, r.b1);
            m->batch(false);
        }
        m->mark("attention: scoring");
    }

    void xrows(const LayerBufs &X, const Stack &st, int tile, Buf x, Buf y, int64_t Kc, int64_t rows, Buf items, Buf cnt, int which,
               int64_t fixed, int64_t max_items) {
        PC p;
        p.a[0] = uint32_t(Kc), p.a[1] = uint32_t(rows), p.a[2] = uint32_t(rows), p.a[3] = uint32_t(which), p.a[4] = uint32_t(fixed);
        const char *fn = X.fmt == SK_XFMT_NVFP4 ? (X.words ? "xrows_nv" : "xrows_nv_b") : (X.words ? "xrows_mx" : "xrows_mx_b");
        m->run(fn, tile, p, {st.w, st.s, st.f, x, y, items, m->lut, cnt}, size_t(rows),
            size_t(max_items));
    }

    // the routed experts of xm (activations) -> [N][H]
    // kx: when not null, the experts' outputs may come unsummed (each row's k weighted rows, *kx = k),
    // for a fused convolution to sum
    FB moe(const Ink2GpuLayer &L, int li, Buf xm, int64_t *kx = nullptr) {
        const int64_t E = d().n_experts, k = d().topk, I = d().moe_inter, Pn = N * k;
        const LayerBufs &X = m->xl[li];
        Buf lg = m->sb("route_lg", size_t(N * E) * 4), idx = m->sb("route_idx", size_t(Pn) * 4), wt = m->sb("route_wt", size_t(Pn) * 4);
        gemm(L.router, E, H, xm, lg, N);
        PC p;
        p.a[0] = uint32_t(E), p.a[1] = uint32_t(k), p.f[0] = d().route_scale;
        const bool packed = X.packed;
        const bool sorted = !packed && N >= m->sort_from;  // (Apple GPUs, from 2 rows on: no faster, a draft step's rows share few experts)
        // route: route_rank, route_wt and (a[2]) pairs in one: {logits, bias, idx, wt, ita, itb}. A block a row.
        const bool route = m->has("route") && E <= 1024 && k <= 32;
        Buf ita, itb;
        const bool pairwise = !packed && !sorted;
        if (pairwise) ita = m->sb("x_ita", size_t(Pn) * 16), itb = m->sb("x_itb", size_t(Pn) * 16);
        if (route) {
            p.a[2] = pairwise;
            m->run("route", 0, p, {lg, vec(L.router_bias, E), idx, wt, pairwise ? ita : idx, pairwise ? itb : idx}, size_t(E), size_t(N));
        } else {
            m->run("route_rank", 0, p, {lg, vec(L.router_bias, E), idx}, size_t(E), size_t(N));
            m->run("route_wt", 0, p, {lg, idx, wt}, size_t(k), size_t(N));
        }
        if (packed) {  // the device's own experts: by expert, on its matrix kernels
            m->mark("router");
            if (kx) {
                const Buf c = m->experts_contrib(li, xm, idx, wt, N);
                if (c.ok()) {
                    m->ran("experts (device)");
                    m->mark(X.fmt == SK_XFMT_NVFP4 ? "experts nvfp4" : "experts mxfp8");
                    *kx = k;
                    return std::make_shared<Buf>(c);
                }
            }
            FB out = m->take();
            if (m->experts_packed(li, xm, idx, wt, *out, N)) m->ran("experts (device)");
            else if (!m->failed) m->failed = true, m->why = "the device's experts did not run";
            m->mark(X.fmt == SK_XFMT_NVFP4 ? "experts nvfp4" : "experts mxfp8");
            return out;
        }
        Buf gu = m->sb("gu", size_t(Pn + kPad) * size_t(2 * I) * 4), act = m->sb("act", size_t(Pn + kPad) * size_t(I) * asz());
        Buf y2 = m->sb("y2", size_t(Pn + kPad) * size_t(H) * 4), cnt = m->sb("cnt", 32);
        Buf slot_of = m->sb("slot_of", size_t(Pn) * 4);
        PC gl;
        gl.a[0] = uint32_t(I), gl.f[0] = d().gate_softcap, gl.f[1] = d().up_softcap;
        m->mark("router");
        if (sorted) {
            // by expert: each expert's rows read once for its tokens
            const int64_t nch = (Pn + 63) / 64;
            // the most items a class can have: {16, 12, 8, 4, 2} hold at least {13, 9, 5, 3, 1} tokens
            static const int tile[5] = {16, 12, 8, 4, 2}, least[5] = {13, 9, 5, 3, 1};
            int64_t most[5];
            Buf it[5];
            static const char *const names[5] = {"x_it16", "x_it12", "x_it8", "x_it4", "x_it2"};
            for (int c = 0; c < 5; ++c) {
                most[c] = c == 0 ? Pn / least[c] + 1 : std::min<int64_t>(E, Pn / least[c] + 1);
                it[c] = m->sb(names[c], size_t(most[c] + 1) * 16);
            }
            Buf cc = m->sb("x_cc", size_t(E * nch) * 4), tot = m->sb("x_tot", size_t(E) * 4), start = m->sb("x_start", size_t(E) * 4);
            Buf prow = m->sb("x_prow", size_t(Pn) * 4), xg = m->sb("xg", size_t(Pn + kPad) * size_t(H) * asz());
            PC g;
            g.a[0] = uint32_t(Pn), g.a[1] = uint32_t(E), g.a[2] = uint32_t(k), g.a[3] = uint32_t(nch);
            m->run("xcount", 0, g, {idx, cc}, size_t(nch), size_t(E));
            m->run("xprefix", 0, g, {cc, tot}, size_t(E));
            m->run("xstart", 0, g, {tot, start, it[0], it[1], it[2], it[3], it[4], cnt}, size_t(E));
            m->run("xslot", 0, g, {idx, cc, start, slot_of, prow}, size_t(Pn));
            PC rg;
            rg.a[0] = uint32_t(H);
            m->run("rowgather", 0, rg, {xm, prow, xg}, size_t(H / 4), size_t(Pn));
            for (int c = 0; c < 5; ++c) xrows(X, X.x13, tile[c], xg, gu, H, 2 * I, it[c], cnt, c, 0, most[c]);
            m->run("glu", 0, gl, {gu, act}, size_t(I), size_t(Pn));
            for (int c = 0; c < 5; ++c) xrows(X, X.x2, tile[c], act, y2, I, H, it[c], cnt, c, 0, most[c]);
        } else {
            PC g;
            g.a[0] = uint32_t(k);
            if (!route) m->run("pairs", 0, g, {idx, ita, itb}, size_t(Pn));
            xrows(X, X.x13, 1, xm, gu, H, 2 * I, ita, cnt, 0, Pn, Pn);
            m->run("glu", 0, gl, {gu, act}, size_t(I), size_t(Pn));
            xrows(X, X.x2, 1, act, y2, I, H, itb, cnt, 0, Pn, Pn);
        }
        FB out = m->take();
        PC c;
        c.a[0] = uint32_t(H), c.a[1] = uint32_t(k), c.a[2] = pairwise ? 1 : 0;
        m->run("combine", 0, c, {y2, wt, slot_of, *out}, size_t(H / 4), size_t(N));
        m->mark(X.fmt == SK_XFMT_NVFP4 ? "experts nvfp4" : "experts mxfp8");
        return out;
    }

    // normrope_q (mode 0: into qh by kv head, G heads each), normrope_k into dst (1) or into the
    // pool (2) by the device's own kernel (D = 128, f32 activations, a half pool). False: none.
    bool normrope(Buf src, const float *w, int64_t D, int64_t heads, int mode, int64_t G, Buf dst, Buf pool, float theta) {
        if (!m->has("normrope") || D != 128 || asz() != 4 || (mode == 2 && m->kvsz != 2)) return false;
        PC p;
        p.a[0] = uint32_t(D), p.a[1] = uint32_t(heads), p.a[2] = uint32_t(m->M.o.page), p.a[3] = uint32_t(m->M.o.max_pages_per_seq);
        p.a[4] = uint32_t(mode), p.a[5] = uint32_t(G), p.a[6] = uint32_t(N), p.a[7] = uint32_t(N * heads);
        p.f[0] = d().rms_eps, p.f[1] = std::log(theta);
        m->run("normrope", 0, p, {src, vec(w, D), rowinfo, pt, dst, pool.ok() ? pool : dst}, 256, size_t((N * heads + 7) / 8));
        return true;
    }

    // rows[0 .. n) of the taps mixed by alpha's row and normalised with gain w, as activations
    void mixnorm(Buf rows, int64_t n, int row, const float *w, Buf out) {
        const int64_t nc = (H + 255) / 256;
        Buf al = m->ref(m->M.mtp.alpha + 4 * row, 16);
        PC p;
        p.a[0] = uint32_t(H), p.a[1] = uint32_t(nc), p.f[0] = d().rms_eps;
        if (m->has("mixnorm") && H % 4 == 0 && H / 4 <= 768 && asz() == 4) {  // (a block a row)
            m->run("mixnorm", 0, p, {taps, al, rows, vec(w, H), out}, 256, size_t(n));
            return;
        }
        Buf part = m->sb("mix_part", size_t(n * nc) * 4);
        m->run("mixpart", 0, p, {taps, al, rows, part}, size_t(nc), size_t(n));
        m->run("mixapply", 0, p, {taps, al, rows, part, vec(w, H), out}, size_t(H / 4), size_t(n));
    }

    // The draft head's context: every row's keys and values, per draft layer, from the row's
    // features, into the head's pools at the row's position (a rejected draft's are written again).
    void observe() {
        const Ink2GpuMtp &T = m->M.mtp;
        const int64_t Ck = int64_t(T.hk) * T.d;
        const size_t pool_bytes = size_t(m->M.o.n_pages) * size_t(m->M.o.page) * size_t(Ck) * m->kvsz;
        Buf ctx = m->sb("dctx", size_t(N + kPad) * size_t(H) * asz()), kc = m->sb("dkc", size_t(N * Ck) * 4);
        Buf vc = m->sb("dvc", size_t(N * Ck) * 4);
        for (size_t i = 0; i < T.layers.size(); ++i) {
            const Ink2GpuMtpLayer &L = T.layers[i];
            mixnorm(ident, N, int(i), L.dflare, ctx);
            m->batch(true);
            gemm(L.k_ctx, Ck, H, ctx, kc, N), gemm(L.v_ctx, Ck, H, ctx, vc, N);
            m->batch(false);
            PC p;
            p.a[0] = uint32_t(T.d), p.a[1] = uint32_t(T.hk), p.a[2] = uint32_t(m->M.o.page), p.a[3] = uint32_t(m->M.o.max_pages_per_seq);
            p.a[4] = 1, p.f[0] = d().rms_eps, p.f[1] = std::log(T.theta);
            if (!normrope(kc, L.k_norm_ctx, T.d, T.hk, 2, 1, kc, m->ref(T.dk[i], pool_bytes), T.theta))
                m->run("normrope_k", 0, p, {kc, vec(L.k_norm_ctx, T.d), rowinfo, pt, kc, m->ref(T.dk[i], pool_bytes)},
                    size_t(T.hk), size_t(N));
            m->run("kvcopy", 0, p, {vc, m->ref(T.dv[i], pool_bytes), rowinfo, pt}, size_t(T.d / 4), size_t(T.hk),
                size_t(N));
        }
        m->mark("draft head: context");
    }

    void tap(Buf src, int t, bool act) {
        PC p;
        p.a[0] = uint32_t(H), p.a[1] = uint32_t(t);
        m->run(act ? "tapcopy_act" : "tapcopy", 0, p, {src, taps}, size_t(H / 4), size_t(N));
    }

    int visit(int l, int p) const { return p == 0 ? l : d().n_layers + (p - 1) * (d().loop_end - d().loop_start) + (l - d().loop_start); }

    // A layer's attention input made by the layer before (its last convolution's convmix): normalised
    // into xq (xk, xv), or the raw mixes for the gates (msgs)
    struct Pre {
        bool normed = false;
        std::vector<FB> ins;
    };
    FB layer(int l, int ps, const FB &h, const std::vector<FB> &blocks, const std::vector<FB> *msgs, const Pre *pre = nullptr,
             const Ink2GpuLayer *next = nullptr, Pre *pre_next = nullptr) {
        const Ink2GpuLayer &L = m->M.layers[size_t(l)];
        const int vis = visit(l, ps);
        const size_t hb = size_t(N + kPad) * size_t(H) * asz();
        std::vector<FB> ins;
        const bool made = pre && (pre->normed || !pre->ins.empty());
        const bool hx = xh();  // xq, xk, xv (and attntc's xo) as fp16 (the layer before's convmix too, the same step)
        Buf xq = h16(m->sb("xq", hb), hx), xk = xq, xv = xq;
        bool normed = false;  // xq (xk, xv) already written by aresn (or the layer before)
        if (made) {
            normed = pre->normed, ins = pre->ins;
            if (normed && !L.sliding) xk = h16(m->sb("xk", hb), hx), xv = h16(m->sb("xv", hb), hx);
        } else if (l > 0 && !msgs) {
            if (!L.sliding) xk = h16(m->sb("xk", hb), hx), xv = h16(m->sb("xv", hb), hx);
            const float *gs[3] = {L.sliding ? L.in_norm : L.q_norm, L.k_norm, L.v_norm};
            const Buf os[3] = {xq, xk, xv};
            normed = ares_norm(L.attn_query, L.sliding ? 1 : 3, blocks, h, gs, os);
        }
        if (made) {
        } else if (normed) ins.clear();
        else if (l > 0) ins = ares(L.attn_query, L.sliding ? 1 : 3, blocks, h);
        else ins.push_back(h);
        if (msgs) m->batch(false);  // (opened by run_layers: the messages' ares and this one, one launch)
        m->mark("residual attention");
        if (normed) {
        } else if (L.sliding && !msgs) {
            rms(*ins[0], L.in_norm, xq);
        } else {
            if (ins.size() == 1) ins.resize(3, ins[0]);
            xk = h16(m->sb("xk", hb), hx), xv = h16(m->sb("xv", hb), hx);
            const float *gs3[3] = {L.sliding ? L.in_norm : L.q_norm, L.sliding ? L.in_norm : L.k_norm, L.sliding ? L.in_norm : L.v_norm};
            const Buf xs3[3] = {xq, xk, xv};
            bool done = false;  // the gates wrote the normalised inputs themselves (gates_mat with gatefn)
            if (msgs) {
                static const int qkv[3] = {0, 1, 2};
                FB outs[3];
                if (gates(L, qkv, 3, ins.data(), msgs->data(), outs))
                    for (int i = 0; i < 3; ++i) ins[size_t(i)] = outs[i];
                else if (gm_on && m->has("gatefn") && gates_mat(L, qkv, 3, ins.data(), msgs->data(), outs, gs3, xs3))
                    done = true;
                else if (gm_on && gates_mat(L, qkv, 3, ins.data(), msgs->data(), outs))
                    for (int i = 0; i < 3; ++i) ins[size_t(i)] = outs[i];
                else
                    for (int i = 0; i < 3; ++i) ins[size_t(i)] = gate(L, i, ins[size_t(i)], (*msgs)[size_t(i)]);
            }
            if (!done) {
                m->batch(true);
                for (int i = 0; i < 3; ++i) rms(*ins[size_t(i)], gs3[i], xs3[i]);
                m->batch(false);
            }
        }
        ins.clear();
        m->mark("gates, norms");
        const int64_t Cq = int64_t(L.hq) * L.d, Ck = int64_t(L.hk) * L.d;
        Buf xo = h16(m->sb("xo", size_t(N + kPad) * size_t(Cq) * asz()), hx && attn_tc(L));  // (only attntc writes fp16)
        attention(L, vis, xq, xk, xv, xo);
        FB a0 = m->take(), a = m->take();
        gemm(L.o, H, Cq, xo, *a0, N);
        m->mark("attention: matrices");
        // a block starts: the stream so far becomes a block state and the running sum restarts
        const bool boundary = l % d().block == 0;
        std::vector<FB> b2 = blocks;
        if (boundary) b2.push_back(h);
        // (the MLP's input as fp16 too where the experts take it so: the router's product and the experts read it)
        const auto xli = m->xl.find(l);
        Buf xm = h16(m->sb("xm", hb), hx && m->experts_x16() && xli != m->xl.end() && xli->second.packed);
        // the convolution and the MLP's mix in one (convmix), else in turn
        FB mm = msgs ? m->take() : FB();
        const float *pn = L.post_norm;
        if (convmix(*a0, *a, L.attn_conv, vis, 2, Ck, boundary ? Buf() : *h, 0, L.mlp_query, 1, b2, &pn, msgs ? &*mm : &xm, !msgs)) {
            a0.reset();
            m->mark("convolution and mix");
            if (msgs) gate_norm(L, 3, mm, (*msgs)[3], L.post_norm, xm), mm.reset();
        } else {
            mm.reset();
            sconv(*a0, *a, L.attn_conv, Buf(), 0, vis, 2, H, Ck, boundary ? Buf() : *h);
            a0.reset();
            if (msgs || !ares_norm(L.mlp_query, 1, b2, a, &L.post_norm, &xm)) {
                mm = ares(L.mlp_query, 1, b2, a)[0];
                m->mark("residual attention");
                if (msgs) gate_norm(L, 3, mm, (*msgs)[3], L.post_norm, xm);
                else rms(*mm, L.post_norm, xm);
                mm.reset();
            }
        }
        m->mark("gates, norms");
        // the experts' rows unsummed where the convolution can sum them (one kernel fewer a visit)
        int64_t kx = 0;
        FB y = moe(L, l, xm, sconv_fused() && (n_ends == 0 || tails_fused()) ? &kx : nullptr);
        FB out = m->take();
        // the convolution and the next layer's attention mix in one (convmix), else the convolution
        bool fused = false;
        if (next && pre_next) {
            const Ink2GpuLayer &Ln = *next;
            const int nq = Ln.sliding ? 1 : 3;
            const float *gs[3] = {Ln.sliding ? Ln.in_norm : Ln.q_norm, Ln.k_norm, Ln.v_norm};
            if (!msgs) {
                const bool hn = xh();  // (the next layer reads them as h16 when the step's GEMM inputs are)
                const Buf oq = h16(m->sb("xq", hb), hn), os[3] = {oq, Ln.sliding ? oq : h16(m->sb("xk", hb), hn), Ln.sliding ? oq : h16(m->sb("xv", hb), hn)};
                fused = convmix(*y, *out, L.mlp_conv, vis, 3, Ck, *a, kx, Ln.attn_query, nq, b2, gs, os, true);
                pre_next->normed = fused;
            } else {
                std::vector<FB> ins2;
                for (int i = 0; i < nq; ++i) ins2.push_back(m->take());
                const Buf os[3] = {*ins2[0], *ins2[size_t(std::min(1, nq - 1))], *ins2[size_t(std::min(2, nq - 1))]};
                fused = convmix(*y, *out, L.mlp_conv, vis, 3, Ck, *a, kx, Ln.attn_query, nq, b2, gs, os, false);
                if (fused) pre_next->ins = ins2;
            }
        }
        if (!fused) sconv(*y, *out, L.mlp_conv, Buf(), 0, vis, 3, H, Ck, *a, 3, kx);
        m->mark("convolutions");
        return out;
    }

    void run_layers(int l0, int l1, int ps, FB &h, std::vector<FB> &blocks, const std::vector<FB> *prev_blocks, const FB *prev_h) {
        Pre pre[2];  // pre[c]: this layer's attention input when the layer before made it
        int c = 0;
        for (int l = l0; l < l1; ++l) {
            std::vector<FB> msgs;
            if (prev_h) {  // independent of the layer's first ares (closed there)
                m->batch(true);
                msgs = ares(m->M.msg_queries + int64_t(l - d().loop_start) * 4 * H, 4, *prev_blocks, *prev_h);
            }
            if (m->M.mtp.on)
                for (int t = 0; t < 3; ++t)
                    if (m->M.mtp.taps[t] == exec_i) tap(*h, t, false);
            ++exec_i;
            pre[c ^ 1] = Pre();
            FB nh = layer(l, ps, h, blocks, prev_h ? &msgs : nullptr, &pre[c], l + 1 < l1 ? &m->M.layers[size_t(l + 1)] : nullptr,
                          &pre[c ^ 1]);
            pre[c] = Pre(), c ^= 1;
            if (l % d().block == 0) blocks.push_back(h);
            h = nh;
            if (rng.ok() && m->has("absmax")) {
                PC p;
                p.a[0] = uint32_t(N * H), p.a[1] = uint32_t(std::min(exec_i - 1, 63));
                m->run("absmax", 0, p, {*h, rng}, 256, 64);
            }
            // the GPU starts on these layers while the next are encoded
            if (!m->sections) m->flush(true);
        }
    }
};

// f(i) for i in [0, n) on the host's threads
template <class F>
void parallel_rows(int64_t n, F f) {
    const int nt = int(std::max<int64_t>(1, std::min<int64_t>(n, std::thread::hardware_concurrency())));
    std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t)
        ts.emplace_back([=] {
            for (int64_t i = n * t / nt; i < n * (t + 1) / nt; ++i) f(i);
        });
    for (auto &t : ts) t.join();
}

// A bf16 matrix [rows][cols] as int8 codes with a scale per row (the row's largest magnitude is
// 127); Step::gemm then reads those, and the bf16 (an alloc of its own) is released.
void quant8(Ink2Gpu *m, const void *w, int64_t rows, int64_t cols) {
    if (!w || m->w8.count(w)) return;
    int8_t *q = static_cast<int8_t *>(m->alloc(size_t(rows * cols)));
    float *sc = static_cast<float *>(m->alloc(size_t(rows) * 4));
    if (!q || !sc) return;
    const uint16_t *src = static_cast<const uint16_t *>(w);
    parallel_rows(rows, [=](int64_t r) {
        const uint16_t *a = src + r * cols;
        float mx = 0.0f;
        for (int64_t c = 0; c < cols; ++c) {
            const uint32_t u = uint32_t(a[c]) << 16;
            float f;
            std::memcpy(&f, &u, 4);
            mx = std::max(mx, std::fabs(f));
        }
        const float s = mx > 0.0f ? mx / 127.0f : 1.0f, inv = 1.0f / s;
        for (int64_t c = 0; c < cols; ++c) {
            const uint32_t u = uint32_t(a[c]) << 16;
            float f;
            std::memcpy(&f, &u, 4);
            q[r * cols + c] = int8_t(std::lrintf(f * inv));
        }
        sc[r] = s;
    });
    m->w8[w] = {q, sc};
    m->release(w);
}

}  // namespace

#if !defined(__APPLE__)
Ink2Gpu *ink2_metal_create(bool, bool, std::string &) { return nullptr; }  // (no reason given: there is none to print)
#endif

Ink2Gpu::Ink2Gpu() {
    const char *pr = std::getenv("FULMEN_INK2_PROF");
    sections = pr && (*pr == '2' || *pr == '3');
    per_kernel = pr && *pr == '3';
    if (const char *e = std::getenv("FULMEN_INK2_METAL_PV_MIN")) pv_min = std::max<int64_t>(1, std::atoll(e));
}

void Ink2Gpu::run(const char *kernel, int tile, const PC &p, std::initializer_list<Buf> bufs, size_t x, size_t y, size_t z) {
    if (x == 0 || y == 0 || z == 0 || failed) return;
    dispatch(kernel, tile, p, bufs.begin(), int(bufs.size()), x, y, z);
    dispatches++;
    if (per_kernel) {
        std::string label = kernel;
        if (tile) label += "@" + std::to_string(tile);
        mark(label.c_str(), true);
    }
}

void Ink2Gpu::ran(const char *label) {
    dispatches++;
    if (per_kernel) mark(label, true);
}

Ink2Gpu::FB Ink2Gpu::take() {
    Buf b;
    if (!arena_free.empty()) {
        b = arena_free.back();
        arena_free.pop_back();
    } else {
        b = fresh(arena_rows * size_t(M.d.hidden) * 4);
        if (!b.ok()) failed = true, why = "device buffer allocation failed";
    }
    return FB(new Buf(b), [this](Buf *r) {
        if (r->ok()) arena_free.push_back(*r);
        delete r;
    });
}

void Ink2Gpu::mark(const char *label, bool kernel) {
    if (!sections || kernel != per_kernel) return;
    const double before = gpu_ms;
    flush(true);
    wait();
    sec_ms[label] += gpu_ms - before;
    sec_n[label]++;
}

bool Ink2Gpu::add_layer(int layer, int fmt, int n_experts, int hidden, int inter, const uint8_t *w13, const uint8_t *s13,
                        const float *f13, const uint8_t *w2, const uint8_t *s2, const float *f2) {
    if (fmt != SK_XFMT_NVFP4 && fmt != SK_XFMT_MXFP8) return false;
    const bool nv = fmt == SK_XFMT_NVFP4;
    const size_t E = size_t(n_experts), H = size_t(hidden), I = size_t(inter);
    const size_t n13 = E * 2 * I * H, n2 = E * H * I;
    if (pack_experts(layer, fmt, n_experts, hidden, inter, w13, s13, f13, w2, s2, f2)) {
        LayerBufs P;
        P.fmt = fmt, P.packed = true;
        xl[layer] = P;
        return true;
    }
    if (ones_.size() < E) {
        if (!ones_.empty()) return false;  // a layer with more experts than the first: its ones would move
        ones_.assign(E, 1.0f);
    }
    LayerBufs L;
    L.fmt = fmt;
    L.x13.w = experts(w13, nv ? n13 / 2 : n13), L.x13.s = experts(s13, nv ? n13 / 16 : n13 / 32);
    L.x2.w = experts(w2, nv ? n2 / 2 : n2), L.x2.s = experts(s2, nv ? n2 / 16 : n2 / 32);
    // (the factors are the loader's temporaries: copied, not looked up by their address)
    L.x13.f = copy(nv ? f13 : ones_.data(), E * 4), L.x2.f = copy(nv ? f2 : ones_.data(), E * 4);
    if (!L.x13.w.ok() || !L.x13.s.ok() || !L.x2.w.ok() || !L.x2.s.ok() || !L.x13.f.ok() || !L.x2.f.ok()) return false;
    L.words = experts_words(w13) && experts_words(w2) && H % 32 == 0 && I % 32 == 0;
    xl[layer] = L;
    return true;
}

bool Ink2Gpu::setup(const Ink2GpuModel &model, std::string &why_out) {
    const sk_ink2_dims &d = model.d;
    auto bad = [&](const char *s) {
        why_out = s;
        return false;
    };
    if (d.hidden % 4 || d.moe_inter % 4 || d.d_rel % 4 || d.full_d % 4 || d.swa_d % 4) return bad("a width is not a multiple of 4");
    if (d.n_layers / d.block + 1 > 6) return bad("more than 6 block states");
    if (d.passes > 1 && d.gate_rank <= 0) return bad("no gate rank");
    for (int l = 0; l < d.n_layers; ++l)
        if (!xl.count(l)) return bad("a layer's experts are not NVFP4 or MXFP8, or the device could not hold them");
    if (!model.conv || model.kpool.size() != model.vpool.size() || model.vis_off.empty()) return bad("no state");
    M = model;
    M.d.layer_sliding = nullptr;
    lut = ref(sk_fp8_e4m3_table(), 256 * sizeof(float));
    if (!lut.ok()) return bad("device buffer allocation failed");
    if (M.w8_head) quant8(this, M.lm_head, d.out_vocab, d.hidden);
    if (M.w8_dense)
        for (const Ink2GpuLayer &L : M.layers) {
            const int64_t H = d.hidden, Cq = int64_t(L.hq) * L.d, Ck = int64_t(L.hk) * L.d;
            quant8(this, L.q, Cq, H), quant8(this, L.og, Cq, H), quant8(this, L.k, Ck, H), quant8(this, L.v, Ck, H);
            quant8(this, L.o, H, Cq), quant8(this, L.rel, int64_t(L.hq) * d.d_rel, H), quant8(this, L.router, d.n_experts, H);
        }
    // the draft head's products alike (its drafts are checked by the model, so only how many hold
    // can move); the int8 tiles stream them at the memory's rate where the fp16 ones at 8 rows did
    // ~0.3 TB/s. (rnn_s and w1 stay bf16: the recurrent step reads them as they are.)
    if (M.w8_dense && M.mtp.on) {
        const Ink2GpuMtp &T = M.mtp;
        const int64_t H = d.hidden, Cq = int64_t(T.hq) * T.d, Ck = int64_t(T.hk) * T.d, I = T.inter, R = T.rank;
        for (const Ink2GpuMtpLayer &L : T.layers) {
            quant8(this, L.q, Cq, H), quant8(this, L.k, Ck, H), quant8(this, L.v, Ck, H), quant8(this, L.o, H, Cq);
            quant8(this, L.k_ctx, Ck, H), quant8(this, L.v_ctx, Ck, H);
            quant8(this, L.gate, I, H), quant8(this, L.up, I, H), quant8(this, L.down, H, I);
        }
        quant8(this, T.fold, d.out_vocab, R), quant8(this, T.rnn_x, 3 * R, 2 * H);
    }
    settle();
    ready = true;
    return true;
}

bool Ink2Gpu::step(const sk_step_plan &pl, const float *h0, float *logits, std::string &why_out) {
    Ink2Gpu *m = this;
    if (!ready) {
        why_out = "the model is not set up";
        return false;
    }
    const auto wall0 = std::chrono::steady_clock::now();
    const sk_ink2_dims &d = M.d;
    const sk_exec_opts &o = M.o;
    const int64_t N = pl.n_tokens, R = pl.n_rows, H = d.hidden, V = d.out_vocab;
    failed = false, gpu_ms = 0, dispatches = 0;
    if (size_t(N + kPad) > arena_rows) arena_free.clear(), arena_clear(), arena_rows = size_t(N + kPad);
    Step s(m, pl, N, H, d.conv_k);
    // the step's tables
    const size_t pt_bytes = size_t(o.n_slots) * size_t(o.max_pages_per_seq) * 4;
    s.rowinfo = sb("rowinfo", size_t(N) * 16), s.segs = sb("segs", size_t(pl.n_segs) * 16);
    s.pt = sb("pt", pt_bytes), s.tau = sb("tau", size_t(N) * 4);
    Buf rows = sb("rows", size_t(R) * 4);
    if (failed) {
        why_out = why;
        return false;
    }
    {
        std::vector<uint32_t> ri(size_t(N) * 4), sg(size_t(pl.n_segs) * 4), rw(static_cast<size_t>(R));
        std::vector<float> tau(static_cast<size_t>(N));
        // the rows whose logits are wanted: a segment that may end in drafts wants all of its rows (their
        // verification); a prompt chunk wants its last, and nothing of it can be taken back (drop_tail), so
        // a step of prompt chunks saves no undo rows (histsave: ~1 ms of a 1700-token step)
        std::vector<uint8_t> want(static_cast<size_t>(N), 0);
        for (int64_t i = 0; i < R; ++i)
            if (pl.rows[i] >= 0 && pl.rows[i] < N) want[size_t(pl.rows[i])] = 1;
        for (int i = 0; i < pl.n_segs; ++i) {
            const int32_t slot = pl.segs[3 * i], first = pl.segs[3 * i + 1], n = pl.segs[3 * i + 2];
            sg[size_t(4 * i)] = uint32_t(slot), sg[size_t(4 * i + 1)] = uint32_t(first), sg[size_t(4 * i + 2)] = uint32_t(n);
            if (n >= 2 && M.undo != nullptr && !s.drafts) {
                bool all = true;
                for (int j = 0; j < n && all; ++j) all = want[size_t(first + j)] != 0;
                s.drafts = all;
            }
            for (int j = 0; j < n; ++j) {
                const size_t r = size_t(first + j);
                ri[4 * r] = uint32_t(slot), ri[4 * r + 1] = uint32_t(pl.positions[r]), ri[4 * r + 2] = uint32_t(first), ri[4 * r + 3] = uint32_t(i);
                tau[r] = 1.0f + d.log_alpha * std::log(std::max(1.0f, float(pl.positions[r] + 1) / d.log_n_floor));
                s.max_keys = std::max<int64_t>(s.max_keys, pl.positions[r] + 1);
                s.max_seg = std::max<int64_t>(s.max_seg, n);
            }
        }
        upload(s.rowinfo, ri.data(), ri.size() * 4), upload(s.segs, sg.data(), sg.size() * 4), upload(s.tau, tau.data(), tau.size() * 4);
        if (M.tails) {
            std::vector<uint32_t> ends;
            for (int i = 0; i < pl.n_segs; ++i) {
                const int64_t slot = pl.segs[3 * i], first = pl.segs[3 * i + 1], n = pl.segs[3 * i + 2];
                const int64_t pos0 = pl.positions[first], pg = o.page;
                for (int64_t t = pg - 1 - pos0 % pg; t < n; t += pg)
                    ends.insert(ends.end(), {uint32_t(slot), uint32_t(first), uint32_t(first + t),
                                             uint32_t(pl.page_table[slot * o.max_pages_per_seq + (pos0 + t) / pg])});
            }
            s.n_ends = int64_t(ends.size() / 4);
            s.ends = sb("ends", ends.size() * 4 + 16);
            if (s.ends.ok() && !ends.empty()) upload(s.ends, ends.data(), ends.size() * 4);
        }
        upload(s.pt, pl.page_table, pt_bytes);
        for (int64_t i = 0; i < R; ++i) rw[size_t(i)] = uint32_t(pl.rows[i]);
        upload(rows, rw.data(), rw.size() * 4);
    }
    if (M.mtp.on) {
        s.taps = sb("taps", size_t(N) * 4 * size_t(H) * 4), s.ident = sb("ident", size_t(N) * 4);
        std::vector<uint32_t> id(static_cast<size_t>(N));
        for (size_t i = 0; i < id.size(); ++i) id[i] = uint32_t(i);
        if (s.ident.ok()) upload(s.ident, id.data(), id.size() * 4);
    }
    if (!h0 && !embeds()) {
        why_out = "no embeddings and none made on the device";
        return false;
    }
    Buf tok = h0 ? Buf() : sb("tok", size_t(N) * 4);
    if (tok.ok()) upload(tok, pl.tokens, size_t(N) * 4);
    begin();
    // the embeddings where the step's launches read them (a recorded step's too)
    Buf hin = sb("h0", arena_rows * size_t(H) * 4), lg = sb("logits", size_t(R * V) * 4);
    if (failed) {
        why_out = why;
        return false;
    }
    if (h0) upload(hin, h0, size_t(N * H) * 4);
    static const bool chk_on = std::getenv("FULMEN_INK2_ATTNPF_CHECK") != nullptr;
    if (chk_on) {
        s.chk = sb("attnpf_chk", 128 * 4);
        const std::vector<float> z(128, 0.0f);
        if (s.chk.ok()) upload(s.chk, z.data(), 128 * 4);
    }
    static const bool range_on = std::getenv("FULMEN_INK2_RANGE") != nullptr;
    if (range_on) {
        s.rng = sb("range", 64 * 4);
        const std::vector<float> z(64, 0.0f);
        if (s.rng.ok()) upload(s.rng, z.data(), 64 * 4);
    }
    // every launch of the step (none waits for the host)
    auto encode = [&] {
        s.exec_i = 0;
        if (!h0) {  // {table, ids, gain, y}; a: H, f32 table; f0: eps. A block a row.
            PC p;
            p.a[0] = uint32_t(H), p.a[1] = M.embed_f32, p.f[0] = d.rms_eps;
            const size_t tb = size_t(d.vocab) * size_t(H) * (M.embed_f32 ? 4 : 2);
            m->run("embnorm", 0, p, {ref(M.embed, tb), tok, ref(M.embed_norm, size_t(H) * 4), hin}, size_t(H / 4), size_t(N));
        }
        FB h(new Buf(hin), [](Buf *r) { delete r; });  // (not the arena's)
        std::vector<FB> blocks;
        s.run_layers(0, d.loop_start, 0, h, blocks, nullptr, nullptr);
        const FB pre_h = h;
        const std::vector<FB> pre_blocks = blocks;
        s.run_layers(d.loop_start, d.loop_end, 0, h, blocks, nullptr, nullptr);
        for (int p = 1; p < d.passes; ++p) {
            // the previous pass's block states past the one it started with, and its output
            const std::vector<FB> prev_blocks(blocks.begin() + std::min(pre_blocks.size() + 1, blocks.size()), blocks.end());
            const FB prev_h = h;
            h = pre_h, blocks = pre_blocks;
            s.run_layers(d.loop_start, d.loop_end, p, h, blocks, &prev_blocks, &prev_h);
        }
        s.run_layers(d.loop_end, d.n_layers, 0, h, blocks, nullptr, nullptr);
        FB fin = s.ares(m->M.out_query, 1, blocks, h)[0];
        Buf xf = m->sb("xf", size_t(N + kPad) * size_t(H) * m->asz), xsel = m->sb("xsel", size_t(R + kPad) * size_t(H) * m->asz);
        s.rms(*fin, m->M.final_norm, xf);
        if (m->M.mtp.on) {
            s.tap(xf, 3, true);
            s.observe();
        }
        PC rg;
        rg.a[0] = uint32_t(H);
        m->run("rowgather", 0, rg, {xf, rows, xsel}, size_t(H / 4), size_t(R));
        s.gemm(m->M.lm_head, V, H, xsel, lg, R, d.logit_softcap);
        m->mark("output head");
    };
    // A decode step replays its shape's recording (FULMEN_INK2_GRAPHS=0: never): the first sighting
    // runs directly (and grows the buffers), the second records and replays. ~1000 launches a step
    // were ~1.2 us apart run one by one, ~0.4 in a recording.
    static const bool graphs_on = [] {
        const char *e = std::getenv("FULMEN_INK2_GRAPHS");
        return !e || *e != '0';
    }();
    constexpr size_t kMaxGraphs = 48;
    bool ran_graph = false;
    if (graphs_on && !sections && !per_kernel) {
        const std::vector<int64_t> key = s.graph_key();
        auto it = key.empty() ? graphs.end() : graphs.find(key);
        if (it != graphs.end() && it->second.exec && it->second.gen != mem_gen) graph_release(it->second.exec), it->second.exec = nullptr;
        if (key.empty()) {
        } else if (it == graphs.end()) {
            if (graphs.size() >= kMaxGraphs) {  // the least recently replayed goes
                auto lru = graphs.begin();
                for (auto j = graphs.begin(); j != graphs.end(); ++j)
                    if (j->second.used < lru->second.used) lru = j;
                if (lru->second.exec) graph_release(lru->second.exec);
                graphs.erase(lru);
            }
            graphs[key].used = ++graph_clock;
        } else if (it->second.fails < 2) {
            Graph &g = it->second;
            g.used = ++graph_clock;
            if (!g.exec) {
                const uint64_t gen0 = mem_gen;
                if (graph_begin()) {
                    bool good = true;
                    try {
                        encode();
                    } catch (const std::exception &ex) {
                        good = false, why = ex.what();
                    }
                    void *ex = graph_end();
                    if (good && !failed && ex && mem_gen == gen0) {
                        g.exec = ex, g.gen = mem_gen, g.dispatches = dispatches;
                    } else {
                        // nothing recorded has run: the step runs directly below
                        if (ex) graph_release(ex);
                        if (++g.fails == 2) std::fprintf(stderr, "ink2 cuda: a step's shape not recorded (%s)\n", why.c_str());
                        failed = false, why.clear(), dispatches = 0;
                    }
                }
            }
            if (g.exec) graph_launch(g.exec), dispatches = g.dispatches, ran_graph = true;
        }
    }
    if (!ran_graph) encode();
    flush(false);
    const bool ok = wait() && !failed;
    dev_logits = logits ? nullptr : static_cast<float *>(raw(lg));
    if (ok && logits) download(lg, logits, size_t(R * V) * 4);
    if (ok && chk_on && s.chk.ok()) {
        std::vector<float> r(128);
        download(s.chk, r.data(), 128 * 4);
        std::string line = "ink2 attnpf check: rows " + std::to_string(N) + ", max |diff| / max |attntc| by visit:";
        char buf[40];
        for (int i = 0; i < 64; ++i)
            if (r[size_t(64 + i)] > 0.0f) std::snprintf(buf, sizeof buf, " %d:%.2g/%.2g", i, r[size_t(i)], r[size_t(64 + i)]), line += buf;
        std::fprintf(stderr, "%s\n", line.c_str());
    }
    if (ok && range_on && s.rng.ok()) {
        std::vector<float> r(64);
        download(s.rng, r.data(), 64 * 4);
        std::string line = "ink2 range: rows " + std::to_string(N) + ", max |h| by visit:";
        char buf[24];
        float top = 0.0f;
        for (int i = 0; i < std::min(s.exec_i, 64); ++i) std::snprintf(buf, sizeof buf, " %.0f", r[size_t(i)]), line += buf, top = std::max(top, r[size_t(i)]);
        std::snprintf(buf, sizeof buf, " | max %.1f", top), line += buf;
        std::fprintf(stderr, "%s\n", line.c_str());
    }
    else if (!ok) why_out = why;
    wall_ms = ms_since(wall0);
    if (sections) {
        std::string line = "   GPU sections (ms):";
        char buf[96];
        for (auto &kv : sec_ms) {
            std::snprintf(buf, sizeof buf, " %s %.1f/%d;", kv.first.c_str(), kv.second, sec_n[kv.first]);
            line += buf;
        }
        std::fprintf(stderr, "%s\n", line.c_str());
        sec_ms.clear();
        sec_n.clear();
    }
    return ok;
}

bool Ink2Gpu::draft(int n, const int32_t *slots, const int32_t *pos, const int32_t *last_row, const int32_t *next, const float *emb,
                    const int32_t *page_table, int k, int32_t *out, float *conf, std::string &why_out) {
    Ink2Gpu *m = this;
    const Ink2GpuMtp &T = M.mtp;
    if (!ready || !T.on || n <= 0 || k <= 0 || k >= T.block) {
        why_out = "no draft head, or a draft count outside its block";
        return false;
    }
    const auto wall0 = std::chrono::steady_clock::now();
    const sk_ink2_dims &d = M.d;
    const sk_exec_opts &o = M.o;
    const int64_t B = T.block, S = n, N = S * B, H = d.hidden, V = d.out_vocab, R = T.rank, I = T.inter;
    const int64_t Hq = T.hq, Hk = T.hk, D = T.d, G = Hq / Hk, Cq = Hq * D, Ck = Hk * D, SK = S * k;
    static const sk_step_plan none{};
    // the attention of every sequence in one launch: the device's dattn (f32 activations, half pools)
    constexpr int64_t kDattnBlocks = 264;
    static const bool dat_check = std::getenv("FULMEN_INK2_DATTN_CHECK") != nullptr;
    const bool dat = has("dattn") && has("dattn2") && D == 128 && B * G <= 32 && kvsz == 2 && asz == 4;
    failed = false, gpu_ms = 0, dispatches = 0;
    if (size_t(N + kPad) > arena_rows) arena_free.clear(), arena_clear(), arena_rows = size_t(N + kPad);
    Step s(m, none, N, H, d.conv_k);
    const size_t pt_bytes = size_t(o.n_slots) * size_t(o.max_pages_per_seq) * 4;
    s.taps = sb("taps", 16);  // the last step's
    s.rowinfo = sb("d_rowinfo", size_t(N) * 16), s.pt = sb("pt", pt_bytes);
    Buf lrows = sb("d_lrows", size_t(S) * 4), sel = sb("d_sel", size_t(SK) * 4), prev = sb("d_prev", size_t(S) * 4);
    Buf toks = sb("d_toks", size_t(SK) * 4), state = sb("d_state", size_t(S * R) * 4), neg = sb("d_neg", size_t(N * Hq) * 4);
    FB x = take();
    if (failed) {
        why_out = why;
        return false;
    }
    {
        std::vector<uint32_t> ri(size_t(N) * 4), lr(static_cast<size_t>(S)), pv(static_cast<size_t>(S)), sl(static_cast<size_t>(SK));
        std::vector<float> xr(size_t(N * H));
        for (int64_t q = 0; q < S; ++q) {
            for (int64_t j = 0; j < B; ++j) {
                const size_t r = size_t(q * B + j);
                ri[4 * r] = uint32_t(slots[q]), ri[4 * r + 1] = uint32_t(pos[q] + j), ri[4 * r + 2] = uint32_t(q * B), ri[4 * r + 3] = uint32_t(q);
                std::memcpy(xr.data() + r * size_t(H), j == 0 ? emb + q * H : T.mask, size_t(H) * 4);
            }
            lr[size_t(q)] = uint32_t(last_row[q]), pv[size_t(q)] = uint32_t(next[q]);
            for (int i = 0; i < k; ++i) sl[size_t(q * k + i)] = uint32_t(q * B + 1 + i);
        }
        const std::vector<float> zero(size_t(S * R), 0.0f), ng(size_t(N * Hq), -1e30f);
        upload(s.rowinfo, ri.data(), ri.size() * 4), upload(*x, xr.data(), xr.size() * 4), upload(lrows, lr.data(), lr.size() * 4);
        upload(prev, pv.data(), pv.size() * 4), upload(sel, sl.data(), sl.size() * 4), upload(s.pt, page_table, pt_bytes);
        upload(state, zero.data(), zero.size() * 4), upload(neg, ng.data(), ng.size() * 4);
    }
    begin();
    // the recurrent head's feature: of each sequence's last position
    Buf fr = m->sb("d_fr", size_t(S + kPad) * size_t(H) * m->asz);
    s.mixnorm(lrows, S, int(T.layers.size()), T.m_dflare, fr);
    mark("draft: feature");
    const size_t hb = size_t(N + kPad) * size_t(H) * m->asz, pool_bytes = size_t(o.n_pages) * size_t(o.page) * size_t(Ck) * m->kvsz;
    Buf xa = m->sb("xq", hb), q = m->sb("q", size_t(N * Cq) * 4), kb = m->sb("k", size_t(N * Ck) * 4), vb = m->sb("v", size_t(N * Ck) * 4);
    Buf qh = m->sb("qh", size_t(Hk * N * G + kPad) * size_t(D) * m->asz), xo = m->sb("xo", size_t(N + kPad) * size_t(Cq) * m->asz);
    Buf gt = m->sb("d_gate", size_t(N * I) * 4), up = m->sb("d_up", size_t(N * I) * 4), act = m->sb("d_act", size_t(N + kPad) * size_t(I) * m->asz);
    FB sum = x;
    for (size_t li = 0; li < T.layers.size(); ++li) {
        const Ink2GpuMtpLayer &L = T.layers[li];
        s.rms(*sum, L.in_norm, xa);
        m->batch(true);  // (independent: one launch, or one GEMM on their fused copy)
        s.gemm(L.q, Cq, H, xa, q, N), s.gemm(L.k, Ck, H, xa, kb, N), s.gemm(L.v, Ck, H, xa, vb, N);
        m->batch(false);
        mark("draft: q k v products");
        PC p;
        p.a[0] = uint32_t(D), p.a[1] = uint32_t(Hq), p.a[2] = uint32_t(G), p.a[3] = uint32_t(N), p.f[0] = d.rms_eps, p.f[1] = std::log(T.theta);
        if (!s.normrope(q, L.q_norm, D, Hq, 0, G, qh, Buf(), T.theta))
            m->run("normrope_q", 0, p, {q, s.vec(L.q_norm, D), s.rowinfo, qh}, size_t(Hq), size_t(N));
        p.a[1] = uint32_t(Hk), p.a[2] = uint32_t(o.page), p.a[3] = uint32_t(o.max_pages_per_seq), p.a[4] = 0;
        if (!s.normrope(kb, L.k_norm, D, Hk, 1, 1, kb, Buf(), T.theta))
            m->run("normrope_k", 0, p, {kb, s.vec(L.k_norm, D), s.rowinfo, s.pt, kb, kb}, size_t(Hk), size_t(N));
        mark("draft: q k v norm, rope");
        Buf kp = m->ref(T.dk[li], pool_bytes), vp = m->ref(T.dv[li], pool_bytes);
        // a sequence at a time: scores, softmax, values (7 dispatches each)
        auto chain = [&](Buf out) {
            for (int64_t sq = 0; sq < S; ++sq) {
                const int64_t p0 = pos[sq], lo = L.local ? std::max<int64_t>(0, p0 - T.window) : 0, nk = p0 - lo, nt = nk + B, nG = B * G;
                const int64_t ldT = int64_t(m->row_floats(size_t(nt))), nch = (nt + 63) / 64, nchc = (nk + 63) / 64;
                Buf Sc = m->sb("S", size_t(Hk * nG * ldT) * 4), cm = m->sb("cm", size_t(Hk * nG * nch) * 4), cs = m->sb("cs", size_t(Hk * nG * nch) * 4);
                Buf den = m->sb("den", size_t(Hk * nG) * 4), part = m->sb("pv_part", size_t(Hk * nG * std::max<int64_t>(1, nchc) * D) * 4);
                PC a;
                a.a[0] = uint32_t(G), a.a[1] = uint32_t(nt), a.a[2] = uint32_t(ldT), a.a[3] = 0, a.a[4] = 0, a.a[5] = uint32_t(lo + nt);
                a.a[6] = uint32_t(lo), a.a[7] = uint32_t(Hq), a.a[8] = 1, a.a[9] = uint32_t(sq * B), a.a[10] = uint32_t(nch), a.a[11] = uint32_t(nG);
                a.a[12] = uint32_t(D), a.a[13] = uint32_t(slots[sq]), a.a[14] = uint32_t(o.page), a.a[15] = uint32_t(o.max_pages_per_seq);
                a.f[0] = 1.0f / std::sqrt(float(D)), a.f[1] = float(Hk), a.f[2] = float(N * G), a.f[3] = float(B);
                if (nk > 0) m->run("attn_qk", 16, a, {kp, qh, Sc, s.pt}, size_t(nk), size_t((nG + 15) / 16), size_t(Hk));
                m->run("dblock_qk", 0, a, {qh, kb, Sc}, size_t(B), size_t(nG), size_t(Hk));
                m->run("sm_a", 0, a, {Sc, neg, cm}, size_t(nch), size_t(nG), size_t(Hk));
                m->run("sm_b", 0, a, {Sc, neg, cm, cs}, size_t(nch), size_t(nG), size_t(Hk));
                m->run("sm_den", 0, a, {neg, cm, cs, den}, size_t(nG), size_t(Hk));
                PC c = a;
                c.a[1] = uint32_t(nk), c.a[10] = uint32_t(nchc);
                if (nk > 0) m->run("pv1", 0, c, {Sc, vp, s.pt, den, part}, size_t(nchc), size_t(nG * D / 4), size_t(Hk));
                PC e = a;
                e.a[10] = uint32_t(nchc);
                m->run("dpv2", 0, e, {part, Sc, vb, den, out}, size_t(D / 4), size_t(nG), size_t(Hk));
            }
        };
        if (dat) {
            // every sequence in one launch (the device's dattn), the keys split so that ~two blocks
            // an SM's worth run, 32 keys a split at least; dattn2 adds the splits up
            int64_t most = 0;
            for (int64_t sq = 0; sq < S; ++sq) most = std::max<int64_t>(most, pos[sq] - (L.local ? std::max<int64_t>(0, pos[sq] - T.window) : 0) + B);
            const int64_t units = S * Hk, want = (kDattnBlocks + units - 1) / units;
            const int64_t ks = std::max<int64_t>(32, ((most + want - 1) / want + 31) / 32 * 32), ns = (most + ks - 1) / ks;
            PC a;
            a.a[0] = uint32_t(G), a.a[1] = uint32_t(Hk), a.a[2] = uint32_t(Hq), a.a[3] = uint32_t(N * G), a.a[4] = uint32_t(B);
            a.a[5] = uint32_t(o.page), a.a[6] = uint32_t(o.max_pages_per_seq), a.a[7] = uint32_t(L.local ? T.window : 0);
            a.a[8] = uint32_t(ns), a.a[9] = uint32_t(ks), a.f[0] = 1.0f / std::sqrt(float(D));
            Buf part = ns > 1 ? m->sb("dattn_part", size_t(units * ns) * 32 * size_t(D + 2) * 4) : xo;
            m->run("dattn", 0, a, {qh, kb, vb, kp, vp, s.pt, s.rowinfo, xo, part}, 256, size_t(units * ns));
            if (ns > 1) m->run("dattn2", 0, a, {part, xo}, 256, size_t(units));
            if (dat_check) {  // FULMEN_INK2_DATTN_CHECK: the chain beside it, both read back and compared
                Buf ref = m->sb("dattn_ref", size_t(N + kPad) * size_t(Cq) * 4);
                chain(ref);
                flush(true);
                wait();
                std::vector<float> got(size_t(N * Cq)), want_(size_t(N * Cq));
                download(xo, got.data(), got.size() * 4), download(ref, want_.data(), want_.size() * 4);
                double diff = 0, mag = 0;
                for (size_t i = 0; i < got.size(); ++i) diff = std::max(diff, double(std::fabs(got[i] - want_[i]))), mag = std::max(mag, double(std::fabs(want_[i])));
                std::fprintf(stderr, "ink2 dattn check: layer %zu, %lld sequences, keys <= %lld (%lld splits of %lld): max |diff| %.3g of max |x| %.3g\n", li,
                             static_cast<long long>(S), static_cast<long long>(most), static_cast<long long>(ns), static_cast<long long>(ks), diff, mag);
            }
        } else {
            chain(xo);
        }
        mark("draft: attention");
        FB at = m->take(), s2 = m->take(), mo = m->take(), nx = m->take();
        PC w;
        w.a[0] = uint32_t(H);
        s.gemm(L.o, H, Cq, xo, *at, N);
        mark("draft: o");
        m->run("add2", 0, w, {*sum, *at, *s2}, size_t(H / 4), size_t(N));
        s.rms(*s2, L.post_norm, xa);
        m->batch(true);
        s.gemm(L.gate, I, H, xa, gt, N), s.gemm(L.up, I, H, xa, up, N);
        m->batch(false);
        mark("draft: gate, up");
        PC wi;
        wi.a[0] = uint32_t(I);
        m->run("silu_mul", 0, wi, {gt, up, act}, size_t(I / 4), size_t(N));
        mark("draft: silu");
        s.gemm(L.down, H, I, act, *mo, N);
        mark("draft: down");
        m->run("add2", 0, w, {*s2, *mo, *nx}, size_t(H / 4), size_t(N));
        sum = nx;
        mark("draft: add, norm");
    }
    // the mask rows drafted: their logits through the model's head, and the recurrent head's inputs
    Buf xh = m->sb("xf", hb), xsel = m->sb("xsel", size_t(SK + kPad) * size_t(H) * m->asz), base = m->sb("d_base", size_t(SK * V) * 4);
    Buf cat = m->sb("d_cat", size_t(SK + kPad) * size_t(2 * H) * m->asz), cond = m->sb("d_cond", size_t(SK * 3 * R) * 4);
    s.rms(*sum, T.norm, xh);
    PC g;
    g.a[0] = uint32_t(H), g.a[1] = uint32_t(k);
    m->run("rowgather", 0, g, {xh, sel, xsel}, size_t(H / 4), size_t(SK));
    mark("draft: norm, gather");
    s.gemm(m->M.lm_head, V, H, xsel, base, SK);
    mark("draft: lm_head");
    m->run("dcat", 0, g, {xh, sel, fr, cat}, size_t(H / 4), size_t(SK));
    s.gemm(T.rnn_x, 3 * R, 2 * H, cat, cond, SK);
    mark("draft: logits");
    // the chain: each draft from the state and the draft before it
    const int64_t chunks = (V + 255) / 256;
    Buf u = m->sb("d_u", size_t(S * 3 * R) * 4), lat = m->sb("d_lat", size_t(S + kPad) * size_t(R) * m->asz), low = m->sb("d_low", size_t(S * V) * 4);
    Buf cv = m->sb("d_cv", size_t(S * chunks) * 4), ci = m->sb("d_ci", size_t(S * chunks) * 4);
    Buf csum = m->sb("d_cs", size_t(S * chunks) * 4), cf = m->sb("d_conf", size_t(SK) * 4);
    // the device's own (a step and its gate in one, the state double-buffered; the argmax over
    // ~two blocks an SM's worth of chunks), else the shared kernels
    const bool mko = has("mkstep") && has("mkmax1") && has("mkmax2") && R % 32 == 0 && R <= 512 && asz == 4;
    const int64_t mnc = std::clamp<int64_t>((2 * kDattnBlocks + S - 1) / S, 1, 256);
    Buf state2 = mko ? m->sb("d_state2", size_t(S * R) * 4) : state, mkp = mko ? m->sb("d_mkpart", size_t(S * mnc) * 12) : cv;
    for (int i = 0; i < k; ++i) {
        PC r;
        r.a[0] = uint32_t(R), r.a[1] = uint32_t(k), r.a[2] = uint32_t(i), r.a[3] = uint32_t(3 * R);
        if (mko) {
            const Buf si = i % 2 ? state2 : state, so = i % 2 ? state : state2;
            m->run("mkstep", 0, r, {m->ref(T.rnn_s, size_t(3 * R * 2 * R) * 2), si, m->ref(T.w1, 4), prev, cond, s.vec(T.rnn_b, 3 * R), so, lat},
                256, size_t(S * (R / 32)));
        } else {
            m->run("mk_step", 0, r,
                {m->ref(T.rnn_s, size_t(3 * R * 2 * R) * 2), state, m->ref(T.w1, 4), prev, cond, u, s.vec(T.rnn_b, 3 * R)}, size_t(3 * R),
                size_t(S));
            m->run("mk_gate", 0, r, {u, state, lat}, size_t(R), size_t(S));
        }
        s.gemm(T.fold, V, R, lat, low, S);
        PC x2;
        x2.a[0] = uint32_t(V), x2.a[1] = uint32_t(k), x2.a[2] = uint32_t(i), x2.a[3] = uint32_t(mko ? mnc : chunks), x2.f[0] = d.logit_softcap;
        if (mko) {
            m->run("mkmax1", 0, x2, {base, low, s.vec(T.fold_b, V), mkp}, 256, size_t(S * mnc));
            m->run("mkmax2", 0, x2, {mkp, prev, toks, cf}, 32, size_t(S));
        } else {
            m->run("mk_max1", 0, x2, {base, low, s.vec(T.fold_b, V), cv, ci, csum}, size_t(chunks), size_t(S));
            m->run("mk_max2", 0, x2, {cv, ci, prev, toks, csum, cf}, size_t(S));
        }
    }
    mark("draft: chain");
    flush(false);
    const bool ok = wait() && !failed;
    if (ok) download(toks, out, size_t(SK) * 4), download(cf, conf, size_t(SK) * 4);
    else why_out = why;
    if (std::getenv("FULMEN_INK2_PROF"))
        std::fprintf(stderr, "ink2 draft: %d sequences x %d tokens, %.1f ms: device %.1f ms in %lld dispatches\n", n, k, ms_since(wall0),
                     gpu_ms, static_cast<long long>(dispatches));
    if (sections) {  // the call's own (not folded into the next step's)
        std::string line = "   draft sections (ms):";
        char buf[96];
        for (auto &kv : sec_ms) {
            std::snprintf(buf, sizeof buf, " %s %.2f/%d;", kv.first.c_str(), kv.second, sec_n[kv.first]);
            line += buf;
        }
        std::fprintf(stderr, "%s\n", line.c_str());
        sec_ms.clear();
        sec_n.clear();
    }
    return ok;
}

}  // namespace fulmen
