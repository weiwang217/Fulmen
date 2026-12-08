// SPDX-License-Identifier: Apache-2.0
// ink2_gpu.h - Inkling 2's whole step on a GPU: the graph, and what a device gives it.
//
// A step (a prompt chunk or one token of every running sequence) is a few thousand dispatches of
// the kernels in ink2_kernels.inc, encoded without the host in between; the host writes the step's
// embeddings and tables, waits once, and reads the logits. The graph (ink2_graph.cpp) is the same
// for every device; a device (Metal: metal/ink2_metal.mm, CUDA: cuda/ink2_cuda.cu, the host for
// the tests: ink2_emu.cpp) compiles the kernels, owns the memory and runs dispatches in order.
//
// Memory: the dense matrices, the cache pools and the convolution histories are allocated by the
// device (alloc) and addressed by the executor through plain pointers: the host's own memory on a
// Mac, memory that moves to the GPU when it first reads it on CUDA (the executor's rare writes to
// it, a new sequence's histories, move those pages back and forth).
#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "fulmen_exec.h"

namespace fulmen {

class Backend;

// A layer as the executor holds it. Matrices are bf16 [rows][cols] in Ink2Gpu::alloc memory;
// vectors f32 (copied when they are not in such memory); taps [tap][channel].
struct Ink2GpuLayer {
    bool sliding = false, loop = false;
    int hq = 0, hk = 0, d = 0, extent = 0;
    const void *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr, *og = nullptr, *sink = nullptr, *rel = nullptr;
    const void *router = nullptr, *k_wp = nullptr, *v_wp = nullptr;
    const void *c_down[4] = {}, *c_forget[4] = {}, *c_gain[4] = {};
    const float *attn_query = nullptr, *mlp_query = nullptr, *q_scale = nullptr, *rel_scale = nullptr, *rel_proj = nullptr;
    const float *post_norm = nullptr, *router_bias = nullptr, *in_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
    const float *v_norm = nullptr;
    const float *attn_conv = nullptr, *mlp_conv = nullptr, *k_conv = nullptr, *v_conv = nullptr, *k_static = nullptr;
    const float *v_static = nullptr;
};

// The model's draft head (DSpark; mtp.safetensors): a block of `block` rows (the last sampled token,
// then mask rows) attends, without a mask, to keys and values made from the target's features at
// every earlier position and to itself, and a small recurrent head turns the mask rows into a
// chain of tokens. Matrices bf16, vectors f32, as the executor holds them.
struct Ink2GpuMtpLayer {
    bool local = false;  // sees the last `window` positions before the block, else all
    const void *q = nullptr, *k = nullptr, *v = nullptr, *k_ctx = nullptr, *v_ctx = nullptr, *o = nullptr;
    const void *gate = nullptr, *up = nullptr, *down = nullptr;
    const float *dflare = nullptr, *in_norm = nullptr, *post_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
    const float *k_norm_ctx = nullptr;
};
struct Ink2GpuMtp {
    bool on = false;
    int hq = 0, hk = 0, d = 0, inter = 0, window = 0, block = 0, rank = 0;
    float theta = 0;
    int taps[4] = {};  // the visits (in running order) whose input is a feature; the last: the final norm's output
    std::vector<Ink2GpuMtpLayer> layers;
    const float *alpha = nullptr;  // [layers + 1][4]: each layer's mix of the taps, then the recurrent head's
    const float *mask = nullptr, *norm = nullptr, *m_dflare = nullptr, *rnn_b = nullptr, *fold_b = nullptr;
    // rnn_s [3 rank][2 rank] (state | previous token), rnn_x [3 rank][2 hidden] (row | feature),
    // w1 [vocab][rank], fold [out_vocab][rank] (lm_head x hidden_out; fold_b its bias)
    const void *rnn_s = nullptr, *rnn_x = nullptr, *w1 = nullptr, *fold = nullptr;
    std::vector<float *> dk, dv;  // [layer]: the context's keys and values, pools laid out as the model's
};

struct Ink2GpuModel {
    Ink2GpuMtp mtp;
    sk_ink2_dims d{};
    sk_exec_opts o{};
    std::vector<Ink2GpuLayer> layers;
    const void *lm_head = nullptr;
    const float *final_norm = nullptr, *out_query = nullptr, *msg_queries = nullptr;
    // state, in Ink2Gpu::alloc memory: per visit the key and value pools ([page][kv head][position
    // in page][head width], f32 or half as the device was created), the convolution histories ([slot][vis_off.back()] floats, a
    // visit's at vis_off[visit]: keys, values, attention output, mlp output, K - 1 rows each)
    std::vector<float *> kpool, vpool;
    float *conv = nullptr;
    std::vector<int64_t> vis_off;
    // what a rejected draft puts back (the executor's drop_tail): [slot][undo_stride] floats, per
    // history the last undo_rows + K - 1 rows of [history, the step's rows], laid out as conv with
    // undo_rows + K - 1 rows where it has K - 1
    float *undo = nullptr;
    int64_t undo_stride = 0, undo_rows = 0;
    // null, or [page][vis_off.back()] floats: the histories after each page's last position, laid
    // out as a slot's (the prefix cache starts sequences from them)
    float *tails = nullptr;
    // int8 codes with a scale per row in place of bf16, half the bytes a step reads: the layers'
    // projections and routers (q, k, v, o, the output gate, the relative bias); the lm_head. Their
    // bf16 memory is freed by Ink2Gpu::setup: the pointers above then only name them.
    bool w8_dense = false, w8_head = false;
    // null, or the embedding table in Ink2Gpu::alloc memory ([vocab][hidden], bf16, or f32 when
    // embed_f32) and the embeddings' norm gain: with the device's embnorm, step() then takes h0 null
    // and makes the step's normalised embeddings from pl.tokens itself (a 6801-token chunk's were
    // ~56 ms of host work and a 60 MB copy, the device idle meanwhile)
    const void *embed = nullptr;
    bool embed_f32 = false;
    const float *embed_norm = nullptr;
};

struct Ink2Gpu {
    // A buffer of the device, from an offset on. What h is is the device's business.
    struct Buf {
        void *h = nullptr;
        size_t off = 0;
        bool h16 = false;  // a GEMM input held as fp16 rows (dense16: a prompt chunk's, written so by its producer)
        bool ok() const { return h != nullptr; }
    };
    // A dispatch's parameters: the kernels' P
    struct PC {
        uint32_t a[16] = {};
        float f[4] = {};
    };
    using FB = std::shared_ptr<Buf>;  // an [N][hidden] f32 buffer of the step, back in the arena when dropped

    virtual ~Ink2Gpu() = default;
    virtual const char *device() const = 0;
    // What the executor's host paths can address and the device reads: zeroed. Null when it cannot be had.
    virtual void *alloc(size_t bytes) = 0;
    // An alloc that is no longer used (the bf16 of a matrix held as int8)
    virtual void release(const void *) {}
    // The end of setup: what the host wrote into allocs may move to where the device reads it
    virtual void settle() {}

    // A layer's expert stacks (the pointers as sk_exec_set_ink2_experts takes them; fmt
    // SK_XFMT_NVFP4 or SK_XFMT_MXFP8). False when the device cannot hold them.
    bool add_layer(int layer, int fmt, int n_experts, int hidden, int inter, const uint8_t *w13, const uint8_t *s13,
                   const float *f13, const uint8_t *w2, const uint8_t *s2, const float *f2);
    // The model for step. False (why) when a shape is outside what the kernels take: the executor
    // then stays on the CPU.
    bool setup(const Ink2GpuModel &model, std::string &why);
    // One step: h0 [n_tokens][hidden] the normalised embeddings; logits [n_rows][out_vocab],
    // softcapped. Blocks until the device is done. False on a device error (the state is then undefined).
    // logits null: they stay on the device, at dev_logits (where raw gives an address), for sampler().
    // h0 null: the device makes them from pl.tokens (embeds())
    bool step(const sk_step_plan &pl, const float *h0, float *logits, std::string &why);
    bool embeds() const { return ready && M.embed && M.embed_norm && has("embnorm"); }
    float *dev_logits = nullptr;
    // A backend on the same device and stream whose sampling ops take dev_logits (null: none; the
    // host samples the downloaded logits)
    virtual Backend *sampler() { return nullptr; }
    // Drafts for n sequences after a step: sequence i (slot slots[i]) holds pos[i] positions, its
    // last one was row last_row[i] of the last step, and the token sampled there is next[i], whose
    // normalised embedding is emb[i]. k tokens each into out [n][k] (k < the block), and into conf
    // each one's probability under the head's softcapped logits. page_table as a step's.
    bool draft(int n, const int32_t *slots, const int32_t *pos, const int32_t *last_row, const int32_t *next, const float *emb,
               const int32_t *page_table, int k, int32_t *out, float *conf, std::string &why);
    // The last step: device execution and host wall milliseconds, dispatches encoded.
    void last(double *gpu, double *wall, int64_t *n) const { *gpu = gpu_ms, *wall = wall_ms, *n = dispatches; }

    struct Stack {
        Buf w, s, f;
    };
    // ---- what a device implements for the graph ----------------------------------------------
    // A named buffer of the step, at least `bytes` (kept from step to step, grown when needed)
    virtual Buf sb(const char *name, size_t bytes) = 0;
    // Host memory as a buffer: inside an alloc, or copied once (by its pointer: such memory is
    // never written again)
    virtual Buf ref(const void *p, size_t bytes) = 0;
    // A buffer of its own holding these bytes now (the caller's memory may be gone after the call)
    virtual Buf copy(const void *p, size_t bytes) = 0;
    // An expert stack's bytes (a mapped checkpoint's: wrapped where the device can, else copied)
    virtual Buf experts(const void *p, size_t bytes) = 0;
    // Whether a stack that starts at p can be read a 32-bit word at a time
    virtual bool experts_words(const void *p) const { return reinterpret_cast<uintptr_t>(p) % 4 == 0; }
    // A buffer for the arena (take); arena_clear frees them all (none is in use then)
    virtual Buf fresh(size_t bytes) = 0;
    virtual void arena_clear() = 0;
    // Host bytes into a buffer before the dispatches that read it are encoded; a buffer's bytes
    // back after wait
    virtual void upload(Buf b, const void *src, size_t bytes) = 0;
    virtual void download(Buf b, void *dst, size_t bytes) = 0;
    // a buffer's address for sampler()'s ops (null: it has none)
    virtual void *raw(Buf) { return nullptr; }
    // Thread grid [x][y][z] of a kernel ("name", tile size or 0) over the buffers, after every
    // dispatch before it
    virtual void dispatch(const char *kernel, int tile, const PC &p, const Buf *bufs, int n, size_t x, size_t y, size_t z) = 0;
    // The step's encoding starts; what was encoded goes to the device (more: and encoding goes
    // on); everything sent is done (false: a device error, in why; adds to gpu_ms)
    virtual void begin() = 0;
    virtual void flush(bool more) = 0;
    virtual bool wait() = 0;
    // Floats a row of a [rows][cols] matrix takes in the layout matmul wants (a multiple of 4)
    virtual size_t row_floats(size_t cols) const { return (cols + 3) / 4 * 4; }
    // O [heads][n][D] = S [heads][n][nk] V [heads][nk][D], rows of ldT, ldD and ldD floats, by the
    // device's own matrix product. False: it has none (the graph then uses the pv kernels).
    virtual bool matmul(Buf, Buf, Buf, int64_t /*heads*/, int64_t /*n*/, int64_t /*nk*/, int64_t /*D*/, int64_t /*ldT*/,
                        int64_t /*ldD*/) {
        return false;
    }

    // S [heads][n][nk] = Q [heads][n][D] K^T, K [heads][nk][D] in rows of ldK floats, S in rows of
    // ldT, a head's queries q_rows rows apart, by the device's matrix product (where qk_mm says
    // it has one for the scores too).
    virtual bool scores_mm(Buf /*K*/, Buf /*Q*/, Buf /*S*/, int64_t /*heads*/, int64_t /*n*/, int64_t /*nk*/, int64_t /*D*/,
                           int64_t /*ldT*/, int64_t /*ldK*/, int64_t /*q_rows*/) {
        return false;
    }
    // A matrix product of the device's own for the dense matrices. False: it has none for these
    // shapes, and the graph dispatches the shared kernels.
    // y [n][rows] = x [n][cols] W^T (x: activations, rows of padding after them; W: bf16, or int8
    // codes with a scale per row in sc; cap: the softcap, 0 for none)
    virtual bool dense(Buf /*W*/, bool /*w8*/, Buf /*sc*/, int64_t /*rows*/, int64_t /*cols*/, Buf /*x*/, Buf /*y*/,
                       int64_t /*n*/, float /*cap*/) {
        return false;
    }
    // dense() takes x as fp16 rows (Buf::h16) for products of at least n rows: their producers may write
    // them so (the same numbers: dense rounds an f32 x to fp16 itself). 0: never.
    virtual int64_t dense16_rows() const { return 0; }
    // experts_packed / experts_contrib take x as fp16 rows (Buf::h16) too (their kernels round it so)
    virtual bool experts_x16() const { return false; }
    // Between batch(true) and batch(false) the graph's dense products do not read one another's
    // results, nor do consecutive dispatches of one kernel: a device may run such as one.
    virtual void batch(bool /*on*/) {}
    // A layer's expert stacks taken whole into a form of the device's own (the arguments are
    // add_layer's); the graph then asks experts_packed for the layer's experts and holds no stack.
    // False: the device keeps the stacks as released (experts) and the graph's kernels read them.
    virtual bool pack_experts(int /*layer*/, int /*fmt*/, int /*n_experts*/, int /*hidden*/, int /*inter*/, const uint8_t * /*w13*/,
                              const uint8_t * /*s13*/, const float * /*f13*/, const uint8_t * /*w2*/, const uint8_t * /*s2*/,
                              const float * /*f2*/) {
        return false;
    }
    // out [n][hidden] = sum over a row's k experts of wt * down(glu(gate / up(x))), for a layer that
    // pack_experts took: x [n][hidden] f32, idx and wt [n][k] as the router's kernel leaves them
    virtual bool experts_packed(int /*layer*/, Buf /*x*/, Buf /*idx*/, Buf /*wt*/, Buf /*out*/, int64_t /*n*/) { return false; }
    // ... without the sum over a row's k experts: the buffer of [n][k][hidden] weighted outputs (the
    // sconvh kernel then sums them, a[11] = k), or none (not had: experts_packed then)
    virtual Buf experts_contrib(int /*layer*/, Buf /*x*/, Buf /*idx*/, Buf /*wt*/, int64_t /*n*/) { return Buf(); }
    // CUDA graphs: the launches encoded between graph_begin and graph_end recorded (not run), for
    // graph_launch to replay. graph_end ends the recording whatever happened (null: it failed).
    virtual bool graph_begin() { return false; }
    virtual void *graph_end() { return nullptr; }
    virtual void graph_launch(void *) {}
    virtual void graph_release(void *) {}
    // bumped by the device whenever a buffer a recorded launch may hold is replaced or freed
    uint64_t mem_gen = 0;
    // Whether the device has a kernel of its own by this name: one dispatch (grid: threads a
    // block wants, blocks) for what the graph otherwise does in several shared ones. The names,
    // their buffers and parameters: where ink2_graph.cpp asks.
    virtual bool has(const char * /*kernel*/) const { return false; }

    // The executor's own changes to memory from alloc, where a device would rather make them
    // itself than have the host write its memory (false: it would not, and the host writes).
    // Done when the call returns.
    // dst[t[3 i] + j] = src[t[3 i + 1] + j] for j < t[3 i + 2], i < n (floats; dst and src from alloc)
    virtual bool copy_floats(float * /*dst*/, const float * /*src*/, const uint64_t * /*t*/, int /*n*/) { return false; }
    virtual bool zero_bytes(void * /*p*/, size_t /*bytes*/) { return false; }

    // ---- the graph's side ---------------------------------------------------------------------
    struct LayerBufs {
        int fmt = -1;
        bool words = false;  // the stacks start on 4-byte boundaries: the kernels read words
        bool packed = false; // the device holds the layer's experts itself (pack_experts): no stacks here
        Stack x13, x2;
    };
    void run(const char *kernel, int tile, const PC &p, std::initializer_list<Buf> bufs, size_t x, size_t y = 1, size_t z = 1);
    // a dispatch a device made itself (dense, experts_packed): counted and profiled like run's
    void ran(const char *label);
    FB take();
    // FULMEN_INK2_PROF=2: what was encoded since the last mark ran as `label`
    void mark(const char *label, bool kernel = false);

    size_t asz = 2, kvsz = 2;  // bytes an activation, a cache element (set by the device)
    Ink2GpuModel M;
    bool ready = false;
    std::map<int, LayerBufs> xl;
    // attnpf's tables of a layer's bias columns by distance, fp16 [extent][d_rel], by the rel_proj they come from
    std::map<const void *, std::vector<uint16_t>> proj16;
    Buf lut;  // e4m3 codes as floats
    // matrices held as int8 with a scale per row (Ink2GpuModel::w8_*): the bf16's address -> (codes, scales)
    std::map<const void *, std::pair<const void *, const float *>> w8;
    // a sequence's runs of this many rows or more multiply their values by matmul (FULMEN_INK2_METAL_PV_MIN)
    int64_t pv_min = 32;
    bool qk_mm = false;  // such runs' scores by scores_mm too (set by the device)
    // steps of this many rows or more take their experts by expert (a row of an expert's matrix
    // read once for its tokens), fewer pair by pair (set by the device)
    int64_t sort_from = 16;
    // a decode step's recorded launches by its shape (step): replayed while mem_gen stays as recorded
    struct Graph {
        void *exec = nullptr;
        uint64_t gen = 0, used = 0;
        int64_t dispatches = 0;
        int fails = 0;
    };
    std::map<std::vector<int64_t>, Graph> graphs;
    uint64_t graph_clock = 0;
    void graphs_clear() {
        for (auto &kv : graphs)
            if (kv.second.exec) graph_release(kv.second.exec);
        graphs.clear();
    }
    // the step being encoded
    int64_t dispatches = 0;
    size_t arena_rows = 0;
    std::vector<Buf> arena_free;
    double gpu_ms = 0, wall_ms = 0;
    // FULMEN_INK2_PROF=2: every section sent and waited for, its device time by label; 3: by kernel
    bool sections = false, per_kernel = false;
    std::map<std::string, double> sec_ms;
    std::map<std::string, int> sec_n;  // times each label ran
    std::string why;
    bool failed = false;

  protected:
    Ink2Gpu();

  private:
    std::vector<float> ones_;  // the experts' factors where a format has none
};

// The default Apple GPU with the kernels compiled, or null (why). f32_act: activations in f32
// where the kernels hold them as half by default (the checks against the float oracle; half costs
// ~2e-3 of an expert's output). f32_kv: the cache pools hold f32, else half.
Ink2Gpu *ink2_metal_create(bool f32_act, bool f32_kv, std::string &why);
// A CUDA device (f32 activations; the cache pools half unless f32_kv or the exact mode), or null (why).
Ink2Gpu *ink2_cuda_create(int device, bool f32_kv, std::string &why);
// The kernels on the host's threads (f32): what the tests run where there is no GPU.
Ink2Gpu *ink2_emu_create(int threads, std::string &why);

}  // namespace fulmen
