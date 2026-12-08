// SPDX-License-Identifier: Apache-2.0
// ink2_emu.cpp - ink2_gpu.h's device on the host's threads: the kernels of ink2_kernels.inc as
// C++ (ink2_kernels_cxx.h), every dispatch run when it is encoded.
//
// It is what CUDA runs, minus CUDA: the tests check the graph and the kernels' C++ meaning with it
// on any machine (FULMEN_INK2_DEVICE=emu). It is not a way to serve: the executor's own CPU path
// is several times faster on the same threads.
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <unordered_map>

#include "ink2_gpu.h"
#include "ink2_kernels_cxx.h"
#include "threadpool.h"

namespace fulmen {

namespace {

// threads [i0, i1) of a kernel's grid [X][Y][Z], in x-fastest order
using Range = void (*)(const void *p, void *const *b, size_t X, size_t Y, size_t i0, size_t i1);
template <auto F>
void range(const void *p, void *const *b, size_t X, size_t Y, size_t i0, size_t i1) {
    for (size_t i = i0; i < i1; ++i) ink2k::call<F>(p, b, ink2k::uint(i % X), ink2k::uint(i / X % Y), ink2k::uint(i / (X * Y)));
}

struct Emu final : Ink2Gpu {
    explicit Emu(int threads) : pool(threads) {
        asz = 4, kvsz = 4;
#define X(n) kernels[#n] = &range<&ink2k::t16::n>;
        INK2_PLAIN_KERNELS(X)
#undef X
#define X(n)                                                                                      \
    kernels[#n "@16"] = &range<&ink2k::t16::n>, kernels[#n "@12"] = &range<&ink2k::t12::n>;       \
    kernels[#n "@8"] = &range<&ink2k::t8::n>, kernels[#n "@4"] = &range<&ink2k::t4::n>;           \
    kernels[#n "@2"] = &range<&ink2k::t2::n>, kernels[#n "@1"] = &range<&ink2k::t1::n>;
        INK2_TILED_KERNELS(X)
#undef X
    }
    ~Emu() override {
        for (auto &kv : allocs) std::free(reinterpret_cast<void *>(kv.first));
        for (auto &kv : scratch) std::free(kv.second.first);
        for (auto &kv : copies) std::free(kv.second.first);
        for (void *p : owned) std::free(p);
        arena_clear();
    }

    static void *zeroed(size_t bytes) {
        void *p = nullptr;
        const size_t len = (std::max<size_t>(bytes, 64) + 63) & ~size_t(63);
        if (posix_memalign(&p, 64, len) != 0) return nullptr;
        std::memset(p, 0, len);
        return p;
    }

    const char *device() const override { return "host threads (the kernels as C++)"; }
    void *alloc(size_t bytes) override {
        void *p = zeroed(bytes);
        if (p) allocs[reinterpret_cast<uintptr_t>(p)] = bytes;
        return p;
    }
    void release(const void *p) override {
        auto it = allocs.find(reinterpret_cast<uintptr_t>(p));
        if (it == allocs.end()) return;
        std::free(reinterpret_cast<void *>(it->first));
        allocs.erase(it);
    }
    Buf sb(const char *name, size_t bytes) override {
        auto &e = scratch[name];
        if (!e.first || e.second < bytes) {
            std::free(e.first);
            e.second = std::max<size_t>(bytes + bytes / 4, 1 << 14);
            e.first = zeroed(e.second);
            if (!e.first) failed = true, why = "out of memory";
        }
        return Buf{e.first, 0};
    }
    Buf ref(const void *p, size_t bytes) override {
        if (!p) return Buf();
        const uintptr_t a = reinterpret_cast<uintptr_t>(p);
        auto it = allocs.upper_bound(a);
        if (it != allocs.begin()) {
            --it;
            if (a >= it->first && a + bytes <= it->first + it->second) return Buf{reinterpret_cast<void *>(it->first), a - it->first};
        }
        // a copy, as a device with memory of its own makes one: what is read later is what was
        // there at the first use
        auto &c = copies[p];
        if (!c.first || c.second < bytes) {
            std::free(c.first);
            c.first = zeroed(bytes), c.second = bytes;
            if (!c.first) {
                failed = true, why = "out of memory";
                return Buf();
            }
            std::memcpy(c.first, p, bytes);
        }
        return Buf{c.first, 0};
    }
    Buf copy(const void *p, size_t bytes) override {
        void *d = zeroed(bytes);
        if (!d) return Buf();
        std::memcpy(d, p, bytes);
        owned.push_back(d);
        return Buf{d, 0};
    }
    Buf experts(const void *p, size_t) override { return Buf{const_cast<void *>(p), 0}; }
    Buf fresh(size_t bytes) override {
        void *p = zeroed(bytes);
        if (p) arena.push_back(p);
        return Buf{p, 0};
    }
    void arena_clear() override {
        for (void *p : arena) std::free(p);
        arena.clear();
    }
    void upload(Buf b, const void *src, size_t bytes) override { std::memcpy(static_cast<char *>(b.h) + b.off, src, bytes); }
    void download(Buf b, void *dst, size_t bytes) override { std::memcpy(dst, static_cast<char *>(b.h) + b.off, bytes); }
    void dispatch(const char *kernel, int tile, const PC &p, const Buf *bufs, int n, size_t x, size_t y, size_t z) override {
        std::string key = kernel;
        if (tile) key += "@" + std::to_string(tile);
        const auto it = kernels.find(key);
        if (it == kernels.end() || n > 16) {
            failed = true, why = "no kernel " + key;
            return;
        }
        void *b[16] = {};
        for (int i = 0; i < n; ++i) b[i] = bufs[i].h ? static_cast<char *>(bufs[i].h) + bufs[i].off : nullptr;
        const auto t0 = std::chrono::steady_clock::now();
        const Range f = it->second;
        const size_t total = x * y * z, pieces = std::min<size_t>(total, size_t(pool.size()) * 4);
        if (total < 256) {
            f(&p, b, x, y, 0, total);
        } else {
            pool.parallel_for(int64_t(pieces), [&](int64_t c) {
                f(&p, b, x, y, total * size_t(c) / pieces, total * size_t(c + 1) / pieces);
            });
        }
        gpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    void begin() override {}
    void flush(bool) override {}
    bool wait() override { return !failed; }

    ThreadPool pool;
    std::unordered_map<std::string, Range> kernels;
    std::map<uintptr_t, size_t> allocs;
    std::unordered_map<std::string, std::pair<void *, size_t>> scratch;
    std::map<const void *, std::pair<void *, size_t>> copies;
    std::vector<void *> arena, owned;
};

}  // namespace

Ink2Gpu *ink2_emu_create(int threads, std::string &) { return new Emu(threads); }

}  // namespace fulmen
