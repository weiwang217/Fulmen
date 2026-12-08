// SPDX-License-Identifier: Apache-2.0
// ink2_metal.mm - ink2_gpu.h's device on an Apple GPU (Metal). The graph is ink2_graph.cpp's, the
// kernels ink2_kernels.inc's, compiled here as Metal's shading language.
//
// What shapes the kernels (measured on an M3 Pro):
//   - a token's weights are 5.4 GB to sweep (bf16 matrices 2.6, experts 1.8, the output head 0.9)
//     and the GPU sweeps 110 GB/s: decode is bound by memory, so every matrix is read once, in the
//     format it is stored in (bf16 two to a word, NVFP4 / MXFP8 decoded as read);
//   - a dispatch costs ~1.5 us, but one thread walks ~12 ns an element: no kernel loops over more
//     than a few hundred elements in a thread. Norms and softmaxes over long rows are two or three
//     dispatches (partial sums by chunk, then the use);
//   - tiles: a thread takes one matrix row against up to TT rows of activations (TT = 16; 8 for an
//     expert's last few tokens; 1 for a lone token), accumulating in registers. Weights a 32-bit
//     word at a time, activations as half4, four multiply-adds a dot(): 2.5 TFLOPS. Any larger
//     local array spills (a 4 x 8 tile ran at a tenth).
// Activations entering a matrix are half (normalised rows, softcapped GLU outputs: far inside its
// range), sums and everything else f32. The values of a prompt chunk's attention are multiplied
// by MPS (P V); every other result of a row depends on its own sequence only.
//
// Memory is the machine's own (unified): what alloc hands out is used through plain pointers by
// the executor's host paths too; the experts' pages of the mapped checkpoint are wrapped, not
// copied. A step is encoded into command buffers that run without the host in between (a layer
// each, so the GPU starts while the next is encoded) and waited for once.

#import <Foundation/Foundation.h>
#import <QuartzCore/QuartzCore.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include <unistd.h>

#include "ink2_gpu.h"
#include "ink2_kernel_names.h"

namespace fulmen {

namespace {

// The kernels' source: what MSL needs said before ink2_kernels.inc, then that file (as a string
// literal build.rs writes).
NSString *const kSource = @"#include <metal_stdlib>\n"
                           "using namespace metal;\n"
                           "#define KERNEL kernel\n"
                           "#define FN inline\n"
                           "#define BUF(n) [[buffer(n)]]\n"
                           "#define TPG [[thread_position_in_grid]]\n"
                           "#define TABLE constant\n"
                           "#define DEVICE device\n"
#include "ink2_kernels_msl.h"
    ;

constexpr int kTiles[6] = {16, 12, 8, 4, 2, 1};

id<MTLBuffer> buf(const Ink2Gpu::Buf &b) { return (__bridge id<MTLBuffer>)b.h; }
Ink2Gpu::Buf handle(id<MTLBuffer> b, size_t off = 0) { return Ink2Gpu::Buf{(__bridge void *)b, off}; }

struct Metal final : Ink2Gpu {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    size_t page = 16384;
    std::string name;
    std::unordered_map<std::string, id<MTLComputePipelineState>> ps;  // "kernel" or "kernel@tile"
    // what keeps the buffers behind the graph's handles alive
    std::map<uintptr_t, std::pair<id<MTLBuffer>, size_t>> allocs;  // alloc: base -> (buffer, bytes)
    std::map<const void *, id<MTLBuffer>> copies;                  // small host vectors, by pointer
    std::vector<id<MTLBuffer>> wrapped;                            // the experts' pages, their factors
    std::unordered_map<std::string, id<MTLBuffer>> scratch;
    std::vector<id<MTLBuffer>> arena;
    // the step being encoded
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    std::vector<id<MTLCommandBuffer>> sent;
    std::map<std::tuple<int64_t, int64_t, int64_t>, MPSMatrixMultiplication *> mms;

    const char *device() const override { return name.c_str(); }

    void *alloc(size_t bytes) override {
        @autoreleasepool {
            const size_t len = (std::max<size_t>(bytes, 16) + page - 1) & ~(page - 1);
            id<MTLBuffer> b = [dev newBufferWithLength:len options:MTLResourceStorageModeShared];
            if (b == nil) return nullptr;
            allocs[reinterpret_cast<uintptr_t>(b.contents)] = {b, len};
            return b.contents;
        }
    }
    void release(const void *p) override { allocs.erase(reinterpret_cast<uintptr_t>(p)); }

    Buf sb(const char *nm, size_t bytes) override {
        @autoreleasepool {
            id<MTLBuffer> b = scratch[nm];
            if (b == nil || b.length < bytes) {
                b = [dev newBufferWithLength:std::max<size_t>(bytes + bytes / 4, 1 << 14) options:MTLResourceStorageModeShared];
                if (b == nil) failed = true, why = "Metal buffer allocation failed";
                scratch[nm] = b;
            }
            return handle(b);
    }
    }

    Buf ref(const void *p, size_t bytes) override {
        @autoreleasepool {
            if (!p) return Buf();
            const uintptr_t a = reinterpret_cast<uintptr_t>(p);
            auto it = allocs.upper_bound(a);
            if (it != allocs.begin()) {
                --it;
                if (a >= it->first && a + bytes <= it->first + it->second.second) return handle(it->second.first, a - it->first);
            }
            auto c = copies.find(p);
            if (c != copies.end() && c->second.length >= bytes) return handle(c->second);
            id<MTLBuffer> b = [dev newBufferWithBytes:p length:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared];
            if (b == nil) failed = true, why = "Metal buffer allocation failed";
            copies[p] = b;
            return handle(b);
    }
    }

    Buf copy(const void *p, size_t bytes) override {
        @autoreleasepool {
            id<MTLBuffer> b = [dev newBufferWithBytes:p length:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared];
            if (b == nil) return Buf();
            wrapped.push_back(b);
            return handle(b);
        }
    }

    // The pages around [p, p + bytes) of the mapped checkpoint as a buffer that copies nothing
    Buf experts(const void *p, size_t bytes) override {
        @autoreleasepool {
            const uintptr_t a = reinterpret_cast<uintptr_t>(p), base = a & ~uintptr_t(page - 1);
            const size_t len = ((a + bytes + page - 1) & ~uintptr_t(page - 1)) - base;
            id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:reinterpret_cast<void *>(base)
                                                     length:len
                                                    options:MTLResourceStorageModeShared
                                                deallocator:nil];
            if (b == nil) return Buf();
            wrapped.push_back(b);
            return handle(b, a - base);
        }
    }

    Buf fresh(size_t bytes) override {
        @autoreleasepool {
            id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            if (b == nil) return Buf();
            arena.push_back(b);
            return handle(b);
    }
    }
    void arena_clear() override { arena.clear(); }

    void upload(Buf b, const void *src, size_t bytes) override {
        if (b.ok()) std::memcpy(static_cast<char *>(buf(b).contents) + b.off, src, bytes);
    }
    void download(Buf b, void *dst, size_t bytes) override {
        if (b.ok()) std::memcpy(dst, static_cast<char *>(buf(b).contents) + b.off, bytes);
    }

    void dispatch(const char *kernel, int tile, const PC &p, const Buf *bufs, int n, size_t x, size_t y, size_t z) override {
        std::string key = kernel;
        if (tile) key += "@" + std::to_string(tile);
        const auto it = ps.find(key);
        if (it == ps.end()) {
            failed = true, why = "no kernel " + key;
            return;
        }
        id<MTLComputePipelineState> st = it->second;
        id<MTLComputeCommandEncoder> e = enc;
        [e setComputePipelineState:st];
        [e setBytes:&p length:sizeof(p) atIndex:0];
        for (int i = 0; i < n; ++i)
            if (bufs[i].ok()) [e setBuffer:buf(bufs[i]) offset:bufs[i].off atIndex:NSUInteger(i + 1)];
        // a thread group as wide as the grid allows, the rest of the SIMD width down the rows
        const NSUInteger w = st.threadExecutionWidth, gx = std::min<NSUInteger>(x, w), gy = std::max<NSUInteger>(1, std::min<NSUInteger>(y, w / gx));
        [e dispatchThreads:MTLSizeMake(x, y, z) threadsPerThreadgroup:MTLSizeMake(gx, gy, 1)];
    }

    void begin() override {
        @autoreleasepool {
            cb = [queue commandBuffer];
            enc = [cb computeCommandEncoder];
    }
    }
    // the encoded work to the GPU; the step goes on in a new command buffer
    void flush(bool more) override {
        @autoreleasepool {
            [enc endEncoding];
            [cb commit];
            sent.push_back(cb);
            cb = nil, enc = nil;
            if (more) begin();
    }
    }
    bool wait() override {
        @autoreleasepool {
            bool ok = true;
            for (id<MTLCommandBuffer> c : sent) {
                [c waitUntilCompleted];
                if (c.status != MTLCommandBufferStatusCompleted) {
                    ok = false;
                    why = std::string("Metal command buffer: ") + (c.error ? c.error.localizedDescription.UTF8String : "failed");
                }
                gpu_ms += (c.GPUEndTime - c.GPUStartTime) * 1e3;
            }
            sent.clear();
            return ok;
    }
    }

    size_t row_floats(size_t cols) const override {
        return [MPSMatrixDescriptor rowBytesForColumns:cols dataType:MPSDataTypeFloat32] / 4;
    }

    MPSMatrix *matrix(Buf b, size_t off, NSUInteger rows, NSUInteger cols, NSUInteger rb) {
        return [[MPSMatrix alloc] initWithBuffer:buf(b)
                                          offset:b.off + off
                                      descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:cols rowBytes:rb dataType:MPSDataTypeFloat32]];
    }

    bool matmul(Buf S, Buf V, Buf O, int64_t heads, int64_t n, int64_t nk, int64_t D, int64_t ldT, int64_t ldD) override {
        @autoreleasepool {
            [enc endEncoding];
            const auto key = std::make_tuple(n, nk, D);
            MPSMatrixMultiplication *mm = nil;
            auto it = mms.find(key);
            if (it == mms.end()) {
                if (mms.size() > 512) mms.clear();
                mm = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:NO resultRows:NSUInteger(n) resultColumns:NSUInteger(D) interiorColumns:NSUInteger(nk) alpha:1.0 beta:0.0];
                mms[key] = mm;
            } else {
                mm = it->second;
            }
            for (int64_t h = 0; h < heads; ++h)
                [mm encodeToCommandBuffer:cb
                               leftMatrix:matrix(S, size_t(h * n * ldT) * 4, NSUInteger(n), NSUInteger(nk), NSUInteger(ldT) * 4)
                              rightMatrix:matrix(V, size_t(h * nk * ldD) * 4, NSUInteger(nk), NSUInteger(D), NSUInteger(ldD) * 4)
                             resultMatrix:matrix(O, size_t(h * n * ldD) * 4, NSUInteger(n), NSUInteger(D), NSUInteger(ldD) * 4)];
            enc = [cb computeCommandEncoder];
            return true;
    }
    }
};

}  // namespace

Ink2Gpu *ink2_metal_create(bool f32_act, bool f32_kv, std::string &why) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            why = "no Metal device";
            return nullptr;
        }
        NSError *err = nil;
        auto *m = new Metal;
        m->dev = dev;
        m->queue = [dev newCommandQueue];
        m->page = size_t(getpagesize());
        m->asz = f32_act ? 4 : 2, m->kvsz = f32_kv ? 4 : 2;
#define X(n) #n,
        static const char *const plain[] = {INK2_PLAIN_KERNELS(X)};
        static const char *const tiled[] = {INK2_TILED_KERNELS(X)};
#undef X
        bool ok = m->queue != nil;
        for (int ti = 0; ti < 6 && ok; ++ti) {
            MTLCompileOptions *opt = [MTLCompileOptions new];
            opt.preprocessorMacros = @{@"TT" : @(kTiles[ti]), @"ACT" : (f32_act ? @"float" : @"half"), @"ACT4" : (f32_act ? @"float4" : @"half4"),
                                       @"KV" : (f32_kv ? @"float" : @"half"), @"KV4" : (f32_kv ? @"float4" : @"half4")};
            id<MTLLibrary> lib = [dev newLibraryWithSource:kSource options:opt error:&err];
            auto add = [&](const char *fn, const std::string &key) {
                id<MTLFunction> f = lib == nil ? nil : [lib newFunctionWithName:@(fn)];
                id<MTLComputePipelineState> st = f == nil ? nil : [dev newComputePipelineStateWithFunction:f error:&err];
                if (st == nil) ok = false;
                else m->ps[key] = st;
            };
            if (ti == 0)
                for (const char *fn : plain) add(fn, fn);
            for (const char *fn : tiled) add(fn, std::string(fn) + "@" + std::to_string(kTiles[ti]));
        }
        if (!ok) {
            why = std::string("Metal kernels: ") + (err ? err.localizedDescription.UTF8String : "unknown error");
            delete m;
            return nullptr;
        }
        m->name = std::string(dev.name.UTF8String) + " (Metal)";
        return m;
    }
}

}  // namespace fulmen
