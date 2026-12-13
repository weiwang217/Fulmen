# Fulmen

Fulmen is a single-GPU LLM inference engine written in Rust and C++/CUDA. It aims at two things:

- **Offer optimal performance when the model fits in one GPU with custom CUDA kernel backends.** The workloads are fine-tuned small and
  mid-size models, agent traffic (multi-turn tool calling, structured output, shared prefixes) and
  many LoRA adapters on one base.
- **Serve fast when the model does not fit.** Routed experts are split between GPU memory and host
  DRAM and computed where they live, rather than streamed over PCIe. The hottest experts, by routing
  frequency, are moved into GPU memory while serving.

The engine does inference only: you bring a trained or fine-tuned checkpoint. It targets NVIDIA H100
(sm90), with RTX 50 laptops (sm120) and CPUs (x86 AVX-512 / AVX2, Apple silicon) as the other
backends. Inkling 2 runs its steps on the Apple GPU (Metal) on a Mac, and on a CUDA GPU with
`--backend cuda`.

It serves an OpenAI-compatible API with these features:

- chat and completions, streamed;
- `n` samples per request, from one pass over the prompt;
- tool calls (Qwen3, Inkling 2);
- `response_format` json_schema, enforced on the device;
- n-gram and EAGLE-3 speculative decoding, and Inkling 2's own draft head (MTP / DSpark);
- a radix prefix cache with a host-memory tier;
- multi-LoRA;
- sampling parameters, log-probabilities and stop strings.

## Models

| model | precisions | notes |
|---|---|---|
| Qwen3 dense (0.6B-8B), Llama-style dense | bf16, fp8 / int8 trunk, int4 MLP | CUDA, CPU; LoRA; EAGLE-3 heads |
| Qwen3-30B-A3B (MoE) | experts bf16 / fp8b / int8 / int4, GPTQ int4 checkpoints; KV bf16 / fp8 / int4 | for agents: fp8b experts + bf16 KV |
| Kimi Linear 48B-A3B (KDA + MLA hybrid) | experts bf16 / fp8b / int8 / int4 | in HBM at 8 bits or below; HBM / CPU split at bf16 |
| Kimi K3 | MXFP4 experts in DRAM | the first layers verified against a reference; full model needs a large host |
| Inkling 2 Mini (looped MoE) | experts as released (NVFP4 / MXFP8), read in place; dense matrices bf16 / int8; KV half / f32 | Apple GPU (Metal), CUDA and CPU; its draft head, prefix cache, tool calls |

## Architecture

```
            OpenAI API (chat, completions, tools, json_schema, LoRA, metrics)
                                   |
   Rust control plane: crates/fulmen
     scheduler (continuous batching, chunked prefill, preemption), radix prefix cache + DRAM tier,
     speculative decoding (n-gram, EAGLE-3), sampling, tokenizer + chat templates, planner
                                   |  one C call per step (fulmen_exec.h): tokens, positions, pages
   C++/CUDA executor: crates/fulmen-kernels
     model graphs: dense (Qwen3 / Llama), Qwen3-MoE, Kimi (KDA + MLA + MoE)
     CUDA: tensor-core GEMVs, CUTLASS grouped GEMMs (bf16, blockwise fp8, int4), FlashAttention-3
       (paged, fp8 KV, MLA prefill at 192/128), chunked KDA prefill on the tensor cores, fused
       KDA decode, MoE routing, LoRA, device sampling and grammar masks, CUDA graphs
     CPU: AVX-512 / AVX2 / NEON kernels, the routed-expert pool (bf16, MXFP4)
                                   |
   memory tiers: HBM (trunk, KV, hot experts) <-> host DRAM (cold experts, KV tier) <-> disk
```

The Rust side decides what runs in a step: which requests, which tokens, and which pages of the
paged KV cache. The executor runs the whole forward pass for that step. When some of a MoE model's
experts live in host memory, each layer splits its (token, expert) pairs between the resident
experts on the GPU and the CPU pool. The pool reads each expert once per layer and step, in place
in DRAM. Each pair has its own output row, reduced in selection order, so results are deterministic
and independent of the batch.

The split mode places experts by routing frequency. Routes are counted on the device every step.
Every 128 steps the most routed experts outside GPU memory take the slots of the least routed ones
inside. A placer thread fills the slots on a copy stream, so the step waits about 1 ms. Placement
freezes once it converges, so outputs repeat run after run; it thaws when the traffic shifts.

## Setup

### Build

```bash
# CPU only (macOS or Linux): every backend except CUDA
cargo build --release
cargo test --release                       # the test suite (CPU backends, tiny fixtures)

# H100 (CUDA 12.x / 13.x toolkit). CUTLASS is header-only; this is the commit Fulmen is tested
# with (version 4.8.1, an untagged commit on main); FlashAttention-3 and the grouped GEMMs depend on it.
git init -q ~/cutlass
git -C ~/cutlass fetch -q --depth 1 https://github.com/NVIDIA/cutlass 37b77875c76384f175a88381ba04e865eb2715c6
git -C ~/cutlass checkout -q FETCH_HEAD
export FULMEN_CUTLASS_DIR=~/cutlass
cargo build --release --features cuda,cutlass -p fulmen
target/release/fulmen selftest              # every CUDA op against the CPU backend (~640 checks)
cargo test --release --features cuda,cutlass -p fulmen

# RTX 50 laptop (sm_120)
FULMEN_CUDA_ARCHS=120 cargo build --release --features cuda
```

### Serve

```bash
# Qwen3-30B-A3B for tool-calling agents: fp8 experts (blockwise), bf16 KV
fulmen serve --model /data/qwen3-30b --backend cuda --gpu-expert-format fp8b --kv-dtype bf16 \
  --cache-tokens 196608 --step-tokens 8192 --max-seqs 64 --max-context 32768 --served-name qwen3 --port 8000

# Qwen3-30B-A3B for throughput: int4 experts, fp8 KV
fulmen serve --model /data/qwen3-30b --backend cuda --gpu-expert-format int4 --kv-dtype fp8 \
  --cache-tokens 786432 --step-tokens 8192 --max-seqs 64 --served-name qwen3 --port 8000

# Kimi Linear 48B, all experts in HBM at 8 bits
fulmen serve --model /data/kimi-linear --backend cuda --gpu-expert-format fp8b --gpu-experts auto \
  --cache-tokens 65536 --max-seqs 64 --served-name kimi-linear --port 8000

# Kimi Linear 48B at bf16 (94 GB of experts): as many experts as fit in HBM, placed by routing
# frequency, the rest on the CPU pool
fulmen serve --model /data/kimi-linear --backend cuda --gpu-expert-format bf16 --gpu-experts auto \
  --cache-tokens 65536 --max-seqs 64 --served-name kimi-linear --port 8000

# many LoRA adapters on one base (a request picks one with "model": NAME)
fulmen serve --model /data/qwen3-8b --backend cuda --lora sql=/data/lora-sql --lora support=/data/lora-support

# CPU backend (e.g. on a Mac)
fulmen serve --model /data/qwen3-0.6b --backend cpu --max-seqs 8 --served-name qwen3 --port 8000

# Inkling 2 Mini on a Mac: the steps run on the Apple GPU; drafts from the model's own head;
# the dense matrices as int8 (leave --trunk and --head out to keep them bf16, as released)
fulmen serve --model ~/models/inkling2-mini --backend cpu --step-tokens 1024 --page 16 --cache-tokens 8192 \
  --trunk int8 --head int8 --spec-tokens 7 --spec-eagle-tokens 7 --port 8000

# Inkling 2 Mini on a CUDA GPU (the steps on the GPU, f32 activations and KV cache; an extra row
# of drafts costs a fifth of a step there, so short drafts pay best). The dense matrices and the
# lm_head are int8 by default here (--trunk bf16 keeps both bf16, as released)
fulmen serve --model /data/inkling2-mini --backend cuda --step-tokens 1024 --page 16 --cache-tokens 8192 \
  --spec-tokens 3 --spec-eagle-tokens 3 --port 8000
```

Useful flags:

| flag | what it sets |
|---|---|
| `--gpu-expert-format bf16\|fp8b\|int8\|fp8\|int4` | the resident experts' format |
| `--gpu-experts auto\|off\|GB` | how many experts live in GPU memory |
| `--kv-dtype bf16\|fp8\|fp8-token\|int4` | the KV cache's format; `int4` is for servers limited by cache size (more users or longer contexts than `fp8` can hold): it holds 1.5x `fp8`'s positions and is slower than `fp8` when `fp8` already fits |
| `--trunk bf16\|fp8\|int8` | the dense matrices' format, bf16 by default (Inkling 2: bf16 or int8; int8 by default on CUDA) |
| `--head bf16\|fp8\|int8` | the lm_head's format, bf16 by default (Inkling 2 on CUDA: as `--trunk`) |
| `--step-tokens` | the token budget of a step |
| `--decode-share S` `--mixed-step-tokens N` | while a request is writing, another request's prompt is read N tokens at a time and the writers get the share S of the time (off by default: prompts are read at the full step budget) |
| `--spec-model DIR` | an EAGLE-3 head (n-gram drafts are on by default on GPUs) |
| `--lora-merge DIR` | a LoRA adapter merged into the weights at load |
| `--int4-checkpoint DIR` | GPTQ int4 experts |
| `--activations exact` | fp32 activations for small-batch GEMVs |
| `--no-cuda-graphs` | runs every step op by op |
| `--api-key KEY` | requires `Authorization: Bearer KEY` on every route but `/health` (or `FULMEN_API_KEY`) |
| `--allow-runtime-lora` | serves `/v1/load_lora_adapter` and `/v1/unload_lora_adapter` (off by default: with it, any client can have the server read an adapter from a path) |
| `--enable-sleep-mode` | serves `/sleep` and `/wake_up`: asleep, the server gives its KV cache and workspace back to the device (for a trainer between rollouts) and holds requests until it is woken; the weights stay loaded |

Environment switches:

| variable | what it does |
|---|---|
| `FULMEN_QCACHE=DIR` | caches quantised experts on disk |
| `FULMEN_EXPERT_PLACE=0` | keeps a static placement, for bit-identical outputs throughout |
| `FULMEN_KDA_CHUNKED=0` / `FULMEN_MLA_PREFILL=0` | uses the token-by-token prefill paths |

The other `FULMEN_*` variables the code reads are internal tuning and debugging switches. Their
defaults are the tested configuration, and they may change or go away. Some of them slow a server
down (for example `FULMEN_MOE_HIST` and `FULMEN_ROUTE_STATS`, which synchronise or write files).

### Check and measure

```bash
python3 tools/smoke_test.py --url http://localhost:8000 --model qwen3            # 61 scored cases
python3 tools/bench_openai.py --model qwen3 --tokens 300 --concurrency 1,4,8,16,32
python3 tools/bench_openai.py --model qwen3 --tokens 200 --concurrency 1,4,16 --context 6000 --context-text README.md
python3 tools/agent_loop.py --url http://localhost:8000 --concurrency 16 --duration 120               # tool-calling agents
python3 tools/agent_loop.py --url http://localhost:8000 --suite complex --concurrency 8 --duration 300  # complex flows
python3 tools/bench_agent.py --url http://localhost:8000 --model qwen3 --scenario users --users 16,32
cargo run --release -p fulmen-loadgen -- run --url http://localhost:8000 --model qwen3 --workload stream --capacity-at 256  # load test
fulmen bench --model /data/qwen3-30b --backend cuda --prompt 512 --decode 64 --batch 16 --json
fulmen ppl --model /data/qwen3-30b --backend cuda --text FILE --max-tokens 4096
```

`tools/agent_loop.py` drives an agent through `/v1/chat/completions` against a deterministic mock
world. It grades every answer and counts protocol errors. `--suite complex` adds flows that leave
state to check:

- an order placed from a stock search;
- a meeting found across time zones;
- a summary written from three long reports;
- stock counts gathered through failing calls;
- a sub-agent asked for a result that is then emailed;
- a team survey.

`fulmen-loadgen` (`tools/loadgen`) loads any OpenAI-compatible server. `--capacity-at N` measures
what the server completes with N requests in flight, then sends open-loop arrivals at fractions of
that rate and reports time to first token, the gaps between chunks and the server's CPU time
(`--server-pid`). `fulmen-loadgen fake` is a server with a known schedule to check the client
against.

## Benchmarks

One H100 80 GB (GCP a3-highgpu-1g, 26 vCPUs, 230 GB DRAM). vLLM
0.33 and SGLang 0.5.23 ran with their defaults, and llama.cpp at e0949d0, with the same client and
settings as Fulmen. All the H100 numbers come from one boot (2026-11-15).

### vs vLLM and SGLang: Qwen3-30B-A3B in one GPU

4-bit experts with fp8 KV: Fulmen int4 against vLLM and SGLang running Qwen's GPTQ-Int4. Fulmen's lead
over vLLM / SGLang:

| workload | Fulmen ahead of vLLM | Fulmen ahead of SGLang |
|---|---|---|
| short replies (300 tokens), c = 1 / 4 / 16 / 32 | +43% / +32% / +20% / +14% | +28% / +29% / +17% / +29% |
| ~6000-word prompts, c = 1 / 4 / 16 | +31% / +14% / +6% | +39% / +55% / +60% |
| agent sessions, 16 / 32 users (bench_agent) | +25% / +19% | +35% / +46% |
| agent sessions with n-gram drafts, 16 / 32 users | +47% / +36% | 2.6x / 3.2x |

bf16:

| workload | Fulmen ahead of vLLM | Fulmen ahead of SGLang |
|---|---|---|
| short replies, c = 1 / 4 | +16% / +14% | +3% / +3% |
| agent sessions with n-gram drafts, 16 / 32 users | +21% / +23% | +39% / +32% |

Qwen3-8B bf16, agent sessions with n-gram drafts at 16 / 32 users: +23% / +13% over vLLM and +46% / +48%
over SGLang.

### vs vLLM and SGLang: the server under load

What the CPU side of a server costs: HTTP, the chat template, tokenizer, scheduling and streaming
are Rust in Fulmen and Python in vLLM and SGLang. `tools/loadgen` sends streamed chat completions
over kept-alive connections, either with a fixed number in flight (closed loop) or arriving at a
rate whether or not earlier ones were answered (open loop, Poisson). The server had 8 cores and the
client the other 5. Every engine ran bf16 with 256 running sequences and the same KV positions,
drafts off; vLLM also with `--api-server-count 4` (measured 2026-12-13).

The most each completed with 256 requests in flight:

| workload | Fulmen | Fulmen / vLLM | Fulmen / vLLM, 4 API processes | Fulmen / SGLang |
|---|---|---|---|---|
| Qwen3-0.6B, short requests (16 tokens back) | 2754 requests/s | 5.2x | 2.2x | 6.3x |
| Qwen3-0.6B, 300-token streams | 44.1k tok/s | 2.0x | 1.11x | 2.1x |
| Qwen3-8B, short requests | 708 requests/s | 1.54x | 1.11x | 1.80x |

A Python server levels off at 400-550 short requests or about 21k streamed tokens a second per API
process, whatever the model: vLLM's API process holds one thread at a full core while the GPU idles
40% of the time. Fulmen's engine thread spends about 0.15 ms a step, so its rate follows the GPU. On
Qwen3-8B the GPU is the limit for 300-token streams and long prompts, and Fulmen is within 10% of
the others there.

Time to first token under open-loop arrivals, median / 99th percentile in ms. Qwen3-8B streams, each
engine at half and at 80% of what it completed in closed loop (30-33 and 48-53 requests/s):

| engine | at half | at 80% |
|---|---|---|
| Fulmen | 14.5 / 19.5 | 18.6 / 25.4 |
| vLLM, 4 API processes | 27.1 / 34.7 | 34.1 / 42.2 |
| vLLM | 29.0 / 39.2 | 45.3 / 76.3 |
| SGLang | 25.2 / 38.4 | 53.0 / 312 |

Qwen3-0.6B short requests: Fulmen at 2691 requests/s has 7.9 / 15.0 ms. vLLM at 265 requests/s has
22.0 / 49.7, with 4 API processes at 631 requests/s 27.7 / 45.8, and SGLang at 219 requests/s
25.8 / 98.2. (Fulmen's latencies come from a second boot the same day, on a host 1-3% faster for
every engine.)

Near the limit, at 95% of what it completed in closed loop, Fulmen answered every request on both
models. On short requests SGLang at 95% completed 111 requests/s of the 375-417 offered and reset
connections, and vLLM with 4 API processes on the 0.6B fell behind at 80% (906 of 1009 requests/s,
first token at 6.3 s).

### KV cache formats: when the cache is the limit

Qwen3-30B-A3B with bf16 experts leaves about 8 GB for the KV cache. Agent sessions (`bench_agent`,
~10k-token contexts, n-gram drafts) at 32 users, with the same 8 GB in each format (measured
2026-11-21, one boot):

| KV format | positions in 8 GB | output tok/s | time to first token, p50 |
|---|---|---|---|
| `bf16` | 81,920 | 904 | 5208 ms |
| `fp8` | 163,840 | 1285 | 1195 ms |
| `int4` | 245,760 | 2350 | 145 ms |

`int4` holds the 32 sessions where the other two keep evicting their contexts and recomputing them: 1.8x `fp8`'s
throughput and 2.6x `bf16`'s. Tool-calling agents are as accurate over it as over `bf16`
(`agent_loop.py`). It is the format for when sessions no longer fit `fp8`'s positions; while they
fit, `fp8` is the faster one.

### vs vLLM: tool-calling agents

Each run is `tools/agent_loop.py`: tasks run to their answers through `/v1/chat/completions` with
tools, thinking off. Neither engine made a protocol error.

| model | Fulmen | vLLM | Fulmen / vLLM |
|---|---|---|---|
| Qwen3-8B bf16, simple tasks, 16 agents | 2111 tasks / min | 1243 | 1.70x |
| Qwen3-30B-A3B bf16, simple tasks, 16 agents | 974 tasks / min | 726 | 1.34x |
| Qwen3-30B-A3B bf16, complex flows (6-13 calls, histories to 12k tokens), 8 agents | 150 tasks / min | 103 | 1.46x |

### vs vLLM: many LoRA adapters

Qwen3-8B bf16, with a rank-16 adapter in rank-32 slots:

| measurement | Fulmen | vLLM `--enable-lora` | Fulmen / vLLM |
|---|---|---|---|
| decode, c = 1 | 130.5 tok/s | 115.0 | +13% |
| prefill with a rank-128 adapter | 33442 tok/s | 25737 | +30% |

### vs vLLM: a model larger than the GPU

Kimi Linear 48B in bf16 has 94 GB of experts. Each run serves 300-token replies; aggregate tok/s:

| concurrency | Fulmen (`--gpu-experts auto`, placed by routing frequency, after a warm-up) | vLLM `--cpu-offload-gb 30` | Fulmen / vLLM |
|---|---|---|---|
| 1 | 151.2 | 11.7 | 13x |
| 4 | 401.9 | 20.5 | 20x |
| 8 | 501.3 | 24.9 | 20x |

### vs llama.cpp: Kimi Linear 48B

llama.cpp is the engine under Ollama; KTransformers has no Kimi Linear support.

All experts in GPU memory (Fulmen fp8b vs llama.cpp Q8_0):

| measurement | Fulmen | llama.cpp | Fulmen / llama.cpp |
|---|---|---|---|
| prefill, ~512-token prompt | 17821 tok/s | 4232 | 4.2x |
| decode, one stream | 246.8 tok/s | 198.8 | 1.24x |
| time to first token, one request | 29 ms | 68 ms | 2.3x sooner |
| server, c = 1 / 4 / 8 / 16 / 32 (aggregate tok/s) | 249 / 658 / 823 / 1177 / 1430 | 184 / 433 / 484 / 545 / 639 | 1.4 / 1.5 / 1.7 / 2.2 / 2.2x |

bf16 experts split between GPU memory and the CPU (Fulmen `auto`, about 80% in HBM, placed by routing
frequency after a warm-up; llama.cpp with 76% of experts on the GPU):

| measurement | Fulmen | llama.cpp | Fulmen / llama.cpp |
|---|---|---|---|
| decode, one stream | 184 tok/s | 97.8 | 1.9x |
| server, c = 1 / 4 / 8 / 16 / 32 (aggregate tok/s) | 151 / 402 / 501 / 696 / 899 | 71 / 127 / 151 / 190 / 32 | 2.1 / 3.2 / 3.3 / 3.7 / 28x |

### Long prompts: Kimi Linear prefill

The KDA layers prefill in chunks on the tensor cores. The MLA layers run un-absorbed on
FlashAttention-3, with long contexts in chunks of keys. With fp8b experts in HBM, a 2048-token prompt
prefills at 33269 tok/s and an 8192-token prompt at 41448 tok/s. A server request with a 3000-word
context gets its first token in 116 ms. With the default settings a 1M-token window works: prompts of
251K / 505K / 1.0M tokens get their first token in 13.8 / 43.4 / 148 s.

### vs Ollama: Inkling 2 Mini on a Mac

Inkling 2 Mini (26B, 128 routed experts, 20 GB as released) on an M3 Pro with 36 GB, both engines on
the Apple GPU. Ollama 0.40.17 runs the model on MLX and drafts with the model's own head, as Fulmen
does here. Fulmen with `--trunk int8 --head int8`: the dense matrices (2.6 of the 5.4 GB a token
reads, and the 0.9 GB lm_head) as int8 with a scale per row, where Ollama keeps them bf16; the
experts are 4 and 8 bits as released on both sides. With int8 the replies are not the bf16 ones
token for token; `tools/agent_loop.py` (14 / 14 simple tasks, 6 / 6 complex flows, no protocol
errors) and `tools/smoke_test.py` (55 / 61 against 54 / 61) give the same results as bf16. Streamed,
temperature 0, the same chat prompts with the same token counts on both sides (2026-11-22).

One request at a time. Sixteen prompts, 250 tokens each: eight with a context of 700 to 2700 tokens
(summaries, extraction, translation, code review) and eight short ones (questions, a story, code,
Chinese):

| measurement | Fulmen, int8 | Ollama | Fulmen vs Ollama |
|---|---|---|---|
| time to first token, prompts with a context (median ratio) | 3.1 to 11.9 s | 4.2 to 16.1 s | 1.33x sooner |
| time to first token, short prompts (median ratio) | 0.42 to 0.61 s | 0.71 to 1.17 s | 1.56x sooner |
| decode, all 4000 tokens | 21.1 tok/s | 16.8 tok/s | +26% |
| all sixteen requests, end to end | 257 s | 329 s | 22% less |

The first token came sooner and decoding was faster on all sixteen (decode 1.01x to 1.67x, median
1.25x): both engines verify drafts, and the rate follows how many of them the text being written
lets them keep (translation 31 tok/s, free writing 16 to 18).

A 2938-token prompt gets its first token in 12.1 s (Ollama 16.1 s) and the whole request with 200
generated tokens takes 21.1 s (26.5 s); asked again, 9.3 s (10.9 s).

Several requests at once (`tools/bench_openai.py`, 200 tokens each; Ollama as installed, which takes
them one at a time, Fulmen with `--max-seqs 8`):

| short prompts, c = 1 / 2 / 4 / 8 | Fulmen, int8 | Ollama | Fulmen / Ollama |
|---|---|---|---|
| aggregate tok/s | 17.6 / 21.6 / 27.0 / 34.5 | 13.2 / 14.0 / 13.8 / 13.4 | 1.3 / 1.5 / 2.0 / 2.6x |
| time to first token, median | 0.7 / 0.9 / 1.1 / 1.8 s | 1.1 / 8.3 / 22.4 / 51.9 s | 1.6 / 9.5 / 20 / 28x sooner |

With a 1000-word context before each prompt, at c = 1 / 2 / 4: 9.6 / 11.5 / 12.1 tok/s aggregate
(Ollama 9.0 / 9.0 / 8.5) and a median first token after 8.4 / 14.5 / 25.6 s (10.2 / 21.7 / 46.5 s).

What int8 changes, Fulmen against itself and Ollama in the same hour:

| measurement | Fulmen, int8 | Fulmen, bf16 | Ollama (bf16) |
|---|---|---|---|
| sixteen prompts: decode | 21.1 tok/s | 18.0 tok/s | 16.8 tok/s |
| sixteen prompts: a step | 105 ms | 118 ms | |
| sixteen prompts: end to end | 257 s | 289 s | 329 s |
| 2938-token prompt: first token | 12.1 s | 12.5 s | 16.1 s |
| short prompts, c = 1 / 2 / 4 / 8: aggregate tok/s | 17.6 / 21.6 / 27.0 / 34.5 | 15.8 / 19.4 / 23.9 / 32.1 | 13.2 / 14.0 / 13.8 / 13.4 |
| 1000-word context, c = 2 / 4: aggregate tok/s | 11.5 / 12.1 | 9.6 / 10.9 | 9.0 / 8.5 |

int8 decodes 17% faster than bf16 on the sixteen prompts (a step is 10% shorter; the rest is text
that kept more drafts) and 7% to 20% faster with several requests; the first token of a prompt
barely moves.

By default a prompt that arrives is read at the full step budget, and a request that is writing
waits for each of those steps. `--decode-share 0.9 --mixed-step-tokens 256` reads it in 256-token
steps and gives the writers 90% of the time between them. With those flags (measured with bf16
matrices), a request with a
2000-token context that arrives while another one is writing 300 tokens gets its first token after
25.9 s (Ollama 28.0 to 29.3 s) and both are done after 33.2 s (35.2 to 35.6 s); two requests with a
1000-word context that arrive together get their first tokens after 9.4 and 28.8 s (11.7 and
34.0 s), at 9.0 tok/s aggregate (8.6).

### vs vLLM on a CPU

Qwen3-0.6B bf16 on an M3 Pro (vLLM 0.11 CPU), one stream, n-gram drafts off: Fulmen 61.0 tok/s,
vLLM 47.5 (+28%).

## Repository

| path | contents |
|---|---|
| `crates/fulmen` | the server, scheduler, prefix cache, speculative decoding, model loaders, CLI |
| `crates/fulmen-kernels` | the executor and its kernels |
| `crates/fulmen-kernels/csrc/exec/cuda` | CUDA kernels; FlashAttention-3 vendored under `fa3/` (BSD-3) |
| `tools/` | benchmarks, the smoke test, agent drivers, reference implementations |
| `tools/loadgen` | `fulmen-loadgen`, the load generator (open-loop and closed-loop arrivals) |

## License

Apache License 2.0 ([LICENSE](LICENSE)). FlashAttention-3, vendored under
`crates/fulmen-kernels/csrc/exec/cuda/fa3/`, keeps its BSD-3-Clause license
([fa3/LICENSE](crates/fulmen-kernels/csrc/exec/cuda/fa3/LICENSE)). [NOTICE](NOTICE) lists the
third-party code and techniques Fulmen adapts or follows (tiktoken, CUTLASS, Marlin,
flash-linear-attention and others) and their licenses.
