// SPDX-License-Identifier: Apache-2.0
//! fulmen-loadgen: load an OpenAI-compatible server with streamed chat completions, the same way for
//! every engine, and report what a user would see and what the server's CPUs spent.
//!
//! Two ways to load:
//!   open loop    requests arrive at a rate (Poisson), whether or not earlier ones have been answered,
//!                as traffic does. A server that cannot keep up builds a queue, and the latencies show it.
//!   closed loop  a fixed number of requests in flight, each followed by the next. It measures the most
//!                a server completes; its latencies say little (a slow server is sent less).
//! --capacity-at N does both: the completion rate with N in flight, then open-loop runs at fractions of
//! that rate.
//!
//! Per run, over the requests that arrive after --warmup, for --duration seconds: time to first token
//! (from the moment the request was due, to the first chunk with text), the gaps between chunks with
//! text, tokens per second delivered, and the CPU time of the server's processes (--server-pid, Linux).
//! Token counts are the server's own (usage.completion_tokens): engines merge tokens into chunks.
//!
//! The client must stay out of the picture: it reports how late its requests left (lag) and how many
//! cores it used; against `fulmen-loadgen fake` it also reports how long after a chunk was written
//! its arrival was timed. Run it on cores the server is not using (taskset).

mod fake;
mod http;
mod stats;

use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use hyper::body::Bytes;
use serde::Serialize;
use serde_json::{json, Value};
use tokio::runtime::{Builder, Handle};
use tokio::sync::mpsc;

use stats::Pcts;

#[derive(Parser)]
#[command(name = "fulmen-loadgen", about = "Load an OpenAI-compatible streaming server and time it")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Load a server and report latencies, throughput and the server's CPU time.
    Run(Box<RunArgs>),
    /// A server that streams tokens on a fixed schedule: what the client is checked against.
    Fake(FakeArgs),
}

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq)]
enum Workload {
    /// A short prompt, 16 tokens back: the cost of a request (HTTP, template, tokenizer, admission).
    Short,
    /// A short prompt, 300 tokens back: the cost of a token (the scheduling loop, detokenizer, SSE).
    Stream,
    /// ~6000 words of prompt, 300 tokens back: tokenizing and prefill queueing.
    Long,
}

impl Workload {
    fn shape(self) -> (usize, u32) {
        match self {
            Workload::Short => (0, 16),
            Workload::Stream => (0, 300),
            Workload::Long => (6000, 300),
        }
    }
}

#[derive(clap::Args, Clone, Debug)]
struct RunArgs {
    #[arg(long, default_value = "http://127.0.0.1:8000")]
    url: String,
    #[arg(long)]
    model: String,
    #[arg(long, value_enum, default_value = "stream")]
    workload: Workload,
    /// Words of text before each prompt (default: the workload's).
    #[arg(long)]
    context: Option<usize>,
    /// The file the words come from, a different stretch per request (default: one sentence repeated).
    #[arg(long)]
    context_text: Option<PathBuf>,
    /// Tokens per reply (default: the workload's). Sent with ignore_eos, so every reply has this many.
    #[arg(long)]
    max_tokens: Option<u32>,
    /// Open loop: requests per second (Poisson arrivals), one run per value.
    #[arg(long, value_delimiter = ',')]
    rate: Vec<f64>,
    /// Closed loop: requests in flight, one run per value.
    #[arg(long, value_delimiter = ',')]
    concurrency: Vec<usize>,
    /// The completion rate with this many in flight (closed loop), then open loop at --fractions of it.
    #[arg(long)]
    capacity_at: Option<usize>,
    #[arg(long, value_delimiter = ',', default_value = "0.5,0.7,0.8,0.9")]
    fractions: Vec<f64>,
    /// Seconds of load before the measured window.
    #[arg(long, default_value_t = 30.0)]
    warmup: f64,
    /// Seconds measured.
    #[arg(long, default_value_t = 120.0)]
    duration: f64,
    /// Seconds to wait, after the last arrival, for replies still on their way.
    #[arg(long, default_value_t = 60.0)]
    drain: f64,
    /// A request's time limit, seconds.
    #[arg(long, default_value_t = 600.0)]
    timeout: f64,
    /// The arrivals' seed: the same seed and rate give every server the same arrival times.
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// The client's threads (default: the cores it may run on).
    #[arg(long)]
    threads: Option<usize>,
    /// JSON merged into every request's body.
    #[arg(long, default_value = r#"{"chat_template_kwargs":{"enable_thinking":false}}"#)]
    extra_body: String,
    /// The server's process: its CPU time and its descendants' is reported (Linux). Repeat for more.
    #[arg(long)]
    server_pid: Vec<u32>,
    /// A run is within the objective when the 99th percentile of time to first token is under this ...
    #[arg(long, default_value_t = 1000.0)]
    slo_ttft_ms: f64,
    /// ... the 99th percentile of the gaps between chunks is under this, and nothing failed or was left.
    #[arg(long, default_value_t = 100.0)]
    slo_gap_ms: f64,
    /// Append each run's summary to this file, a JSON object per line.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Append every request to this file (CSV).
    #[arg(long)]
    dump: Option<PathBuf>,
    /// A name for the server under test, copied into the summaries.
    #[arg(long, default_value = "")]
    tag: String,
}

#[derive(clap::Args, Clone, Debug)]
struct FakeArgs {
    #[arg(long, default_value_t = 9000)]
    port: u16,
    /// Milliseconds from a request to its first chunk.
    #[arg(long, default_value_t = 20.0)]
    ttft_ms: f64,
    /// Milliseconds between chunks.
    #[arg(long, default_value_t = 5.0)]
    itl_ms: f64,
    #[arg(long)]
    threads: Option<usize>,
}

const PROMPTS: [&str; 8] = [
    "Explain in three short paragraphs why mixture-of-experts models are cheaper to run than dense models of the same size.",
    "Write a short story about a lighthouse keeper who discovers a message in a bottle.",
    "Describe how a CPU cache hierarchy works and why it matters for performance.",
    "What are the main differences between TCP and UDP? Give examples of when to use each.",
    "Summarize the causes and consequences of the French Revolution.",
    "Explain gradient descent to a high school student.",
    "List ten creative uses for a paperclip and explain each briefly.",
    "Describe the water cycle and its importance for life on Earth.",
];

const FILLER: &str = "The history of computing is a story of layered abstractions, each hiding the machinery below \
                      it so that the next generation of engineers could build something larger.";

/// What every run of one invocation shares: where the requests go and what they say.
struct Shared {
    target: http::Target,
    model: String,
    words: usize,
    max_tokens: u32,
    source: Vec<String>,
    extra: serde_json::Map<String, Value>,
    timeout: Duration,
    /// In every prompt's first words, different in every invocation: a prefix cache cannot turn a
    /// prompt seen in an earlier run into a cheaper one.
    nonce: String,
}

impl Shared {
    fn new(a: &RunArgs) -> Result<Shared> {
        let (words, max_tokens) = a.workload.shape();
        let source = match &a.context_text {
            Some(p) => std::fs::read_to_string(p).with_context(|| format!("{}", p.display()))?,
            None => FILLER.to_string(),
        };
        let source: Vec<String> = source.split_whitespace().map(str::to_string).collect();
        if source.is_empty() {
            bail!("--context-text has no words");
        }
        let extra = match serde_json::from_str::<Value>(&a.extra_body).context("--extra-body")? {
            Value::Object(m) => m,
            _ => bail!("--extra-body must be a JSON object"),
        };
        Ok(Shared {
            target: http::Target::parse(&a.url)?,
            model: a.model.clone(),
            words: a.context.unwrap_or(words),
            max_tokens: a.max_tokens.unwrap_or(max_tokens),
            source,
            extra,
            timeout: Duration::from_secs_f64(a.timeout),
            nonce: format!("{:07}", stats::epoch_ns() / 1_000_000 % 10_000_000),
        })
    }

    /// Request `id` of run `run`: its prompt starts with a tag no other request has (tools/bench_openai.py's
    /// prompts and context, so the two tools load a server with the same text).
    fn body(&self, run: usize, id: u64, max_tokens: u32) -> Bytes {
        let mut prompt = format!("[request {}-{run}-{id}] ", self.nonce);
        if self.words > 0 {
            prompt.push_str("Read this passage, then answer.\n\n");
            let start = (id as usize).wrapping_mul(997) % self.source.len();
            for j in 0..self.words {
                if j > 0 {
                    prompt.push(' ');
                }
                prompt.push_str(&self.source[(start + j) % self.source.len()]);
            }
            prompt.push_str("\n\n");
        }
        prompt.push_str(PROMPTS[id as usize % PROMPTS.len()]);
        let mut m = serde_json::Map::new();
        m.insert("model".into(), json!(self.model));
        m.insert("messages".into(), json!([{"role": "user", "content": prompt}]));
        m.insert("max_tokens".into(), json!(max_tokens));
        m.insert("temperature".into(), json!(0));
        m.insert("stream".into(), json!(true));
        m.insert("ignore_eos".into(), json!(true));
        m.insert("stream_options".into(), json!({"include_usage": true}));
        for (k, v) in &self.extra {
            m.insert(k.clone(), v.clone());
        }
        Bytes::from(serde_json::to_vec(&Value::Object(m)).expect("a JSON object"))
    }
}

#[derive(Clone, Copy, Debug)]
struct Timing {
    warmup: f64,
    duration: f64,
    drain: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    Open(f64),
    Closed(usize),
}

#[derive(Clone, Copy, Debug)]
struct Slo {
    ttft_ms: f64,
    gap_ms: f64,
}

#[derive(Serialize, Clone, Debug)]
struct Summary {
    tag: String,
    workload: String,
    mode: &'static str,
    /// Open loop: the arrival rate asked for.
    rate: f64,
    /// Closed loop: requests in flight.
    concurrency: usize,
    /// The measured window: when it began (seconds since the epoch) and how long it was. Samples taken
    /// beside the run (the GPU's utilization) are matched to it by time.
    window_start_epoch_s: f64,
    duration_s: f64,
    /// Requests that arrived in the window: answered, failed, and not answered by the end of the drain.
    arrivals: u64,
    ok: u64,
    errors: u64,
    unfinished: u64,
    error_sample: Option<String>,
    /// Replies that ended in the window, per second.
    completion_rps: f64,
    /// Tokens delivered in the window, per second (a reply's tokens spread evenly from its first to its last).
    tok_s: f64,
    ttft_ms: Pcts,
    /// Between one chunk with text and the next, every gap of every reply.
    gap_ms: Pcts,
    /// Per reply: (last chunk - first chunk) / (tokens - 1).
    tok_interval_ms: Pcts,
    e2e_ms: Pcts,
    tokens_per_req: f64,
    chunks_per_req: f64,
    prompt_tokens: f64,
    /// The client: how late requests left, the cores it used, connections it opened, requests it sent twice.
    lag_ms_p99: f64,
    client_cores: f64,
    conns_opened: u64,
    retried: u64,
    /// The server's processes: cores busy over the window, CPU seconds per 1000 tokens delivered.
    server_cores: Option<f64>,
    server_cpu_s_per_ktok: Option<f64>,
    server_procs: Option<usize>,
    /// Against the fake server: microseconds from a chunk's write to the time taken for it, and the
    /// error that leaves in a gap between two chunks (one chunk's delay less the one before's, unsigned).
    delay_us: Option<Pcts>,
    gap_error_us: Option<Pcts>,
    within_slo: bool,
}

struct Run {
    sh: Arc<Shared>,
    pool: http::Pool,
    run: usize,
    t0: Instant,
    tx: mpsc::UnboundedSender<http::Record>,
    /// Requests started whose arrival is in the window.
    in_window: AtomicU64,
    timing: Timing,
}

impl Run {
    fn count(&self, at: f64) {
        if at >= self.timing.warmup && at < self.timing.warmup + self.timing.duration {
            self.in_window.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Sleep towards `due` by halves, then spin the last millisecond: a sleep may run over (by
/// milliseconds on macOS), and a timer wheel's ticks (1 ms) would bunch the arrivals of a fast run.
fn wait_until(due: Instant) {
    loop {
        let now = Instant::now();
        if now >= due {
            return;
        }
        let left = due - now;
        if left > Duration::from_millis(1) {
            std::thread::sleep(left / 2);
        } else {
            std::hint::spin_loop();
        }
    }
}

/// The open loop's clock, on its own thread: each request starts at its arrival time, whatever the
/// earlier ones are doing.
fn pace(rt: Handle, r: Arc<Run>, rate: f64, seed: u64) {
    let mut rng = stats::Rng(seed);
    let end = r.timing.warmup + r.timing.duration;
    let (mut at, mut id) = (0.0f64, 0u64);
    loop {
        at += -(1.0 - rng.unit()).ln() / rate;
        if at >= end {
            return;
        }
        let body = r.sh.body(r.run, id, r.sh.max_tokens);
        let due = r.t0 + Duration::from_secs_f64(at);
        wait_until(due);
        r.count(at);
        let r2 = r.clone();
        rt.spawn(async move {
            let rec = http::one(&r2.pool, &r2.sh.target, body, due, id, at, r2.sh.timeout).await;
            let _ = r2.tx.send(rec);
        });
        id += 1;
    }
}

/// One of the closed loop's requests in flight: a request, then the next, until the window ends. It
/// starts `delay` into the run: a thousand connections opened in one instant overflow a server's
/// accept queue, and the refusals would be the client's doing.
async fn worker(r: Arc<Run>, next: Arc<AtomicU64>, delay: Duration) {
    tokio::time::sleep_until((r.t0 + delay).into()).await;
    let end = r.timing.warmup + r.timing.duration;
    loop {
        let due = Instant::now();
        let at = due.saturating_duration_since(r.t0).as_secs_f64();
        if at >= end {
            return;
        }
        let id = next.fetch_add(1, Ordering::Relaxed);
        let body = r.sh.body(r.run, id, r.sh.max_tokens);
        r.count(at);
        let rec = http::one(&r.pool, &r.sh.target, body, due, id, at, r.sh.timeout).await;
        let failed = !rec.ok();
        let _ = r.tx.send(rec);
        if failed {
            tokio::time::sleep(Duration::from_millis(100)).await; // a server that refuses is not hammered
        }
    }
}

/// One run: its own runtime, dropped at the end with whatever is still in flight (the server sees
/// those connections close).
#[allow(clippy::too_many_arguments)]
fn run_one(
    sh: &Arc<Shared>,
    timing: Timing,
    mode: Mode,
    run: usize,
    threads: usize,
    seed: u64,
    pids: &[u32],
    slo: Slo,
    tag: &str,
    workload: &str,
    dump: Option<&PathBuf>,
) -> Result<Summary> {
    let rt = Builder::new_multi_thread().worker_threads(threads).enable_all().build()?;
    let (tx, mut rx) = mpsc::unbounded_channel();
    let t0 = Instant::now() + Duration::from_millis(100);
    let window_start = stats::epoch_ns() as f64 / 1e9 + 0.1 + timing.warmup;
    let r =
        Arc::new(Run { sh: sh.clone(), pool: http::Pool::new(), run, t0, tx, in_window: AtomicU64::new(0), timing });
    let (w0, w1) =
        (t0 + Duration::from_secs_f64(timing.warmup), t0 + Duration::from_secs_f64(timing.warmup + timing.duration));

    match mode {
        Mode::Open(rate) => {
            let (h, r2) = (rt.handle().clone(), r.clone());
            std::thread::Builder::new().name("pacer".into()).spawn(move || pace(h, r2, rate, seed))?;
        }
        Mode::Closed(n) => {
            let next = Arc::new(AtomicU64::new(0));
            let ramp = (timing.warmup / 2.0).min(n as f64 / 500.0); // 500 new connections a second
            for i in 0..n {
                rt.spawn(worker(r.clone(), next.clone(), Duration::from_secs_f64(ramp * i as f64 / n as f64)));
            }
        }
    }

    let pids = pids.to_vec();
    let (recs, cpu) = rt.block_on(async {
        // the counters at the window's two ends
        let sampler = tokio::spawn(async move {
            tokio::time::sleep_until(w0.into()).await;
            let a = (stats::tree_cpu_seconds(&pids), stats::self_cpu_seconds());
            tokio::time::sleep_until(w1.into()).await;
            (a, (stats::tree_cpu_seconds(&pids), stats::self_cpu_seconds()))
        });
        let cpu = sampler.await.expect("the sampler");
        // every request has started; the replies still on their way get the drain
        let deadline = tokio::time::Instant::from_std(w1 + Duration::from_secs_f64(timing.drain));
        let mut recs: Vec<http::Record> = Vec::new();
        loop {
            tokio::select! {
                Some(rec) = rx.recv() => recs.push(rec),
                _ = tokio::time::sleep_until(deadline) => break,
                _ = tokio::time::sleep(Duration::from_millis(50)) => {
                    // the pacer, the workers and every request in flight hold the run; each sends its
                    // record before letting go: held by no one else, the run has nothing more to say
                    if Arc::strong_count(&r) == 1 {
                        while let Ok(rec) = rx.try_recv() {
                            recs.push(rec);
                        }
                        break;
                    }
                }
            }
        }
        (recs, cpu)
    });
    let opened = r.pool.opened.load(Ordering::Relaxed);
    let arrivals = r.in_window.load(Ordering::Relaxed);
    rt.shutdown_background();

    if let Some(path) = dump {
        let new = !path.exists();
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
        if new {
            writeln!(f, "tag,workload,mode,run,id,sched_s,lag_ms,status,ttft_ms,total_ms,tokens,chunks,max_gap_ms")?;
        }
        let m = match mode {
            Mode::Open(x) => format!("open:{x:.3}"),
            Mode::Closed(n) => format!("closed:{n}"),
        };
        for x in &recs {
            let gap = x.gaps_us.iter().copied().max().unwrap_or(0) as f64 / 1e3;
            writeln!(
                f,
                "{tag},{workload},{m},{run},{},{:.4},{:.3},{},{:.2},{:.2},{},{},{gap:.2}",
                x.id,
                x.sched,
                x.lag * 1e3,
                x.status,
                x.ttft.map_or(-1.0, |t| t * 1e3),
                x.total * 1e3,
                x.tokens,
                x.chunks
            )?;
        }
    }
    let mut s = summarize(&recs, arrivals, opened, cpu, timing, mode, slo, tag, workload);
    s.window_start_epoch_s = window_start;
    Ok(s)
}

type CpuSample = (Option<(f64, usize)>, f64);

#[allow(clippy::too_many_arguments)]
fn summarize(
    recs: &[http::Record],
    arrivals: u64,
    opened: u64,
    cpu: (CpuSample, CpuSample),
    t: Timing,
    mode: Mode,
    slo: Slo,
    tag: &str,
    workload: &str,
) -> Summary {
    let (w0, w1) = (t.warmup, t.warmup + t.duration);
    let inside = |x: f64| x >= w0 && x < w1;
    let win: Vec<&http::Record> = recs.iter().filter(|r| inside(r.sched)).collect();
    let ok: Vec<&http::Record> = win.iter().copied().filter(|r| r.ok()).collect();
    let bad: Vec<&http::Record> = win.iter().copied().filter(|r| !r.ok()).collect();
    let ms = |v: Vec<f64>| stats::pcts(v.into_iter().map(|x| x * 1e3).collect());

    // tokens delivered in the window, by any reply: its tokens spread evenly from its first chunk to its last
    let mut delivered = 0.0;
    for r in recs.iter().filter(|r| r.status == 200 && r.tokens > 0) {
        let Some(first) = r.ttft else { continue };
        let (a, b) = (r.sched + first, r.sched + r.t_last.max(first));
        delivered += if b > a {
            r.tokens as f64 * ((b.min(w1) - a.max(w0)).max(0.0) / (b - a))
        } else if inside(a) {
            r.tokens as f64
        } else {
            0.0
        };
    }
    let completed = recs.iter().filter(|r| r.ok() && inside(r.sched + r.total)).count();

    let gaps: Vec<f64> = ok.iter().flat_map(|r| r.gaps_us.iter().map(|&g| g as f64 / 1e3)).collect();
    let delays: Vec<f64> = recs.iter().flat_map(|r| r.delays_us.iter().map(|&d| d as f64)).collect();
    let gap_errors: Vec<f64> =
        recs.iter().flat_map(|r| r.delays_us.windows(2).map(|w| (w[1] as f64 - w[0] as f64).abs())).collect();
    let ttft = ms(ok.iter().filter_map(|r| r.ttft).collect());
    let gap = stats::pcts(gaps);
    let ((s0, c0), (s1, c1)) = cpu;
    let server = match (s0, s1) {
        (Some((a, _)), Some((b, n))) => Some((b - a, n)),
        _ => None,
    };
    let unfinished = arrivals.saturating_sub(win.len() as u64);
    // (a reply that came as one chunk has no gaps)
    let within_slo = !ok.is_empty()
        && bad.is_empty()
        && unfinished == 0
        && ttft.p99 <= slo.ttft_ms
        && (gap.p99.is_nan() || gap.p99 <= slo.gap_ms);
    Summary {
        tag: tag.to_string(),
        workload: workload.to_string(),
        mode: if matches!(mode, Mode::Open(_)) { "open" } else { "closed" },
        rate: if let Mode::Open(x) = mode { x } else { 0.0 },
        concurrency: if let Mode::Closed(n) = mode { n } else { 0 },
        window_start_epoch_s: 0.0,
        duration_s: t.duration,
        arrivals,
        ok: ok.len() as u64,
        errors: bad.len() as u64,
        unfinished,
        error_sample: bad
            .first()
            .map(|r| format!("HTTP {}: {}", r.status, r.err.clone().unwrap_or_else(|| "no text in the reply".into()))),
        completion_rps: completed as f64 / t.duration,
        tok_s: delivered / t.duration,
        ttft_ms: ttft,
        gap_ms: gap,
        tok_interval_ms: ms(ok
            .iter()
            .filter(|r| r.tokens > 1)
            .map(|r| (r.t_last - r.ttft.unwrap_or(0.0)) / (r.tokens - 1) as f64)
            .collect()),
        e2e_ms: ms(ok.iter().map(|r| r.total).collect()),
        tokens_per_req: stats::median(ok.iter().map(|r| r.tokens as f64).collect()),
        chunks_per_req: stats::median(ok.iter().map(|r| r.chunks as f64).collect()),
        prompt_tokens: stats::median(ok.iter().map(|r| r.prompt_tokens as f64).collect()),
        lag_ms_p99: ms(win.iter().map(|r| r.lag).collect()).p99,
        client_cores: (c1 - c0) / t.duration,
        conns_opened: opened,
        retried: recs.iter().filter(|r| r.retried).count() as u64,
        server_cores: server.map(|(s, _)| s / t.duration),
        server_cpu_s_per_ktok: server.filter(|_| delivered > 0.0).map(|(s, _)| s / (delivered / 1e3)),
        server_procs: server.map(|(_, n)| n),
        delay_us: if delays.is_empty() { None } else { Some(stats::pcts(delays)) },
        gap_error_us: if gap_errors.is_empty() { None } else { Some(stats::pcts(gap_errors)) },
        within_slo,
    }
}

fn print(s: &Summary) {
    let load = if s.mode == "open" { format!("{:.2} req/s", s.rate) } else { format!("{} in flight", s.concurrency) };
    println!(
        "{load:>14} | {} arrived, {} ok, {} failed, {} left | {:.2} done/s, {:.0} tok/s | TTFT p50 {:.1} p99 {:.1} ms | gap p50 {:.2} p99 {:.2} max {:.1} ms | {:.0} tok / {:.0} chunks a reply | {}",
        s.arrivals,
        s.ok,
        s.errors,
        s.unfinished,
        s.completion_rps,
        s.tok_s,
        s.ttft_ms.p50,
        s.ttft_ms.p99,
        s.gap_ms.p50,
        s.gap_ms.p99,
        s.gap_ms.max,
        s.tokens_per_req,
        s.chunks_per_req,
        if s.within_slo { "within the objective" } else { "OUTSIDE the objective" },
    );
    let server = match (s.server_cores, s.server_cpu_s_per_ktok, s.server_procs) {
        (Some(c), Some(k), Some(n)) => format!("server {c:.2} cores ({n} processes), {k:.3} CPU s per 1000 tokens"),
        _ => "server CPU not measured".to_string(),
    };
    let mut delay = s
        .delay_us
        .map_or(String::new(), |d| format!(" | chunk timed {:.0} us after its write (p99 {:.0})", d.p50, d.p99));
    if let Some(e) = s.gap_error_us {
        delay += &format!(", a gap off by {:.0} us (p99 {:.0})", e.p50, e.p99);
    }
    println!(
        "{:>14} | {server} | client {:.2} cores, left p99 {:.2} ms late, {} connections{}{delay}",
        "",
        s.client_cores,
        s.lag_ms_p99,
        s.conns_opened,
        if s.retried > 0 { format!(", {} sent twice", s.retried) } else { String::new() },
    );
    if let Some(e) = &s.error_sample {
        println!("{:>14} | first failure: {e}", "");
    }
}

fn threads(asked: Option<usize>) -> usize {
    asked.unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get())).max(1)
}

fn run(a: RunArgs) -> Result<()> {
    stats::raise_open_files();
    let sh = Arc::new(Shared::new(&a)?);
    let n_threads = threads(a.threads);
    let timing = Timing { warmup: a.warmup, duration: a.duration, drain: a.drain };
    let slo = Slo { ttft_ms: a.slo_ttft_ms, gap_ms: a.slo_gap_ms };
    let workload = format!("{:?}", a.workload).to_lowercase();
    println!(
        "{} {}: {workload} ({} words of context, {} tokens a reply), warm-up {} s, measured {} s, {n_threads} client threads",
        if a.tag.is_empty() { "server" } else { &a.tag },
        a.url,
        sh.words,
        sh.max_tokens,
        a.warmup,
        a.duration
    );

    // one request first: a server that is not there, or refuses the body, says so here; and an engine's
    // first long prompt (compilation, graph capture) is not timed
    {
        let rt = Builder::new_multi_thread().worker_threads(1).enable_all().build()?;
        let pool = http::Pool::new();
        let rec =
            rt.block_on(http::one(&pool, &sh.target, sh.body(usize::MAX, 0, 8), Instant::now(), 0, 0.0, sh.timeout));
        if !rec.ok() {
            bail!(
                "the warm-up request failed: HTTP {}: {}",
                rec.status,
                rec.err.unwrap_or_else(|| "no text in the reply".into())
            );
        }
        println!(
            "warm-up request: {} prompt tokens, {} tokens back in {:.0} ms",
            rec.prompt_tokens,
            rec.tokens,
            rec.total * 1e3
        );
    }

    let mut n = 0;
    let mut go = |mode: Mode| -> Result<Summary> {
        if n > 0 {
            std::thread::sleep(Duration::from_secs(3)); // the server drops what the last run left
        }
        let s =
            run_one(&sh, timing, mode, n, n_threads, a.seed, &a.server_pid, slo, &a.tag, &workload, a.dump.as_ref())?;
        n += 1;
        print(&s);
        if let Some(path) = &a.out {
            let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
            writeln!(f, "{}", serde_json::to_string(&s)?)?;
        }
        Ok(s)
    };
    for &c in &a.concurrency {
        go(Mode::Closed(c))?;
    }
    if let Some(c) = a.capacity_at {
        // replies' worth of tokens delivered per second (every reply has max_tokens: ignore_eos): with
        // few, long replies the count of those that happened to end inside the window is coarse
        let cap = go(Mode::Closed(c))?.tok_s / sh.max_tokens as f64;
        if cap.is_nan() || cap <= 0.0 {
            bail!("nothing completed with {c} in flight");
        }
        println!("capacity with {c} in flight: {cap:.2} requests/s");
        for &f in &a.fractions {
            go(Mode::Open(cap * f))?;
        }
    }
    for &rate in &a.rate {
        go(Mode::Open(rate))?;
    }
    if n == 0 {
        bail!("nothing to run: give --rate, --concurrency or --capacity-at");
    }
    Ok(())
}

fn fake(a: FakeArgs) -> Result<()> {
    stats::raise_open_files();
    let rt = Builder::new_multi_thread().worker_threads(threads(a.threads)).enable_all().build()?;
    rt.block_on(async {
        let l =
            tokio::net::TcpListener::bind(("127.0.0.1", a.port)).await.with_context(|| format!("port {}", a.port))?;
        println!(
            "fake server on 127.0.0.1:{}: first chunk after {} ms, then one every {} ms",
            a.port, a.ttft_ms, a.itl_ms
        );
        fake::serve(l, Duration::from_secs_f64(a.ttft_ms / 1e3), Duration::from_secs_f64(a.itl_ms / 1e3)).await;
        Ok(())
    })
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Run(a) => run(*a),
        Cmd::Fake(a) => fake(a),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(url: String) -> RunArgs {
        match Cli::parse_from(["fulmen-loadgen", "run", "--url", &url, "--model", "m", "--max-tokens", "20"]).cmd {
            Cmd::Run(a) => *a,
            _ => unreachable!(),
        }
    }

    /// The whole client against the fake server's schedule (first chunk at 20 ms, one every 5 ms): open
    /// loop, then closed loop.
    #[test]
    fn the_fake_servers_schedule_is_what_the_client_reports() {
        let server = Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
        let l = server.block_on(tokio::net::TcpListener::bind("127.0.0.1:0")).unwrap();
        let port = l.local_addr().unwrap().port();
        server.spawn(fake::serve(l, Duration::from_millis(20), Duration::from_millis(5)));

        let sh = Arc::new(Shared::new(&args(format!("http://127.0.0.1:{port}"))).unwrap());
        let t = Timing { warmup: 0.3, duration: 1.5, drain: 10.0 };
        let slo = Slo { ttft_ms: 1000.0, gap_ms: 100.0 };

        let s = run_one(&sh, t, Mode::Open(100.0), 0, 2, 1, &[], slo, "", "t", None).unwrap();
        assert!(s.arrivals > 100 && s.arrivals < 200, "{s:?}"); // ~150 arrivals at 100 a second
        assert_eq!((s.ok, s.errors, s.unfinished), (s.arrivals, 0, 0), "{s:?}");
        assert_eq!((s.tokens_per_req, s.chunks_per_req), (20.0, 20.0), "{s:?}");
        assert!(s.ttft_ms.p50 >= 20.0 && s.ttft_ms.p50 < 26.0, "{s:?}");
        assert!(s.gap_ms.p50 > 3.5 && s.gap_ms.p50 < 6.5, "{s:?}");
        assert!((s.tok_interval_ms.p50 - 5.0).abs() < 0.5, "{s:?}");
        assert!(s.delay_us.unwrap().p50 < 2000.0, "{s:?}");
        assert!((s.tok_s / (s.arrivals as f64 / 1.5 * 20.0) - 1.0).abs() < 0.15, "{s:?}");
        assert!(s.within_slo);

        // 8 in flight, a reply every 20 + 19 * 5 = 115 ms: ~70 replies a second
        let s = run_one(&sh, t, Mode::Closed(8), 1, 2, 1, &[], slo, "", "t", None).unwrap();
        assert_eq!((s.errors, s.unfinished), (0, 0), "{s:?}");
        assert!(s.completion_rps > 55.0 && s.completion_rps < 72.0, "{s:?}");
        assert!(s.conns_opened <= 8, "{s:?}"); // connections are kept
    }

    #[test]
    fn prompts_differ_per_request_and_carry_the_context() {
        let mut a = args("http://x:1".into());
        a.context = Some(50);
        let sh = Shared::new(&a).unwrap();
        let text = |id| {
            let v: Value = serde_json::from_slice(&sh.body(0, id, 5)).unwrap();
            assert_eq!(v["max_tokens"], 5);
            assert_eq!(v["chat_template_kwargs"]["enable_thinking"], false);
            v["messages"][0]["content"].as_str().unwrap().to_string()
        };
        let (p0, p1) = (text(0), text(1));
        assert_ne!(p0, p1);
        assert!(p0.starts_with("[request ") && p0.contains("Read this passage") && p0.ends_with(PROMPTS[0]));
        assert!(p0.split_whitespace().count() > 50);
    }
}
