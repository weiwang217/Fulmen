// SPDX-License-Identifier: Apache-2.0
//! One streamed chat completion: the request, and the time every part of the reply arrived.
//!
//! Connections are kept alive and reused, as an SDK's connection pool does: a request takes an idle
//! one or opens one, and gives it back when its reply has ended. A time is taken when a frame of the
//! body comes off the socket, before anything in it is parsed.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use http_body_util::{BodyExt, Full};
use hyper::body::Bytes;
use hyper::client::conn::http1;
use hyper_util::rt::TokioIo;
use serde::Deserialize;
use tokio::net::TcpStream;

use crate::stats::epoch_ns;

/// Where the requests go: `addr` to connect to, the Host header, the path of chat completions.
pub struct Target {
    pub addr: String,
    pub host: String,
    pub path: String,
}

impl Target {
    /// From `http://host:port[/base]`.
    pub fn parse(url: &str) -> Result<Target> {
        let rest = url.strip_prefix("http://").with_context(|| format!("{url}: only http:// URLs"))?;
        let (host, base) = rest.split_once('/').map_or((rest, ""), |(h, b)| (h, b.trim_end_matches('/')));
        let addr = if host.contains(':') { host.to_string() } else { format!("{host}:80") };
        let base = if base.is_empty() { String::new() } else { format!("/{base}") };
        Ok(Target { addr, host: host.to_string(), path: format!("{base}/v1/chat/completions") })
    }
}

type Sender = http1::SendRequest<Full<Bytes>>;

/// Idle connections, the one used last on top. A server closes a connection it has not heard from
/// for a few seconds (uvicorn: 5), and a request sent into that close is lost: one idle for
/// `IDLE_MAX` is not used again.
pub struct Pool {
    idle: Mutex<VecDeque<(Sender, Instant)>>,
    pub opened: AtomicU64,
}

const IDLE_MAX: Duration = Duration::from_secs(2);

impl Pool {
    pub fn new() -> Pool {
        Pool { idle: Mutex::new(VecDeque::new()), opened: AtomicU64::new(0) }
    }

    fn take(&self) -> Option<Sender> {
        let mut q = self.idle.lock().unwrap();
        while let Some((s, since)) = q.pop_back() {
            if since.elapsed() >= IDLE_MAX {
                q.clear(); // the newest is too old: so are the rest
                return None;
            }
            if !s.is_closed() {
                return Some(s);
            }
        }
        None
    }

    fn put(&self, s: Sender) {
        let mut q = self.idle.lock().unwrap();
        while q.front().is_some_and(|(_, since)| since.elapsed() >= IDLE_MAX) {
            q.pop_front();
        }
        q.push_back((s, Instant::now()));
    }
}

async fn open(tg: &Target) -> Result<Sender> {
    let s = TcpStream::connect(&tg.addr).await.with_context(|| format!("connect {}", tg.addr))?;
    s.set_nodelay(true)?;
    let (sender, conn) = http1::handshake(TokioIo::new(s)).await?;
    tokio::spawn(async move {
        let _ = conn.await;
    });
    Ok(sender)
}

/// What one request saw. Times are seconds from `due`, the moment the request was meant to start
/// (an open-loop arrival's time, whatever the client was doing then), except `sched`.
#[derive(Debug, Default)]
pub struct Record {
    pub id: u64,
    /// `due`, in seconds from the run's start.
    pub sched: f64,
    /// How late the request left (the client's own delay).
    pub lag: f64,
    /// The first chunk with text.
    pub ttft: Option<f64>,
    /// The last chunk with text.
    pub t_last: f64,
    /// The end of the reply (or of the attempt).
    pub total: f64,
    /// The server's count (usage.completion_tokens); the chunks with text where it sent none.
    pub tokens: u64,
    pub prompt_tokens: u64,
    pub chunks: u32,
    /// Microseconds between one chunk with text and the next.
    pub gaps_us: Vec<u32>,
    /// The fake server's chunks carry the time they were written: microseconds from then to their arrival.
    pub delays_us: Vec<u32>,
    /// 0: no reply (a connection or protocol failure, or the time limit).
    pub status: u16,
    pub err: Option<String>,
    /// A kept-alive connection failed and the request was sent again on a new one.
    pub retried: bool,
}

impl Record {
    pub fn ok(&self) -> bool {
        self.status == 200 && self.err.is_none() && self.ttft.is_some()
    }
}

#[derive(Deserialize)]
struct Chunk {
    #[serde(default)]
    choices: Vec<Choice>,
    #[serde(default)]
    usage: Option<Usage>,
    #[serde(default)]
    error: Option<serde_json::Value>,
    #[serde(default)]
    t_ns: Option<u64>,
}

#[derive(Deserialize)]
struct Choice {
    #[serde(default)]
    delta: Option<Delta>,
}

// (reasoning comes as reasoning_content from vLLM, SGLang and Fulmen, as reasoning from Ollama)
#[derive(Deserialize)]
struct Delta {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    reasoning: Option<String>,
}

#[derive(Deserialize)]
struct Usage {
    #[serde(default)]
    completion_tokens: Option<u64>,
    #[serde(default)]
    prompt_tokens: Option<u64>,
}

/// Text a reader would see: not whitespace, not Qwen3's <think> / </think> (engines that pass the
/// opening tag on as text and engines that parse it away time the same event; tools/bench_openai.py).
fn has_text(s: &Option<String>) -> bool {
    match s.as_deref() {
        None => false,
        Some(t) if t.contains('<') => !t.replace("<think>", "").replace("</think>", "").trim().is_empty(),
        Some(t) => !t.trim().is_empty(),
    }
}

/// Send `body` and read the reply to its end, within `limit`.
pub async fn one(pool: &Pool, tg: &Target, body: Bytes, due: Instant, id: u64, sched: f64, limit: Duration) -> Record {
    let mut rec = Record { id, sched, ..Record::default() };
    rec.lag = Instant::now().saturating_duration_since(due).as_secs_f64();
    match tokio::time::timeout(limit, stream(pool, tg, body, due, &mut rec)).await {
        Ok(Ok(())) => {}
        Ok(Err(e)) => rec.err = Some(format!("{e:#}")),
        Err(_) => rec.err = Some("time limit".to_string()),
    }
    rec.total = due.elapsed().as_secs_f64();
    if rec.tokens == 0 {
        rec.tokens = rec.chunks as u64;
    }
    rec
}

async fn stream(pool: &Pool, tg: &Target, body: Bytes, due: Instant, rec: &mut Record) -> Result<()> {
    let mut kept = pool.take();
    let (sender, resp) = loop {
        let reused = kept.is_some();
        let mut s = match kept.take() {
            Some(s) => s,
            None => {
                pool.opened.fetch_add(1, Ordering::Relaxed);
                open(tg).await?
            }
        };
        let req = hyper::Request::post(&tg.path)
            .header(hyper::header::HOST, &tg.host)
            .header(hyper::header::CONTENT_TYPE, "application/json")
            .body(Full::new(body.clone()))?;
        let sent = async {
            s.ready().await?;
            s.send_request(req).await
        };
        match sent.await {
            Ok(resp) => break (s, resp),
            // the server closed the idle connection as the request went out: once more, on a new one
            Err(_) if reused => rec.retried = true,
            Err(e) => return Err(e).context("send"),
        }
    };
    rec.status = resp.status().as_u16();
    let mut body = resp.into_body();
    if rec.status != 200 {
        let mut text: Vec<u8> = Vec::new();
        while let Some(Ok(frame)) = body.frame().await {
            if let Some(d) = frame.data_ref() {
                text.extend_from_slice(d);
            }
            if text.len() >= 300 {
                break;
            }
        }
        rec.err = Some(String::from_utf8_lossy(&text[..text.len().min(300)]).into_owned());
        return Ok(());
    }

    let mut buf: Vec<u8> = Vec::with_capacity(1024);
    let mut last: Option<Instant> = None;
    while let Some(frame) = body.frame().await {
        let frame = frame.context("read")?;
        let (now, now_ns) = (Instant::now(), epoch_ns());
        let Some(data) = frame.data_ref() else { continue };
        buf.extend_from_slice(data);
        let mut from = 0;
        while let Some(n) = buf[from..].iter().position(|&b| b == b'\n') {
            let line = &buf[from..from + n];
            from += n + 1;
            let Some(payload) = line.strip_prefix(b"data:") else { continue };
            let payload = payload.trim_ascii();
            if payload == b"[DONE]" {
                continue;
            }
            let c: Chunk = match serde_json::from_slice(payload) {
                Ok(c) => c,
                Err(e) => {
                    rec.err.get_or_insert_with(|| format!("a chunk that is not JSON: {e}"));
                    continue;
                }
            };
            if let Some(e) = c.error {
                rec.err.get_or_insert_with(|| format!("error in the stream: {e}"));
            }
            if let Some(u) = c.usage {
                rec.tokens = u.completion_tokens.unwrap_or(rec.tokens);
                rec.prompt_tokens = u.prompt_tokens.unwrap_or(rec.prompt_tokens);
            }
            let text = c
                .choices
                .iter()
                .filter_map(|ch| ch.delta.as_ref())
                .any(|d| has_text(&d.content) || has_text(&d.reasoning_content) || has_text(&d.reasoning));
            if !text {
                continue;
            }
            rec.chunks += 1;
            match last {
                None => rec.ttft = Some(now.saturating_duration_since(due).as_secs_f64()),
                Some(prev) => rec.gaps_us.push((now - prev).as_micros().min(u32::MAX as u128) as u32),
            }
            last = Some(now);
            if let Some(t) = c.t_ns {
                rec.delays_us.push((now_ns.saturating_sub(t) / 1000).min(u32::MAX as u64) as u32);
            }
        }
        buf.drain(..from);
    }
    if let Some(t) = last {
        rec.t_last = t.saturating_duration_since(due).as_secs_f64();
    }
    pool.put(sender);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn urls() {
        let t = Target::parse("http://127.0.0.1:8000").unwrap();
        assert_eq!(
            (t.addr.as_str(), t.host.as_str(), t.path.as_str()),
            ("127.0.0.1:8000", "127.0.0.1:8000", "/v1/chat/completions")
        );
        let t = Target::parse("http://gw/api/").unwrap();
        assert_eq!((t.addr.as_str(), t.path.as_str()), ("gw:80", "/api/v1/chat/completions"));
        assert!(Target::parse("https://x").is_err());
    }

    #[test]
    fn what_counts_as_text() {
        assert!(has_text(&Some("a".into())));
        assert!(!has_text(&Some(" \n".into())));
        assert!(!has_text(&Some("<think>\n".into())));
        assert!(has_text(&Some("</think>ok".into())));
        assert!(has_text(&Some("a < b".into())));
        assert!(!has_text(&None));
    }
}
