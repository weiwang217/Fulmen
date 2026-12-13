// SPDX-License-Identifier: Apache-2.0
//! A server that streams tokens on a fixed schedule, to check the client against: a request for
//! max_tokens = n gets n chunks, the first `ttft` after the request, then one every `itl`, each
//! carrying the time it was written (t_ns), then the usage and [DONE]. No model, nothing to wait for
//! but the clock: what the client reports beyond the schedule is the client's own error, and the
//! rate at which that error grows is the client's ceiling.

use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

use crate::stats::epoch_ns;

pub async fn serve(listener: TcpListener, ttft: Duration, itl: Duration) {
    loop {
        let Ok((s, _)) = listener.accept().await else { continue };
        let _ = s.set_nodelay(true);
        tokio::spawn(async move {
            let _ = conn(s, ttft, itl).await;
        });
    }
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

fn content_length(head: &[u8]) -> usize {
    String::from_utf8_lossy(head)
        .lines()
        .filter_map(|l| l.split_once(':'))
        .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
        .and_then(|(_, v)| v.trim().parse().ok())
        .unwrap_or(0)
}

/// One connection: requests one after another (keep-alive), whatever their path.
async fn conn(mut s: TcpStream, ttft: Duration, itl: Duration) -> std::io::Result<()> {
    let mut buf: Vec<u8> = Vec::with_capacity(8192);
    loop {
        let head = loop {
            if let Some(p) = find(&buf, b"\r\n\r\n") {
                break p + 4;
            }
            if s.read_buf(&mut buf).await? == 0 {
                return Ok(());
            }
        };
        let end = head + content_length(&buf[..head]);
        while buf.len() < end {
            if s.read_buf(&mut buf).await? == 0 {
                return Ok(());
            }
        }
        let n = serde_json::from_slice::<serde_json::Value>(&buf[head..end])
            .ok()
            .and_then(|v| v.get("max_tokens").and_then(|m| m.as_u64()))
            .unwrap_or(16);
        buf.drain(..end);

        let start = tokio::time::Instant::now();
        s.write_all(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n")
            .await?;
        for i in 0..n {
            tokio::time::sleep_until(start + ttft + itl * i as u32).await;
            let ev = format!(
                "data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"tok \"}}}}],\"t_ns\":{}}}\n\n",
                epoch_ns()
            );
            s.write_all(format!("{:x}\r\n{ev}\r\n", ev.len()).as_bytes()).await?;
        }
        let ev = format!(
            "data: {{\"choices\":[],\"usage\":{{\"prompt_tokens\":0,\"completion_tokens\":{n}}}}}\n\ndata: [DONE]\n\n"
        );
        s.write_all(format!("{:x}\r\n{ev}\r\n0\r\n\r\n", ev.len()).as_bytes()).await?;
    }
}
