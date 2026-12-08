// SPDX-License-Identifier: Apache-2.0
//! Inkling 2 (looped) with its steps on a GPU (ink2_gpu.h) against the torch oracle: whole
//! prompts (the prompt-chunk kernels: tiles of 16 and 8, the device's matrix product for the
//! values where it has one), prompts in pieces, two sequences in one step, and token-by-token
//! decoding (the single-row kernels); rejected drafts, the draft head, the prefix cache.
//!
//! The devices, as the machine has them: an Apple GPU (Metal), a CUDA GPU, and always the kernels
//! as C++ on the host's threads (what CUDA compiles, without CUDA).
//!
//! A file of its own: the switches are process environment, and the CPU executor's bit-for-bit
//! tests must not see them. One test: the modes are loaded one after the other.
//!
//! With f32 activations (FULMEN_INK2_METAL_F32=1 on Metal; the other devices' only mode) the steps
//! must meet the oracle like the CPU path. Metal's default is half (11 bits against the experts'
//! 4): the tiny random model amplifies that into whole units of logit, so that mode is only run
//! (finite logits). The same holds for int8 matrices on every device.

use std::path::PathBuf;

use fulmen::models::{self, BackendKind, LoadOptions, Model, SeqChunk};

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny_inkling2")
}

/// The dense matrices as int8 (`--trunk int8 --head int8`) in the loads that follow.
static INT8: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// `--backend cuda` in the loads that follow.
static CUDA: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn load() -> Box<dyn Model> {
    // the oracle's checks with an f32 cache as well as f32 activations; else the default, half
    let f32 = std::env::var("FULMEN_INK2_METAL_F32").is_ok_and(|v| v == "1");
    let int8 = INT8.load(std::sync::atomic::Ordering::Relaxed);
    let opts = LoadOptions {
        trunk: if int8 { fulmen::tensor::Precision::Int8 } else { fulmen::tensor::Precision::Bf16 },
        head: int8.then_some(fulmen::tensor::Precision::Int8),
        kv_dtype: if f32 { fulmen::models::CacheDtype::F32 } else { fulmen::models::CacheDtype::Auto },
        max_seqs: 2,
        cache_tokens: 256,
        page: 4,
        backend: if CUDA.load(std::sync::atomic::Ordering::Relaxed) { BackendKind::CUDA } else { BackendKind::CPU },
        step_tokens: 64,
        max_rows: 64,
        max_context: 128,
        threads: 4,
        ..Default::default()
    };
    models::load(&fixture(), &opts).expect("load the tiny checkpoint")
}

/// A prompt, its greedy continuation, the oracle's logits at every prompt position.
type Case = (Vec<u32>, Vec<u32>, Vec<Vec<f32>>);

fn argmax(v: &[f32]) -> u32 {
    (0..v.len()).fold(0, |b, i| if v[i] > v[b] { i } else { b }) as u32
}

fn worst(got: &[f32], want: &[Vec<f32>], vocab: usize) -> f32 {
    let mut d = 0.0f32;
    for (i, w) in want.iter().enumerate() {
        for (a, b) in got[i * vocab..(i + 1) * vocab].iter().zip(w) {
            d = d.max((a - b).abs());
        }
    }
    d
}

fn check(tol: f32, exact_text: bool) {
    let raw = std::fs::read_to_string(fixture().join("oracle.json")).expect("oracle.json");
    let v: serde_json::Value = serde_json::from_str(&raw).unwrap();
    let ids =
        |x: &serde_json::Value| x.as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect::<Vec<_>>();
    let mut m = load();
    if !m.describe().contains("steps on") {
        eprintln!("no GPU for the steps: nothing to check ({})", m.describe());
        return;
    }
    let desc = m.describe();
    eprintln!("checking: steps on{}", desc.rsplit("steps on").next().unwrap_or(""));
    let vocab = m.vocab();
    let cases: Vec<Case> = v["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            let want = c["tf_logits"]
                .as_array()
                .unwrap()
                .iter()
                .map(|r| r.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect())
                .collect();
            (ids(&c["prompt"]), ids(&c["greedy"]), want)
        })
        .collect();
    for (prompt, greedy, want) in &cases {
        // the whole prompt in one step
        let s = m.alloc_seq().unwrap();
        let out =
            m.forward(&[SeqChunk { seq: s, pos: 0, tokens: prompt, all_logits: true, draft: 0 }]).unwrap().remove(0);
        let d = worst(&out, want, vocab);
        assert!(d.is_finite() && d < tol, "whole prompt: max |logit diff| {d}");
        // then decoded token by token
        let (mut pos, mut next, mut got) = (prompt.len(), argmax(&out[(prompt.len() - 1) * vocab..]), Vec::new());
        for _ in 0..greedy.len() {
            got.push(next);
            let l =
                m.forward(&[SeqChunk { seq: s, pos, tokens: &[next], all_logits: false, draft: 0 }]).unwrap().remove(0);
            pos += 1;
            next = argmax(&l);
        }
        if exact_text {
            assert_eq!(&got, greedy);
        }
        m.free_seq(s);
        // the prompt in pieces (1, 2, the rest): the histories and the cache carry over
        let s = m.alloc_seq().unwrap();
        let (mut all, mut at) = (Vec::new(), 0);
        for n in [1, 2, prompt.len() - 3] {
            let o = m
                .forward(&[SeqChunk { seq: s, pos: at, tokens: &prompt[at..at + n], all_logits: true, draft: 0 }])
                .unwrap()
                .remove(0);
            all.extend(o);
            at += n;
        }
        let d = worst(&all, want, vocab);
        assert!(d < tol, "prompt in pieces: max |logit diff| {d}");
        m.free_seq(s);
    }
    // drafts, right and wrong, leave the sequence as plain decoding does (the histories go back)
    {
        let (prompt, g, _) = &cases[0];
        let wrong = |t: u32| (t + 1) % vocab as u32;
        let s = m.alloc_seq().unwrap();
        m.forward(&[SeqChunk { seq: s, pos: 0, tokens: prompt, all_logits: false, draft: 0 }]).unwrap();
        let plain: Vec<Vec<f32>> = (0..6)
            .map(|i| {
                m.forward(&[SeqChunk {
                    seq: s,
                    pos: prompt.len() + i,
                    tokens: &g[i..i + 1],
                    all_logits: false,
                    draft: 0,
                }])
                .unwrap()
                .remove(0)
            })
            .collect();
        m.free_seq(s);
        let s = m.alloc_seq().unwrap();
        m.forward(&[SeqChunk { seq: s, pos: 0, tokens: prompt, all_logits: false, draft: 0 }]).unwrap();
        let steps: Vec<(Vec<u32>, usize, usize)> = vec![
            (vec![g[0], wrong(g[1]), wrong(g[2])], 2, 0),
            (vec![g[1], g[2], wrong(g[3])], 2, 1),
            (vec![g[3], g[4], g[5]], 2, 2),
        ];
        let mut at = 0;
        for (toks, draft, ok) in steps {
            let out = m
                .forward(&[SeqChunk { seq: s, pos: prompt.len() + at, tokens: &toks, all_logits: true, draft }])
                .unwrap()
                .remove(0);
            m.accept(s, ok).unwrap();
            for i in 0..=ok {
                let d = out[i * vocab..(i + 1) * vocab]
                    .iter()
                    .zip(&plain[at + i])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f32::max);
                assert!(d.is_finite() && d < tol, "after drafts, token {}: max |logit diff| {d}", at + i);
            }
            at += 1 + ok;
        }
        m.free_seq(s);
    }
    // the draft head (a random one in the fixture: its drafts are wrong, which is the point): after
    // every step it proposes tokens of the vocabulary, the same ones when asked again, and a
    // decode driven by them, kept where the model agrees, gives the plain decode's logits
    {
        use fulmen::models::DraftReq;
        assert!(m.draft_head(), "the fixture's draft head was loaded");
        let (prompt, g, _) = &cases[0];
        let s = m.alloc_seq().unwrap();
        m.forward(&[SeqChunk { seq: s, pos: 0, tokens: prompt, all_logits: false, draft: 0 }]).unwrap();
        let plain: Vec<Vec<f32>> = (0..8)
            .map(|i| {
                m.forward(&[SeqChunk {
                    seq: s,
                    pos: prompt.len() + i,
                    tokens: &g[i..i + 1],
                    all_logits: false,
                    draft: 0,
                }])
                .unwrap()
                .remove(0)
            })
            .collect();
        m.free_seq(s);
        m.flush_prefix_cache();
        let s = m.alloc_seq().unwrap();
        m.forward(&[SeqChunk { seq: s, pos: 0, tokens: prompt, all_logits: false, draft: 0 }]).unwrap();
        let mut at = 0;
        while at < 8 {
            let req = [DraftReq { seq: s, next: g[at], k: 3 }];
            let d = m.draft(&req).unwrap().remove(0);
            assert_eq!(d.len(), 3, "three drafts asked");
            assert!(d.iter().all(|&t| (t as usize) < vocab), "drafts {d:?} outside the vocabulary");
            assert_eq!(m.draft(&req).unwrap().remove(0), d, "the same drafts when asked again");
            let mut toks = vec![g[at]];
            toks.extend(&d);
            let out = m
                .forward(&[SeqChunk { seq: s, pos: prompt.len() + at, tokens: &toks, all_logits: true, draft: 3 }])
                .unwrap()
                .remove(0);
            let ok = (0..3).take_while(|&i| at + 1 + i < 8 && d[i] == g[at + 1 + i]).count();
            m.accept(s, ok).unwrap();
            for i in 0..=ok {
                let e = out[i * vocab..(i + 1) * vocab]
                    .iter()
                    .zip(&plain[at + i])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f32::max);
                assert!(e.is_finite() && e < tol, "with the head's drafts, token {}: max |logit diff| {e}", at + i);
            }
            at += 1 + ok;
        }
        m.free_seq(s);
        m.flush_prefix_cache();
    }
    // a sequence started from the prefix cache (the histories kept by page) continues like the first
    {
        let (prompt, g, _) = &cases[0];
        let text: Vec<u32> = prompt.iter().chain(&g[..9]).copied().collect();
        m.flush_prefix_cache();
        let s = m.alloc_seq().unwrap();
        let plain =
            m.forward(&[SeqChunk { seq: s, pos: 0, tokens: &text, all_logits: true, draft: 0 }]).unwrap().remove(0);
        m.free_seq(s);
        let (s, have) = m.alloc_seq_cached(&text).unwrap();
        assert_eq!(have, (text.len() - 1) / 4 * 4);
        let out = m
            .forward(&[SeqChunk { seq: s, pos: have, tokens: &text[have..], all_logits: true, draft: 0 }])
            .unwrap()
            .remove(0);
        let d = out.iter().zip(&plain[have * vocab..]).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(d.is_finite() && d < tol, "after a cache hit of {have}: max |logit diff| {d}");
        m.free_seq(s);
        m.flush_prefix_cache();
    }
    // both prompts in one step
    let (a, b) = (m.alloc_seq().unwrap(), m.alloc_seq().unwrap());
    let outs = m
        .forward(&[
            SeqChunk { seq: a, pos: 0, tokens: &cases[0].0, all_logits: true, draft: 0 },
            SeqChunk { seq: b, pos: 0, tokens: &cases[1].0, all_logits: true, draft: 0 },
        ])
        .unwrap();
    for (o, c) in outs.iter().zip(&cases) {
        let d = worst(o, &c.2, vocab);
        assert!(d < tol, "two sequences in a step: max |logit diff| {d}");
    }
}

/// The Apple GPU's passes (int8 matrices without a device are a load error, so not elsewhere).
fn metal() {
    check(2e-3, true);
    // the values of runs of 4 rows or more by MPS (in serving: from 32)
    std::env::set_var("FULMEN_INK2_METAL_PV_MIN", "4");
    check(2e-3, true);
    // int8 matrices (a scale per row): as with half activations below, the tiny model turns the
    // rounding into whole units of logit, so only that every path runs and stays finite
    INT8.store(true, std::sync::atomic::Ordering::Relaxed);
    check(f32::MAX, false);
    INT8.store(false, std::sync::atomic::Ordering::Relaxed);
    // half activations: the tiny model's logits move by whole units (see above), so only that
    // every path runs and stays finite; the real model's text is checked against the CPU path
    std::env::set_var("FULMEN_INK2_METAL_F32", "0");
    check(f32::MAX, false);
    std::env::set_var("FULMEN_INK2_METAL_F32", "1");
}

#[test]
fn the_gpu_steps_match_the_oracle() {
    // every draft the head proposes, whatever it thinks of it (in serving: only chains it trusts)
    std::env::set_var("FULMEN_INK2_DRAFT_CONF", "0");
    std::env::set_var("FULMEN_INK2_METAL_F32", "1");
    if cfg!(target_os = "macos") {
        metal();
    }
    // the same graph with the kernels as C++ on the host's threads: what CUDA compiles, on any
    // machine (f32 activations and cache)
    std::env::set_var("FULMEN_INK2_DEVICE", "emu");
    check(2e-3, true);
    INT8.store(true, std::sync::atomic::Ordering::Relaxed);
    check(f32::MAX, false);
    INT8.store(false, std::sync::atomic::Ordering::Relaxed);
    std::env::remove_var("FULMEN_INK2_DEVICE");
    // the same kernels on a CUDA GPU
    if fulmen_kernels::exec::cuda_available() {
        CUDA.store(true, std::sync::atomic::Ordering::Relaxed);
        // The matrix products on the main backend's kernels (the default). With f32 activations
        // (the oracle's check) that is the dense tiles of steps up to 16 rows, the rest stays on
        // the device's own f32 kernels; as served, the dense products take bf16 activations and
        // the experts, unpacked to FP8G, fp16 ones (finite here: the tiny model's routing flips on
        // such rounding; the backend's conformance suite holds the FP8G tiles to the CPU's values)
        std::env::set_var("FULMEN_INK2_CUDA_EXACT", "1");
        check(2e-3, true);
        std::env::remove_var("FULMEN_INK2_CUDA_EXACT");
        check(f32::MAX, false);
        // a sequence's scores and values by cuBLAS from runs of 2 rows (in serving: of 32), in plain
        // f32 against the oracle, then in TF32
        std::env::set_var("FULMEN_INK2_METAL_PV_MIN", "2");
        std::env::set_var("FULMEN_INK2_CUDA_EXACT", "1");
        std::env::set_var("FULMEN_INK2_CUDA_TF32", "0");
        check(2e-3, true);
        std::env::remove_var("FULMEN_INK2_CUDA_TF32");
        std::env::remove_var("FULMEN_INK2_CUDA_EXACT");
        check(f32::MAX, false);
        std::env::remove_var("FULMEN_INK2_METAL_PV_MIN");
        // the shared kernels alone for every matrix (no backend), and for the small kernels too
        std::env::set_var("FULMEN_INK2_CUDA_BE", "0");
        check(2e-3, true);
        std::env::set_var("FULMEN_INK2_CUDA_OWN", "0");
        check(2e-3, true);
        std::env::remove_var("FULMEN_INK2_CUDA_OWN");
        std::env::remove_var("FULMEN_INK2_CUDA_BE");
        INT8.store(true, std::sync::atomic::Ordering::Relaxed);
        check(f32::MAX, false); // (int8 dense matrices on the backend's tiles)
        INT8.store(false, std::sync::atomic::Ordering::Relaxed);
        CUDA.store(false, std::sync::atomic::Ordering::Relaxed);
    }
}
