// SPDX-License-Identifier: Apache-2.0
//! Percentiles, and the operating system's counters: CPU time of the server's processes and of this
//! one, and the open-file limit.

use serde::Serialize;

#[derive(Serialize, Clone, Copy, Debug, Default)]
pub struct Pcts {
    pub p50: f64,
    pub p90: f64,
    pub p99: f64,
    pub max: f64,
}

/// Nearest-rank percentile of sorted values (NaN for none).
pub fn pct(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let rank = (p / 100.0 * sorted.len() as f64).ceil() as usize;
    sorted[rank.clamp(1, sorted.len()) - 1]
}

pub fn pcts(mut v: Vec<f64>) -> Pcts {
    v.sort_by(|a, b| a.total_cmp(b));
    Pcts { p50: pct(&v, 50.0), p90: pct(&v, 90.0), p99: pct(&v, 99.0), max: v.last().copied().unwrap_or(f64::NAN) }
}

pub fn median(v: Vec<f64>) -> f64 {
    pcts(v).p50
}

/// CPU seconds (user + system) used so far by `roots` and every process descended from them, and how
/// many processes that is. A server's worker processes (an engine core, a scheduler, a detokenizer)
/// are its children, so they are counted. None where /proc is not there (macOS) or no root is alive.
#[cfg(target_os = "linux")]
pub fn tree_cpu_seconds(roots: &[u32]) -> Option<(f64, usize)> {
    if roots.is_empty() {
        return None;
    }
    let tick = unsafe { libc::sysconf(libc::_SC_CLK_TCK) } as f64;
    // (pid, parent, utime + stime in ticks) of every process
    let mut procs: Vec<(u32, u32, u64)> = Vec::new();
    for e in std::fs::read_dir("/proc").ok()?.flatten() {
        let Some(pid) = e.file_name().to_str().and_then(|s| s.parse::<u32>().ok()) else { continue };
        let Ok(stat) = std::fs::read_to_string(e.path().join("stat")) else { continue };
        // "pid (comm) state ppid ... utime stime ...": comm may hold spaces and parentheses
        let Some(close) = stat.rfind(')') else { continue };
        let f: Vec<&str> = stat[close + 1..].split_whitespace().collect();
        if f.len() < 13 {
            continue;
        }
        let (Ok(ppid), Ok(ut), Ok(st)) = (f[1].parse::<u32>(), f[11].parse::<u64>(), f[12].parse::<u64>()) else {
            continue;
        };
        procs.push((pid, ppid, ut + st));
    }
    let mut tree: Vec<u32> = roots.to_vec();
    let mut i = 0;
    while i < tree.len() {
        let parent = tree[i];
        for &(pid, ppid, _) in &procs {
            if ppid == parent && !tree.contains(&pid) {
                tree.push(pid);
            }
        }
        i += 1;
    }
    let alive: Vec<u64> = procs.iter().filter(|(pid, _, _)| tree.contains(pid)).map(|p| p.2).collect();
    if alive.is_empty() {
        return None;
    }
    Some((alive.iter().sum::<u64>() as f64 / tick, alive.len()))
}

#[cfg(not(target_os = "linux"))]
pub fn tree_cpu_seconds(_roots: &[u32]) -> Option<(f64, usize)> {
    None
}

/// CPU seconds (user + system) this process has used.
pub fn self_cpu_seconds() -> f64 {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) } != 0 {
        return 0.0;
    }
    let s = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 * 1e-6;
    s(ru.ru_utime) + s(ru.ru_stime)
}

/// A connection is a file: lift the soft limit on open files as far as the system allows.
pub fn raise_open_files() {
    unsafe {
        let mut cur: libc::rlimit = std::mem::zeroed();
        if libc::getrlimit(libc::RLIMIT_NOFILE, &mut cur) != 0 {
            return;
        }
        // macOS refuses values above kern.maxfilesperproc even under an unlimited hard limit
        for want in [1u64 << 20, 65_536, 10_240] {
            let want = (want as libc::rlim_t).min(cur.rlim_max);
            if want <= cur.rlim_cur {
                return;
            }
            let new = libc::rlimit { rlim_cur: want, rlim_max: cur.rlim_max };
            if libc::setrlimit(libc::RLIMIT_NOFILE, &new) == 0 {
                return;
            }
        }
    }
}

pub fn epoch_ns() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0)
}

/// SplitMix64: the arrival times' generator (the same seed gives every server the same arrivals).
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in [0, 1).
    pub fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_rank() {
        let v: Vec<f64> = (1..=100).map(f64::from).collect();
        assert_eq!(pct(&v, 50.0), 50.0);
        assert_eq!(pct(&v, 99.0), 99.0);
        assert_eq!(pct(&v, 100.0), 100.0);
        assert_eq!(pct(&[7.0], 99.0), 7.0);
        assert!(pct(&[], 50.0).is_nan());
    }

    #[test]
    fn exponential_gaps_have_the_rate() {
        let mut r = Rng(1);
        let n = 200_000;
        let mean = (0..n).map(|_| -(1.0 - r.unit()).ln() / 50.0).sum::<f64>() / n as f64;
        assert!((mean * 50.0 - 1.0).abs() < 0.01, "mean gap {mean}");
    }
}
