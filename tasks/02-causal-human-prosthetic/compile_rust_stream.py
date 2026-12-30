#!/usr/bin/env python3
"""Compile Task 02's 5-Step Causal Experimentalist Prosthetic Decoder into a zero-dependency
streaming Rust binary (`rust_runtime/prosthetic_stream.rs`), verify floating-point parity
across all 28 unseen evaluation streams (`69,952` 20-ms bins), and benchmark per-bin latency.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

TASK_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TASK_DIR))
from model_lib import adapt_low_rank_patch, causal_exp_features, prefix_stats_robust  # noqa: E402
from solution.predict import build_or_load_base, predict_case, run_causal_zscore  # noqa: E402

RUST_TEMPLATE = r'''// Auto-generated dependency-free streaming Rust runtime for 7-DoF Human Intracortical Prosthetic Control
// 0 external crates (std only), O(1) fixed ring-buffer memory, strictly causal zero-lookahead execution.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::time::Instant;

const N_CH: usize = 176;
const N_TAUS: usize = 3;
const N_FEAT: usize = N_CH * N_TAUS; // 528
const N_OUT: usize = 7;
const MAX_LAG: usize = 60;
const SQRT_OFFSET: f64 = 0.10;
const K_ZSCORE: f64 = 0.02 / 30.0;
const SMOOTH_BETA: f64 = 0.10;

__KERNEL_CONSTS__

pub struct ProstheticStreamDecoder {
    ring: [[f64; N_CH]; MAX_LAG],
    head: usize,
    seen: usize,
    mean: [f64; N_FEAT],
    var: [f64; N_FEAT],
    ch_gate: [f64; N_FEAT],
    weights: [[f64; N_OUT]; N_FEAT + 1],
    prev_out: [f64; N_OUT],
    has_prev: bool,
}

impl ProstheticStreamDecoder {
    pub fn new(
        init_mean: [f64; N_FEAT],
        init_var: [f64; N_FEAT],
        ch_gate: [f64; N_FEAT],
        weights: [[f64; N_OUT]; N_FEAT + 1],
    ) -> Self {
        Self {
            ring: [[0.0; N_CH]; MAX_LAG],
            head: 0,
            seen: 0,
            mean: init_mean,
            var: init_var,
            ch_gate,
            weights,
            prev_out: [0.0; N_OUT],
            has_prev: false,
        }
    }

    #[inline]
    pub fn step_bin(&mut self, raw_spikes: &[f64; N_CH]) -> [f64; N_OUT] {
        let bias = SQRT_OFFSET.sqrt();
        for c in 0..N_CH {
            let v = if raw_spikes[c] > 0.0 { raw_spikes[c] } else { 0.0 };
            self.ring[self.head][c] = (v + SQRT_OFFSET).sqrt() - bias;
        }
        self.seen += 1;

        let mut z_feat = [0.0f64; N_FEAT];
        // Causal FIR convolution over ring buffer for each tau
        for t_idx in 0..N_TAUS {
            let n_lags = KERNEL_LENS[t_idx];
            let taps = &KERNELS[t_idx];
            let valid_lags = if self.seen < n_lags { self.seen } else { n_lags };
            let base_f = t_idx * N_CH;
            let mut feat_slice = [0.0f64; N_CH];
            for lag in 0..valid_lags {
                let r_idx = (self.head + MAX_LAG - lag) % MAX_LAG;
                let w = taps[lag];
                let row = &self.ring[r_idx];
                for c in 0..N_CH {
                    feat_slice[c] += w * row[c];
                }
            }
            for c in 0..N_CH {
                let f = base_f + c;
                let val = feat_slice[c];
                let delta = val - self.mean[f];
                let sigma = self.var[f].max(1e-8).sqrt();
                let delta_clamped = delta.clamp(-5.0 * sigma, 5.0 * sigma);
                self.mean[f] += K_ZSCORE * delta_clamped;
                self.var[f] = (1.0 - K_ZSCORE) * (self.var[f] + K_ZSCORE * delta * delta);
                let z = (val - self.mean[f]) / self.var[f].max(1e-8).sqrt();
                z_feat[f] = 4.5 * (z / 4.5).tanh() * self.ch_gate[f];
            }
        }

        self.head = (self.head + 1) % MAX_LAG;

        let mut raw_out = self.weights[N_FEAT];
        for f in 0..N_FEAT {
            let zf = z_feat[f];
            let wf = &self.weights[f];
            for o in 0..N_OUT {
                raw_out[o] += zf * wf[o];
            }
        }

        if !self.has_prev {
            self.prev_out = raw_out;
            self.has_prev = true;
        } else {
            for o in 0..N_OUT {
                self.prev_out[o] = SMOOTH_BETA * raw_out[o] + (1.0 - SMOOTH_BETA) * self.prev_out[o];
            }
        }
        self.prev_out
    }
}

fn read_f64_vec(r: &mut BufReader<File>, n: usize) -> Vec<f64> {
    let mut buf = vec![0u8; n * 8];
    r.read_exact(&mut buf).expect("read_exact failed");
    buf.chunks_exact(8)
        .map(|b| f64::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut reader = BufReader::new(File::open(&args[1]).expect("open input bin"));
    let mut writer = BufWriter::new(File::create(&args[2]).expect("open output bin"));

    let mut hdr = [0u8; 8];
    reader.read_exact(&mut hdr).unwrap();
    let n_cases = u64::from_le_bytes(hdr) as usize;

    let mut total_bins: usize = 0;
    let mut compute_ns: u128 = 0;

    for _ in 0..n_cases {
        reader.read_exact(&mut hdr).unwrap();
        let n_bins = u64::from_le_bytes(hdr) as usize;

        let init_mean_v = read_f64_vec(&mut reader, N_FEAT);
        let init_var_v = read_f64_vec(&mut reader, N_FEAT);
        let ch_gate_v = read_f64_vec(&mut reader, N_FEAT);
        let weights_v = read_f64_vec(&mut reader, (N_FEAT + 1) * N_OUT);
        let spikes_v = read_f64_vec(&mut reader, n_bins * N_CH);

        let mut init_mean = [0.0; N_FEAT];
        let mut init_var = [0.0; N_FEAT];
        let mut ch_gate = [0.0; N_FEAT];
        init_mean.copy_from_slice(&init_mean_v);
        init_var.copy_from_slice(&init_var_v);
        ch_gate.copy_from_slice(&ch_gate_v);

        let mut weights = [[0.0; N_OUT]; N_FEAT + 1];
        for i in 0..=N_FEAT {
            for o in 0..N_OUT {
                weights[i][o] = weights_v[i * N_OUT + o];
            }
        }

        let mut dec = ProstheticStreamDecoder::new(init_mean, init_var, ch_gate, weights);
        let mut out_flat = Vec::with_capacity(n_bins * N_OUT);

        let t0 = Instant::now();
        for b in 0..n_bins {
            let mut sp = [0.0f64; N_CH];
            sp.copy_from_slice(&spikes_v[b * N_CH..(b + 1) * N_CH]);
            let y = dec.step_bin(&sp);
            out_flat.extend_from_slice(&y);
        }
        compute_ns += t0.elapsed().as_nanos();
        total_bins += n_bins;

        for val in out_flat {
            writer.write_all(&val.to_le_bytes()).unwrap();
        }
    }
    writer.flush().unwrap();
    let us_per_bin = (compute_ns as f64 / 1000.0) / (total_bins as f64);
    println!(
        "{{\"total_bins\": {}, \"total_compute_ms\": {:.3}, \"us_per_bin\": {:.3}}}",
        total_bins,
        compute_ns as f64 / 1e6,
        us_per_bin
    );
}
'''


def build_kernel_consts(taus_ms: tuple[int, ...] = (80, 200, 480), bin_ms: int = 20) -> str:
    lens = []
    rows = []
    for tau in taus_ms:
        n_lags = min(60, max(1, round(3.0 * tau / bin_ms)))
        lens.append(str(n_lags))
        k = np.exp(-np.arange(0, n_lags, dtype=np.float64) * (bin_ms / float(tau)))
        k /= k.sum()
        padded = np.zeros(60, dtype=np.float64)
        padded[:n_lags] = k
        rows.append("    [" + ", ".join(f"{v:.17e}" for v in padded) + "]")
    return (
        f"const KERNEL_LENS: [usize; N_TAUS] = [{', '.join(lens)}];\n"
        f"const KERNELS: [[f64; MAX_LAG]; N_TAUS] = [\n" + ",\n".join(rows) + "\n];"
    )


def main() -> None:
    train_dir = Path("/home/dell/data/human-bci-bench/task2_train")
    priv_dir = Path("/home/dell/data/human-bci-bench/task2_private")
    rust_dir = TASK_DIR / "rust_runtime"
    rust_dir.mkdir(parents=True, exist_ok=True)

    rs_path = rust_dir / "prosthetic_stream.rs"
    bin_path = rust_dir / "prosthetic_stream"
    rs_code = RUST_TEMPLATE.replace("__KERNEL_CONSTS__", build_kernel_consts())
    rs_path.write_text(rs_code)

    subprocess.run(
        ["rustc", "--edition=2021", "-C", "opt-level=3", "-C", "target-cpu=native", str(rs_path), "-o", str(bin_path)],
        check=True,
    )

    base, taus, s1, s2, s3, s4, beta = build_or_load_base(train_dir, ablate_step=0)
    meta = json.loads((priv_dir / "metadata.json").read_text())

    in_bin = rust_dir / "cases_in.bin"
    out_bin = rust_dir / "cases_out.bin"
    py_preds = []

    with in_bin.open("wb") as f:
        f.write(np.uint64(len(meta["eval"])).tobytes())
        for entry in meta["eval"]:
            with np.load(priv_dir / f"{entry['stem']}.npz", allow_pickle=False) as d:
                c_sp, c_tg, c_mk, e_sp = d["calib_spikes"], d["calib_targets"], d["calib_mask"], d["eval_spikes"]

            py_y = predict_case(base, c_sp, c_tg, c_mk, e_sp, taus, s1, s2, s3, s4, beta)
            py_preds.append(py_y)

            c_feat = causal_exp_features(c_sp, taus_ms=taus, use_poisson_sqrt=True)
            init_mu, init_var = prefix_stats_robust(c_feat, use_huber=True)
            ratio = (init_var + 1e-3) / (base.source_var + 1e-3)
            med = float(np.median(ratio))
            rel_jump = np.abs(np.log(np.maximum(ratio / max(med, 1e-2), 1e-3)))
            ch_gate = 1.0 / np.sqrt(1.0 + (np.maximum(0.0, rel_jump - 1.0) / 0.8) ** 4)
            c_z = run_causal_zscore(c_feat, init_mu, init_var, base.source_var, True, True)
            w_ad = adapt_low_rank_patch(base, c_z, c_tg, c_mk, alpha=100.0, rank=6, use_drift_prior=True, use_low_rank=True)

            f.write(np.uint64(len(e_sp)).tobytes())
            f.write(np.ascontiguousarray(init_mu, dtype="<f8").tobytes())
            f.write(np.ascontiguousarray(init_var, dtype="<f8").tobytes())
            f.write(np.ascontiguousarray(ch_gate, dtype="<f8").tobytes())
            f.write(np.ascontiguousarray(w_ad, dtype="<f8").tobytes())
            f.write(np.ascontiguousarray(e_sp, dtype="<f8").tobytes())

    proc = subprocess.run([str(bin_path), str(in_bin), str(out_bin)], capture_output=True, text=True, check=True)
    rust_bench = json.loads(proc.stdout.strip())

    py_cat = np.concatenate(py_preds, axis=0)
    rs_cat = np.fromfile(out_bin, dtype="<f8").reshape(py_cat.shape)
    max_abs_err = float(np.max(np.abs(py_cat - rs_cat)))
    mean_abs_err = float(np.mean(np.abs(py_cat - rs_cat)))

    in_bin.unlink(missing_ok=True)
    out_bin.unlink(missing_ok=True)

    summary = {
        **rust_bench,
        "rust_binary_bytes": bin_path.stat().st_size,
        "rust_source_lines": len(rs_code.splitlines()),
        "max_abs_parity_error": max_abs_err,
        "mean_abs_parity_error": mean_abs_err,
        "realtime_budget_us": 20000.0,
        "realtime_headroom_x": round(20000.0 / rust_bench["us_per_bin"], 1),
    }
    out_report = Path("/home/dell/Projects/human-bci-bench/results/task2_rust_parity.json")
    out_report.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
