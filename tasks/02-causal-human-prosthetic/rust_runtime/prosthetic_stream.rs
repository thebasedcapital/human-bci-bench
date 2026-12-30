// Auto-generated dependency-free streaming Rust runtime for 7-DoF Human Intracortical Prosthetic Control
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

const KERNEL_LENS: [usize; N_TAUS] = [12, 30, 60];
const KERNELS: [[f64; MAX_LAG]; N_TAUS] = [
    [2.32789103962889266e-01, 1.81296336456788831e-01, 1.41193728800524027e-01, 1.09961786554619689e-01, 8.56383254766684976e-02, 6.66951949421532575e-02, 5.19422700480489594e-02, 4.04526805879269133e-02, 3.15045793192149023e-02, 2.45357910441397487e-02, 1.91084932784524007e-02, 1.48817095285734037e-02, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00],
    [1.00148691725952546e-01, 9.06182836409901576e-02, 8.19948137965637730e-02, 7.41919756080220427e-02, 6.71316756481495636e-02, 6.07432520618991501e-02, 5.49627673587963009e-02, 4.97323685050443595e-02, 4.49997079109172166e-02, 4.07174195184866750e-02, 3.68426447461944681e-02, 3.33366035457627122e-02, 3.01642062784363424e-02, 2.72937025260844290e-02, 2.46963633223437791e-02, 2.23461936234675175e-02, 2.02196721411899705e-02, 1.82955159337679536e-02, 1.65544673991463581e-02, 1.49791015384040556e-02, 1.35536515605079975e-02, 1.22638510829691100e-02, 1.10967913490912749e-02, 1.00407920327955195e-02, 9.08528433799073165e-03, 8.22070522251007983e-03, 7.43840168797074795e-03, 6.73054417765777454e-03, 6.09004821568881992e-03, 5.51050350319837439e-03, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00],
    [4.44600456792625526e-02, 4.26456070781393304e-02, 4.09052167013700882e-02, 3.92358526007188235e-02, 3.76346161552976594e-02, 3.60987270385107611e-02, 3.46255183904001090e-02, 3.32124321870103587e-02, 3.18570147987325344e-02, 3.05569127299140410e-02, 2.93098685323375623e-02, 2.81137168854730772e-02, 2.69663808366969321e-02, 2.58658681949496018e-02, 2.48102680715702288e-02, 2.37977475623016334e-02, 2.28265485647044207e-02, 2.18949847254542133e-02, 2.10014385122212974e-02, 2.01443584050484924e-02, 1.93222562023503686e-02, 1.85337044368561257e-02, 1.77773338970092544e-02, 1.70518312495201892e-02, 1.63559367589439057e-02, 1.56884421003228060e-02, 1.50481882610967767e-02, 1.44340635286375231e-02, 1.38450015599126397e-02, 1.32799795299277743e-02, 1.27380163557318897e-02, 1.22181709929017959e-02, 1.17195408015480923e-02, 1.12412599790053074e-02, 1.07824980564847853e-02, 1.03424584570799769e-02, 9.92037711262035854e-03, 9.51552113697224332e-03, 9.12718755348293324e-03, 8.75470207435857968e-03, 8.39741792985625179e-03, 8.05471474525736031e-03, 7.72599746367237834e-03, 7.41069531280648744e-03, 7.10826081389208907e-03, 6.81816883106731338e-03, 6.53991565954990372e-03, 6.27301815102322431e-03, 6.01701287471573601e-03, 5.77145531271728261e-03, 5.53591908813494144e-03, 5.30999522474826912e-03, 5.09329143687840911e-03, 4.88543144823802393e-03, 4.68605433857933931e-03, 4.49481391700583960e-03, 4.31137812085943036e-03, 4.13542843913937246e-03, 3.96665935945178603e-03, 3.80477783752944084e-03]
];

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
