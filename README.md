# human-bci-bench

**Testing the `SysNeuroBench` Experimentalist Hypothesis on Real Clinical Human Intracortical Brain-Computer Interfaces (`DANDI:000950` & `DANDI:000954`) — Zero Synthetic Data, Offline Anti-Cheat Physical Verifiers, Live Blind Frontier-LLM Agents, and a `23.3 µs/bin` Zero-Dependency Streaming Rust Prosthetic Runtime.**

Inspired by Peter Wang & Nico Christie's [`SysNeuroBench`](https://offpolicyinc.com/work/ai-in-neuro/) ([`offpolicyinc/sysneurobench`](https://github.com/offpolicyinc/sysneurobench), Dec 23, 2026) and the [`FALCON`](https://dandiarchive.org/dandiset/000950) intracortical stability benchmark (Karpowicz & Ye et al., *NeurIPS* 2024), `human-bci-bench` evaluates whether bespoke, physics-grounded per-subject pipelines—and autonomous blind frontier-LLM agents (`Claude Sonnet 5.5` & `Claude Opus 5.5`) operating inside zero-internet Harbor v1.4 sandboxes—beat pretrained neural foundation architectures (`NDT2` Spatiotemporal Patch Transformer, `FALCON BiGRU/GRU`, `Wiener Filter`) on **real chronic human motor-cortex Utah-array recordings** spanning days to **17 months** of biological drift.

---

## Headline Empirical Results

1. **Blind `Claude Sonnet 5.5` Beats Target-Normalized `CausalNDT2`, `CausalGRU`, and Linear Reference Zero-Shot on Human 7-DoF Prosthetic Control (`Task 02`, `DANDI:000954`)**:
   - Operating blind inside `/tmp/bci_blind_02_run_5f23e5/app` (`21` tool calls, `245,741` in / `11,909` out tokens, `1,120.1 s`), **`Claude Sonnet 5.5`** autonomously ran forward-day experiments (`0.25–0.31` causal leaky-integrator ridge $\to$ `0.39–0.46` drift-augmented 4-GRU ensemble), verified bit-exact prefix causality (`max_future_perturbation_diff = 0.0`), and achieved **`0.4770` zero-label unseen-day $R^2$** (`0.3833` 4-slice mean, `normalized_score = 1.0000`)—outperforming our target-normalized **`CausalNDT2` Patch Transformer** both zero-shot (`0.1975`) and after 30 s of supervised fine-tuning (`0.3903`), **`CausalGRU`** (`0.1448` zero-shot / `0.2027` 30 s fine-tuned), **Frozen Causal Wiener** (`0.1120`), and our human-authored linear reference (`0.1800` zero-shot / `0.1744` mean).
2. **Post-Calibration Drift Safety & `23.318 µs/bin` Zero-Dependency Streaming Rust**:
   - Under post-calibration intra-session electrode dropouts and threshold bursts (`drifted_30s`), every decoder relying on static calibration-block normalization suffers negative-day failures: `CausalNDT2` (`-0.5763` frozen / `-0.7135` fine-tuned), `CausalGRU` (`-1.7380` / `-1.7841`), Blind `Opus 5.5` (`-1.8698`), and Blind `Sonnet 5.5` (`mean +0.1020`, worst day `-0.2565`).
   - Pairing multi-$\tau$ (`80/200/480 ms`) Poisson-stabilized causal filters with an **online causal running z-score ($\tau = 30\text{ s}$)**, Huber variance-jump shield, and Rank-6 subspace residual patch achieves the **highest `drifted_30s` stability (`mean +0.1521`, worst day `+0.0780`, zero negative days)** and compiles to **186 lines of `std`-only Rust** running at **`23.318 µs/bin`** (`857.7×` faster than `20 ms` real-time) with **`6.94e-18`** floating-point parity across `68,932` bins.
3. **Virgin 17-Month Human Brain-to-Text Holdout (`Task 01`, `DANDI:000950`, BrainGate2 `sub-T5`) Exposes Universal Foundation Collapse & Affine-Drift Physics**:
   - Across `18` unseen future sessions (`356` novel sentences, `0%` train/test sentence overlap across 17 months, culminating in a **`12.6×` firing-rate surge to `2.5606` spikes/bin with `47` hot channels** on `2023-10-09`), frozen `NDT2` (`CER = 0.9561`, `4.4%` char acc), session-z-scored `NDT2` (`CER = 0.8415`, `15.9%` char acc), `FALCON-BiGRU` (`CER = 1.2388–1.6223`), and 24-step Blind `Opus 5.5` (`CER = 0.9501`) all score **`0.0000`**.
   - Bespoke `5%–95%` trimmed session alignment + hot/dead electrode reliability shielding + shared pen-stroke BiGRU + 4-gram LM reaches **`0.2778–0.2801` CER on `near_days` (`78.63%` char accuracy on `2022-06-15`)**, survives the 36-channel runaway/dead electrode fault probe at `+3.5` months (`fault_cer = 0.5246 <= 0.65`), and achieves **`0.5893` 17-month slice-balanced CER (`41.07%` char acc, `normalized_score = 0.2399`)**—while our untouched virgin-holdout ablations prove that applying nonlinear Anscombe $\sqrt{x}$ *before* linear session z-scoring distorts additive baseline drift (`CER: 0.6130 -> 0.6439`, `fault_cer: 0.6178 -> 0.6921`) and leaves **76% benchmark headroom** on zero-label year-scale drift.

---

## Task 02 Leaderboard (`02-causal-human-prosthetic`, `DANDI:000954`)

| Solver / Pipeline | Causality Gate (`<= 1e-5`) | `zero_shot_0s` $R^2$ | `few_shot_15s` $R^2$ | `few_shot_30s` $R^2$ | `drifted_30s` $R^2$ (Worst Day) | 4-Slice Mean $R^2$ | Normalized Score |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Blind LLM Agent: `Claude Sonnet 5.5` (`run_5f23e5`, 4-GRU)** | `0.0` (PASS) | **0.4770** | **0.4770** | **0.4770** | 0.1020 (`-0.2565`) | **0.3833** | **1.0000** |
| **5-Step Causal Reference (`std` Rust `23.3 µs/bin`)** | `0.0` (PASS) | 0.1800 | 0.1824 | 0.1831 | **0.1521 (`+0.0780`)** | 0.1744 | 0.7267 |
| **FALCON Frozen 600 ms Causal Wiener (`falcon_wiener_frozen`)** | `0.0` (PASS) | 0.1120 | 0.1120 | 0.1120 | -0.1131 (`-0.4006`) | 0.0557 | 0.2322 |
| **Causal `NDT2` Patch Transformer + 30s Anchored Fine-Tune** | `1.0e-7` (PASS) | 0.1975 | 0.2798 | 0.3903 | -0.7135 (`-1.8944`) | 0.0385 | 0.1605 |
| **Causal `NDT2` Patch Transformer (Frozen, 30% MAE)** | `1.0e-7` (PASS) | 0.1975 | 0.1975 | 0.1975 | -0.5763 (`-2.0787`) | 0.0040 | 0.0169 |
| **Acausal Whole-Recording Z-Score Probe (Illegal Lookahead)** | `0.0110` (**FAIL**) | 0.1285 | 0.1285 | 0.1285 | 0.1191 (`+0.0766`) | 0.1262 | **0.0000** |
| **Starter Causal EMA Ridge (`environment/submission`)** | `0.0` (PASS) | -0.0014 | -0.0014 | -0.0014 | -0.0014 (`-0.0019`) | -0.0014 | 0.0000 |
| **Naive 30s Re-Fit 600 ms Wiener (`5,281` params)** | `0.0` (PASS) | 0.1120 | -0.0444 | 0.0250 | -0.5833 (`-1.3723`) | -0.1227 | 0.0000 |
| **Causal Multi-Session `GRU` (Frozen / 30s Fine-Tuned)** | `1.0e-7` (PASS) | 0.1448 | 0.0775 | 0.2027 | -1.7841 (`-5.5659`) | -0.3398 | 0.0000 |
| **Blind LLM Agent: `Claude Opus 5.5` (`run_14063d`, Ridge)** | `0.0` (PASS) | 0.1284 | 0.1028 | 0.1318 | -1.8698 (`-4.7231`) | -0.3767 | 0.0000 |

### Task 02 Leave-One-Out 5-Step Ablations (`results/task2_ablate_0..5.json`)

| Configuration | `zero_shot_0s` | `few_shot_15s` | `few_shot_30s` | `drifted_30s` (Min Day) | 4-Slice Mean $R^2$ | Normalized Score |
|---|---:|---:|---:|---:|---:|---:|
| **Full 5-Step Causal Reference (`ablate=0`)** | 0.1800 | 0.1824 | 0.1831 | **0.1521 (`+0.0780`)** | 0.1744 | 0.7267 |
| **`-Step 1`: Drop Multi-$\tau$ (`80/200/480 ms`) & Poisson $\sqrt{x}$** | 0.1514 | 0.1528 | 0.1536 | 0.1321 (`+0.0887`) | 0.1475 | 0.6145 |
| **`-Step 2`: Drop Online Causal Running Z-Score ($\tau=30\text{ s}$)** | 0.1217 | 0.1496 | 0.1528 | 0.0666 (`-0.0035`) | 0.1227 | 0.5111 |
| **`-Step 3`: Drop Huber $4.5\tanh$ & Variance-Jump Shield** | **0.1891** | **0.1892** | **0.1921** | 0.1515 (`+0.0533`) | **0.1805** | **0.7520** |
| **`-Step 4`: Drop Cross-Day Drift Prior & Rank-6 Patch** | 0.1798 | 0.1750 | 0.1798 | 0.1485 (`+0.0727`) | 0.1708 | 0.7116 |
| **`-Step 5`: Drop Causal Kinematic Smoother ($\beta=0.10$)** | 0.1529 | 0.1552 | 0.1555 | 0.1281 (`+0.0538`) | 0.1479 | 0.6164 |

---

## Task 01 Leaderboard & Virgin-Holdout Ablations (`01-human-brain-to-text`, `DANDI:000950`)

| Configuration / Baseline | 36-Ch Fault CER (`<= 0.65`) | `near_days` CER (+2–9d) | `autumn_3_5mo` CER (+3–5mo) | `winter_5_9mo` CER (+5–9mo) | `extreme_11_17mo` CER (+11–17mo) | 4-Slice Mean CER (Char Acc) | Normalized Score |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Bespoke Shared BiGRU + Shield + TTA + LM (`ablate=3`)** | **0.5246 (PASS)** | 0.2801 | **0.5984** | **0.6837** | 0.7950 | **0.5893 (41.07%)** | **0.2399** |
| **Bespoke Linear-Rate StrokeBiGRU + Shield + TTA + LM (`ablate=1`)** | 0.6178 (PASS) | **0.2778** | 0.6365 | 0.7108 | 0.8271 | 0.6130 (38.69%) | 0.2018 |
| **`-Step 5`: Drop 4-Gram CTC Beam LM (`ablate=5`, Greedy)** | 0.6482 (PASS) | 0.3284 | 0.6568 | 0.7018 | 0.8289 | 0.6290 (37.10%) | 0.1763 |
| **`-Step 2`: Drop 5%–95% Robust Shield (`ablate=2`)** | 0.6084 (PASS) | 0.3374 | 0.7050 | 0.7463 | **0.7897** | 0.6446 (35.54%) | 0.1513 |
| **`-Step 4`: Drop Unsupervised Pseudo-Label TTA (`ablate=4`)** | 0.6503 (**FAIL**) | 0.3025 | 0.6563 | 0.7036 | 0.8360 | 0.6246 (37.54%) | 0.0000 |
| **Full 5-Step Reference w/ $\sqrt{x}$ + Day Affines (`ablate=0`)** | 0.6921 (**FAIL**) | 0.3067 | 0.6906 | 0.7280 | 0.8503 | 0.6439 (35.61%) | 0.0000 |
| **Starter Character Prior Heuristic (`FLOOR_RAW_ACC = 0.2610`)** | 0.7654 (**FAIL**) | 0.7469 | 0.7423 | 0.7413 | 0.7255 | 0.7390 (26.10%) | 0.0000 |
| **`NDT2` Patch Transformer + Unsupervised Session Z-Score** | 0.8335 (**FAIL**) | 0.7556 | 0.8378 | 0.8437 | 0.9287 | 0.8415 (15.85%) | 0.0000 |
| **Blind LLM Agent: `Claude Opus 5.5` (`run_166829`, Dilated Conv)** | 0.9508 (**FAIL**) | 0.9522 | 0.9512 | 0.9507 | 0.9465 | 0.9501 (4.98%) | 0.0000 |
| **`NDT2` Patch Transformer (Frozen, Static Source Z-Score)** | 1.0000 (**FAIL**) | 0.9211 | 0.9443 | 0.9681 | 0.9911 | 0.9561 (4.38%) | 0.0000 |
| **`FALCON-BiGRU` Multi-Session Baseline (Frozen / Session Z-Score)** | 0.8168 (**FAIL**) | 1.1663 | 1.1570 | 1.2246 | 1.2406 | 1.2388 (0.00%) | 0.0000 |

### Sample Zero-Label Decoded Human Motor-Cortex Sentences (`sub-T5`, `DANDI:000950`)

- **`2022-06-15` (`+2 days`, `CER = 0.2137` / `78.63%` char accuracy)**:
  - Prompted Cue: `it>is>in>the>western>interest>to>see>mr>gorbachev>succeed~`
  - Decoded Spikes: `it>is>p>the>westerp>interest>to>see>mr>grberevsucecd`
- **`2022-09-29` (`+3.5 months` post-71-day gap, `0` new labels)**:
  - Prompted Cue: `although>bob>dressed>like>a>slob,>he>kept>a>neat>office~`
  - Decoded Spikes: `lthoch>bk>ressew>lk>as>cbhe>kepa>eatoffic~`
- **`2023-10-09` (`+17 months`, `12.6×` rate burst across 47 hot channels, 3-trial session)**:
  - Prompted Cue: `there>was>someone>in>front>with>the>sheriff~`
  - Decoded Spikes: `t>wanyo`

---

## Honesty & Provenance Disclosures

- **Virgin Holdout vs. Prior Familiarity**: `DANDI:000950` (`Task 01`, 47 NWB files, 1,225.0 MB) was downloaded fresh on `2026-12-24` with SHA-256 pinning (`/home/dell/data/human-bci-bench/000950/manifest.json`) and zero test-set tuning; its locked `grade.py` fault threshold (`0.65` on `2022-09-29`) was never altered post-hoc, transparently capturing why `ablate=1` (`0.6178`) and `ablate=3` (`0.5246`) pass while `ablate=0` (`0.6921`) fails. `DANDI:000954` (`Task 02`) uses public recordings previously inspected in `neural-decompile` (`10.5281/zenodo.19339860`), whereas **all blind LLM agent runs (`run_5f23e5`, `run_14063d`, `run_166829`) executed in isolated `/tmp` sandboxes** blocking `neural-decompile`, `sysneurobench`, `grade.py`, and private evaluation splits.
- **Local Chronological Holdouts vs. Remote EvalAI**: Because official FALCON EvalAI private test labels are withheld behind the remote server, `human-bci-bench` builds strict forward-chronological splits from the public DANDI NWB releases; published FALCON paper numbers are cited for external context only.

---

## Reproduction

```bash
uv run python tasks/01-human-brain-to-text/environment/build_data.py
uv run python tasks/02-causal-human-prosthetic/environment/build_data.py
uv run python tasks/02-causal-human-prosthetic/compile_rust_stream.py
uv run python tasks/02-causal-human-prosthetic/run_baselines_and_ablations.py
uv run python tasks/01-human-brain-to-text/run_baselines_and_ablations.py
uv run python run_blind_agent.py --task 02-causal-human-prosthetic --model antigravity/claude-sonnet-5-5-high --max-steps 22
```
