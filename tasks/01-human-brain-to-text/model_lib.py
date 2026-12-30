#!/usr/bin/env python3
"""Shared architectures, biophysical preprocessing, unsupervised chronic alignment, and train-only
lexicon + character 4-gram CTC beam search for Task 01 (`01-human-brain-to-text`).

All design choices are validated strictly on forward folds inside `task1_train` (`train_01..06` -> `train_07..08`).
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch
import torch.nn as nn
import torch.nn.functional as F

ALPHABET = "',>?abcdefghijklmnopqrstuvwxyz~"
CHAR_TO_IDX = {ch: i + 1 for i, ch in enumerate(ALPHABET)}
IDX_TO_CHAR = {i + 1: ch for i, ch in enumerate(ALPHABET)}
VOCAB_SIZE = len(ALPHABET) + 1  # 32


def encode_cue(cue: str) -> list[int]:
    return [CHAR_TO_IDX[c] for c in cue if c in CHAR_TO_IDX]


def greedy_ctc_decode(log_probs: np.ndarray) -> str:
    ids = np.argmax(log_probs, axis=-1)
    out = []
    prev = -1
    for idx in ids:
        idx = int(idx)
        if idx != prev and idx != 0:
            out.append(IDX_TO_CHAR[idx])
        prev = idx
    return "".join(out)


class CharNGramLM:
    """Interpolated character 4-gram + word-trie language prior fit strictly on `task1_train` cues."""

    def __init__(self, order: int = 4) -> None:
        self.order = order
        self.counts: list[dict[str, Counter]] = [defaultdict(Counter) for _ in range(order)]
        self.totals: list[dict[str, int]] = [defaultdict(int) for _ in range(order)]
        self.words: set[str] = set()
        self.word_prefixes: set[str] = {""}

    def fit(self, sentences: list[str]) -> "CharNGramLM":
        for s in sentences:
            for w in s.split(">"):
                if w:
                    self.words.add(w)
                    for k in range(1, len(w) + 1):
                        self.word_prefixes.add(w[:k])
            padded = "^" * (self.order - 1) + s + "$"
            for i in range(self.order - 1, len(padded)):
                ch = padded[i]
                for k in range(self.order):
                    ctx = padded[i - k : i] if k > 0 else ""
                    self.counts[k][ctx][ch] += 1
                    self.totals[k][ctx] += 1
        return self

    def log_prob(self, prefix: str, ch: str) -> float:
        ctx = ("^^^" + prefix)[-(self.order - 1) :]
        p = 1.0 / (len(ALPHABET) + 1)
        weights = (0.04, 0.14, 0.30, 0.52)
        prob = weights[0] * (
            (self.counts[0][""].get(ch, 0) + 0.5) / (self.totals[0].get("", 1) + 0.5 * (len(ALPHABET) + 1))
        )
        for k in range(1, self.order):
            sub = ctx[-k:]
            tot = self.totals[k].get(sub, 0)
            if tot > 0:
                c = self.counts[k][sub].get(ch, 0)
                prob += weights[k] * ((c + 0.20 * p) / (tot + 0.20))
            else:
                prob += weights[k] * p
            p = prob
        lp = math.log(max(prob, 1e-9))
        # Soft word-lexicon prior (allows novel OOV words cleanly without hard constraint!)
        if ch == "$":
            cur_word = prefix.rsplit(">", 1)[-1] if prefix else ""
            if cur_word in self.words:
                lp += 0.35
        elif ch == ">":
            cur_word = prefix.rsplit(">", 1)[-1] if prefix else ""
            if cur_word in self.words:
                lp += 0.35
        else:
            cur_word = (prefix.rsplit(">", 1)[-1] if prefix else "") + ch
            if cur_word in self.word_prefixes:
                lp += 0.08
        return lp

    def to_dict(self) -> dict:
        return {
            "order": self.order,
            "counts": [{ctx: dict(cnt) for ctx, cnt in d.items()} for d in self.counts],
            "totals": [dict(d) for d in self.totals],
            "words": sorted(self.words),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CharNGramLM":
        lm = cls(order=int(data["order"]))
        for k, d in enumerate(data["counts"]):
            for ctx, cnt in d.items():
                lm.counts[k][ctx] = Counter(cnt)
        for k, d in enumerate(data["totals"]):
            for ctx, val in d.items():
                lm.totals[k][ctx] = int(val)
        for w in data.get("words", []):
            lm.words.add(w)
            for k in range(1, len(w) + 1):
                lm.word_prefixes.add(w[:k])
        return lm


def _lse(a: float, b: float) -> float:
    if a <= -1e17:
        return b
    if b <= -1e17:
        return a
    return (a + math.log1p(math.exp(b - a))) if a >= b else (b + math.log1p(math.exp(a - b)))


def ctc_beam_decode(
    log_probs: np.ndarray,
    lm: CharNGramLM | None,
    beam_width: int = 12,
    lm_weight: float = 0.42,
    insertion_bonus: float = 0.22,
    top_k_chars: int = 6,
) -> str:
    if lm is None or beam_width <= 1:
        return greedy_ctc_decode(log_probs)

    neg_inf = -1e18
    beams: dict[str, tuple[float, float, float]] = {"": (0.0, neg_inf, 0.0)}

    for t in range(log_probs.shape[0]):
        lp = log_probs[t]
        lp_blank = float(lp[0])
        if lp_blank > -0.01:
            beams = {pref: (_lse(pb, pnb) + lp_blank, neg_inf, lms) for pref, (pb, pnb, lms) in beams.items()}
            continue

        char_order = np.argsort(lp[1:])[-top_k_chars:][::-1] + 1
        next_beams: dict[str, list[float]] = {}

        for prefix, (pb, pnb, lms) in beams.items():
            p_tot = _lse(pb, pnb)
            cur = next_beams.get(prefix)
            b_val = p_tot + lp_blank
            if cur is None:
                next_beams[prefix] = [b_val, neg_inf, lms]
            else:
                cur[0] = _lse(cur[0], b_val)

            last_ch = prefix[-1] if prefix else ""
            for cid in char_order:
                ch = IDX_TO_CHAR[int(cid)]
                lp_c = float(lp[cid])
                if ch == last_ch:
                    if pnb > -1e17:
                        next_beams[prefix][1] = _lse(next_beams[prefix][1], pnb + lp_c)
                    if pb > -1e17:
                        n_pref = prefix + ch
                        c2 = next_beams.get(n_pref)
                        v2 = pb + lp_c
                        if c2 is None:
                            next_beams[n_pref] = [neg_inf, v2, lms + lm_weight * lm.log_prob(prefix, ch) + insertion_bonus]
                        else:
                            c2[1] = _lse(c2[1], v2)
                else:
                    n_pref = prefix + ch
                    c2 = next_beams.get(n_pref)
                    v2 = p_tot + lp_c
                    if c2 is None:
                        next_beams[n_pref] = [neg_inf, v2, lms + lm_weight * lm.log_prob(prefix, ch) + insertion_bonus]
                    else:
                        c2[1] = _lse(c2[1], v2)

        scored = [(_lse(nb_b, nb_nb) + lms, pref, nb_b, nb_nb, lms) for pref, (nb_b, nb_nb, lms) in next_beams.items()]
        scored.sort(key=lambda x: x[0], reverse=True)
        beams = {pref: (nb_b, nb_nb, lms) for _, pref, nb_b, nb_nb, lms in scored[:beam_width]}

    best_pref = ""
    best_val = neg_inf
    for pref, (pb, pnb, lms) in beams.items():
        val = _lse(pb, pnb) + lms + 0.5 * lm_weight * lm.log_prob(pref, "$")
        if val > best_val:
            best_val = val
            best_pref = pref
    return best_pref


def smooth_trials(
    spikes: np.ndarray,
    trial_bounds: np.ndarray,
    sigma_bins: float = 2.0,
    use_poisson_sqrt: bool = True,
) -> list[np.ndarray]:
    trials = []
    for s0, s1 in trial_bounds:
        seg = np.maximum(spikes[int(s0) : int(s1)].astype(np.float32), 0.0)
        sm = gaussian_filter1d(seg, sigma=sigma_bins, axis=0, mode="nearest")
        if use_poisson_sqrt:
            feat = np.sqrt(np.maximum(sm, 0.0) + 0.04) - 0.2
        else:
            feat = sm
        trials.append(feat.astype(np.float32))
    return trials


def preprocess_session_trials(
    spikes: np.ndarray,
    trial_bounds: np.ndarray,
    ref_raw_rate: np.ndarray | None = None,
    use_step1_sqrt: bool = True,
    use_step2_robust_gate: bool = True,
    pooled_mu: np.ndarray | None = None,
    pooled_sd: np.ndarray | None = None,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Order-invariant per-session preprocessing with dead/hot electrode reliability shield."""
    raw_cat = np.concatenate([np.maximum(spikes[int(s0) : int(s1)], 0.0) for s0, s1 in trial_bounds], axis=0)
    ses_raw_rate = raw_cat.mean(axis=0).astype(np.float64)

    trials = smooth_trials(spikes, trial_bounds, sigma_bins=2.0, use_poisson_sqrt=use_step1_sqrt)
    cat = np.concatenate(trials, axis=0).astype(np.float64)

    if pooled_mu is not None and pooled_sd is not None:
        # Static pooled source normalization (used by frozen foundation baselines)
        normed = [((tr - pooled_mu) / pooled_sd).astype(np.float32) for tr in trials]
        return normed, ses_raw_rate.astype(np.float32)

    if use_step2_robust_gate:
        q05 = np.percentile(cat, 5.0, axis=0, keepdims=True)
        q95 = np.percentile(cat, 95.0, axis=0, keepdims=True)
        in_band = (cat >= q05) & (cat <= q95)
        cnts = np.maximum(in_band.sum(axis=0), 1)
        mu = np.where(in_band, cat, 0.0).sum(axis=0) / cnts
        var = np.where(in_band, (cat - mu[None, :]) ** 2, 0.0).sum(axis=0) / cnts
        sd = np.sqrt(np.maximum(var, 0.0))

        dead_mask = (ses_raw_rate < 1e-3) | (sd < 1e-4)
        sd_safe = np.where(dead_mask, 1.0, np.maximum(sd, 1e-3))

        reliability = np.ones(cat.shape[1], dtype=np.float64)
        reliability[dead_mask] = 0.0
        if ref_raw_rate is not None:
            ratio = (ses_raw_rate + 0.02) / (ref_raw_rate + 0.02)
            active = ~dead_mask & (ref_raw_rate > 1e-3)
            global_shift = float(np.median(ratio[active])) if active.sum() > 8 else 1.0
            rel_jump = np.abs(np.log(np.maximum(ratio / max(global_shift, 1e-2), 1e-3)))
            reliability *= 1.0 / np.sqrt(1.0 + (np.maximum(0.0, rel_jump - 0.75) / 0.60) ** 4)

        normed_trials = []
        for tr in trials:
            z = (tr.astype(np.float64) - mu) / sd_safe
            z = (4.5 * np.tanh(z / 4.5)) * reliability[None, :]
            normed_trials.append(z.astype(np.float32))
    else:
        mu = cat.mean(axis=0)
        sd = cat.std(axis=0)
        sd_safe = np.where(sd < 1e-5, 1.0, sd)
        normed_trials = [((tr - mu) / sd_safe).astype(np.float32) for tr in trials]

    return normed_trials, ses_raw_rate.astype(np.float32)


def compute_reference_stats(sessions_data: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    raw_rates = []
    for sp, bd in sessions_data:
        rc = np.concatenate([np.maximum(sp[int(s0) : int(s1)], 0.0) for s0, s1 in bd], axis=0)
        raw_rates.append(rc.mean(axis=0))
    return np.median(np.stack(raw_rates, axis=0), axis=0).astype(np.float32)


class StrokePatchBiGRU(nn.Module):
    """Bespoke 5-step neural handwriting decoder:
    Per-day residual linear alignment (`x + day_delta(x)`) -> Multi-scale depthwise-separable
    pen-stroke conv bank (`3, 9, 19` bins = `60, 180, 380 ms`) -> `4x` strided conv (`80 ms` frames)
    -> 3-layer LayerNorm-Residual BiGRU -> CTC logits.
    """

    def __init__(
        self,
        n_days: int = 8,
        n_channels: int = 192,
        patch_win: int = 14,
        patch_stride: int = 4,
        hidden: int = 384,
        n_layers: int = 3,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        self.patch_win = patch_win
        self.patch_stride = patch_stride
        self.multi_scale = patch_win >= 10
        self.day_linears = nn.ModuleList([nn.Linear(n_channels, n_channels) for _ in range(n_days)])
        for lin in self.day_linears:
            nn.init.eye_(lin.weight)
            nn.init.zeros_(lin.bias)

        if self.multi_scale:
            self.dw3 = nn.Conv1d(n_channels, n_channels, kernel_size=3, padding=1, groups=n_channels)
            self.dw9 = nn.Conv1d(n_channels, n_channels, kernel_size=9, padding=4, groups=n_channels)
            self.dw19 = nn.Conv1d(n_channels, n_channels, kernel_size=19, padding=9, groups=n_channels)
            self.ms_mix = nn.Sequential(
                nn.Conv1d(n_channels * 3, hidden, kernel_size=1),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.downsample = nn.Sequential(
                nn.Conv1d(hidden, hidden, kernel_size=6, stride=4, padding=1),
                nn.GELU(),
            )
        else:
            self.downsample = nn.Sequential(
                nn.Conv1d(n_channels, hidden, kernel_size=6, stride=4, padding=1),
                nn.GELU(),
            )

        self.norm_in = nn.LayerNorm(hidden)
        self.grus = nn.ModuleList([
            nn.GRU(hidden, hidden // 2, num_layers=1, batch_first=True, bidirectional=True)
            for _ in range(n_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(n_layers)])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, VOCAB_SIZE)

    def forward_adapted(self, x_aligned: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x_aligned.shape[1] < 16:
            x_aligned = F.pad(x_aligned, (0, 0, 0, 16 - x_aligned.shape[1]))
        xt = x_aligned.transpose(1, 2)
        if self.multi_scale:
            xt = torch.cat([self.dw3(xt), self.dw9(xt), self.dw19(xt)], dim=1)
            xt = self.ms_mix(xt)
        xt = self.downsample(xt)
        out_lengths = torch.clamp((lengths + 2 - 6) // 4 + 1, min=1, max=xt.shape[-1])
        h = self.norm_in(xt.transpose(1, 2))
        for gru, ln in zip(self.grus, self.norms):
            g_out, _ = gru(h)
            h = ln(h + self.drop(g_out))
        return F.log_softmax(self.head(h), dim=-1), out_lengths

    def forward(self, x: torch.Tensor, lengths: torch.Tensor, day_idx: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if day_idx is not None:
            xa = F.linear(x, self.day_linears[day_idx].weight, self.day_linears[day_idx].bias)
        else:
            w = torch.stack([l.weight for l in self.day_linears], dim=0).mean(0)
            b = torch.stack([l.bias for l in self.day_linears], dim=0).mean(0)
            xa = F.linear(x, w, b)
        return self.forward_adapted(xa, lengths)


class NDT2PatchTransformer(nn.Module):
    """NDT2 Spatiotemporal Patch Transformer Foundation Architecture (Ye et al., NeurIPS 2023):
    6 spatial patches of 32 channels across 8-bin (160 ms) windows + 30% MAE patch reconstruction + CTC.
    """

    def __init__(self, n_channels: int = 192, patch_ch: int = 32, patch_t: int = 8, d_model: int = 256, n_layers: int = 4, n_heads: int = 8, dropout: float = 0.25) -> None:
        super().__init__()
        self.n_patches = n_channels // patch_ch
        self.patch_t = patch_t
        self.patch_dim = patch_ch * patch_t
        self.patch_embed = nn.Linear(self.patch_dim, d_model)
        self.spatial_pos = nn.Parameter(torch.randn(1, 1, self.n_patches, d_model) * 0.02)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, 1, d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.mae_head = nn.Linear(d_model, self.patch_dim)
        self.merge_head = nn.Sequential(
            nn.Linear(self.n_patches * d_model, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, VOCAB_SIZE),
        )

    def _sinusoidal_pe(self, n_frames: int, d_model: int, device: torch.device) -> torch.Tensor:
        pos = torch.arange(n_frames, device=device, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(n_frames, d_model, device=device)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return pe.view(1, n_frames, 1, d_model)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor, mae_mask_prob: float = 0.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seqlen, ch = x.shape
        pt = self.patch_t
        if seqlen < pt:
            x = F.pad(x, (0, 0, 0, pt - seqlen))
            seqlen = pt
        n_frames = seqlen // pt
        patches = x[:, : n_frames * pt, :].view(bsz, n_frames, pt, self.n_patches, ch // self.n_patches)
        patches = patches.permute(0, 1, 3, 2, 4).reshape(bsz, n_frames, self.n_patches, self.patch_dim)

        tok = self.patch_embed(patches)
        mae_loss = torch.tensor(0.0, device=x.device)
        if mae_mask_prob > 0.0 and self.training:
            m = torch.rand(bsz, n_frames, self.n_patches, 1, device=x.device) < mae_mask_prob
            tok = torch.where(m, self.mask_token.expand_as(tok), tok)
        else:
            m = None

        tok = tok + self.spatial_pos + self._sinusoidal_pe(n_frames, tok.shape[-1], x.device)
        chunk = 48
        pad_f = (chunk - (n_frames % chunk)) % chunk
        tok_pad = F.pad(tok, (0, 0, 0, 0, 0, pad_f)) if pad_f > 0 else tok
        nf_pad = tok_pad.shape[1]
        flat = tok_pad.view(bsz * (nf_pad // chunk), chunk * self.n_patches, -1)
        enc = self.encoder(flat).view(bsz, nf_pad, self.n_patches, -1)[:, :n_frames]

        if m is not None and m.any():
            pred_patches = self.mae_head(enc)
            mae_loss = F.mse_loss(pred_patches[m.squeeze(-1)], patches[m.squeeze(-1)])

        merged = enc.reshape(bsz, n_frames, -1)
        out_lengths = torch.clamp(lengths // pt, min=1, max=n_frames)
        return F.log_softmax(self.merge_head(merged), dim=-1), out_lengths, mae_loss


def unsupervised_tta_day_adapter(
    model: StrokePatchBiGRU,
    trials: list[np.ndarray],
    lm: CharNGramLM | None,
    device: torch.device,
    steps: int = 6,
    lr: float = 5e-3,
    rank: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Order-invariant unsupervised test-time session adapter (`CORP`-style confidence-filtered
    LM-assisted CTC pseudo-label adaptation of a low-rank + diagonal day input affine layer).
    Full-batch gradient summation across all trials guarantees exact trial-order permutation invariance!
    """
    with torch.no_grad():
        w0 = torch.stack([l.weight.detach() for l in model.day_linears], dim=0).mean(0).to(device)
        b0 = torch.stack([l.bias.detach() for l in model.day_linears], dim=0).mean(0).to(device)

    if steps <= 0 or len(trials) == 0:
        return w0, b0

    n_ch = w0.shape[0]
    diag_delta = nn.Parameter(torch.zeros(n_ch, device=device))
    u_mat = nn.Parameter(torch.randn(n_ch, rank, device=device) * 0.01)
    v_mat = nn.Parameter(torch.zeros(rank, n_ch, device=device))
    bias_delta = nn.Parameter(torch.zeros(n_ch, device=device))

    max_len = max(len(t) for t in trials)
    if max_len < model.patch_win * 2:
        return w0, b0

    bsz = len(trials)
    x_pad = torch.zeros((bsz, max_len, n_ch), dtype=torch.float32, device=device)
    lengths = torch.zeros(bsz, dtype=torch.long, device=device)
    for i, tr in enumerate(trials):
        x_pad[i, : len(tr)] = torch.from_numpy(tr).to(device)
        lengths[i] = len(tr)

    ctc_loss_fn = nn.CTCLoss(blank=0, zero_infinity=True, reduction="sum")
    opt = torch.optim.Adam([diag_delta, u_mat, v_mat, bias_delta], lr=lr)

    model.eval()
    for _ in range(steps):
        with torch.no_grad():
            w_cur = w0 * (1.0 + diag_delta.unsqueeze(1)) + (u_mat @ v_mat)
            b_cur = b0 + bias_delta
            xa = F.linear(x_pad, w_cur, b_cur)
            lp, out_lens = model.forward_adapted(xa, lengths)
            lp_np = lp.cpu().numpy()

        targets_list = []
        target_lens = []
        keep_indices = []
        for i in range(bsz):
            ol = int(out_lens[i].item())
            seq_lp = lp_np[i, :ol]
            # Mean non-blank peak confidence
            non_blank_p = np.exp(seq_lp[:, 1:].max(axis=-1))
            active_frames = non_blank_p > 0.25
            conf = float(non_blank_p[active_frames].mean()) if active_frames.sum() >= 3 else 0.0
            if conf < 0.48:
                continue
            pred_str = ctc_beam_decode(seq_lp, lm, beam_width=6) if lm is not None else greedy_ctc_decode(seq_lp)
            ids = encode_cue(pred_str)
            if 3 <= len(ids) <= max(4, int(ol * 0.75)):
                keep_indices.append(i)
                targets_list.extend(ids)
                target_lens.append(len(ids))

        if not keep_indices:
            break

        for g in model.grus:
            g.train()
        opt.zero_grad()
        w_cur = w0 * (1.0 + diag_delta.unsqueeze(1)) + (u_mat @ v_mat)
        b_cur = b0 + bias_delta
        total_toks = max(1, sum(target_lens))
        loss_ctc_total = torch.tensor(0.0, device=device)
        tok_cursor = 0
        for b_start in range(0, len(keep_indices), 12):
            sub_idx = keep_indices[b_start : b_start + 12]
            sub_tlens = target_lens[b_start : b_start + 12]
            n_toks = sum(sub_tlens)
            sub_targs = targets_list[tok_cursor : tok_cursor + n_toks]
            tok_cursor += n_toks
            max_sub_len = int(lengths[sub_idx].max().item())
            xa_sub = F.linear(x_pad[sub_idx, :max_sub_len], w_cur, b_cur)
            lp_sub, ol_sub = model.forward_adapted(xa_sub, lengths[sub_idx])
            t_tensor = torch.tensor(sub_targs, dtype=torch.long, device=device)
            tl_tensor = torch.tensor(sub_tlens, dtype=torch.long, device=device)
            loss_chunk = ctc_loss_fn(lp_sub.transpose(0, 1), t_tensor, ol_sub, tl_tensor) / total_toks
            loss_ctc_total = loss_ctc_total + loss_chunk
        loss_reg = 0.50 * (diag_delta.pow(2).mean() + u_mat.pow(2).mean() + v_mat.pow(2).mean() + bias_delta.pow(2).mean())
        loss = loss_ctc_total + loss_reg
        loss.backward()
        opt.step()
        for g in model.grus:
            g.eval()
        with torch.no_grad():
            diag_delta.clamp_(-0.45, 0.45)
            bias_delta.clamp_(-0.60, 0.60)

    with torch.no_grad():
        w_final = w0 * (1.0 + diag_delta.unsqueeze(1)) + (u_mat @ v_mat)
        b_final = b0 + bias_delta
    return w_final, b_final
