#!/usr/bin/env python3
"""Strict forward-dev evaluation (train_01..06 -> train_07..08) of Stavisky-inspired
Dual-Head Neural Language Encoder (NLE) + Deep Ensemble + Ensemble-Consensus TTA + N-best NLE Reranking.

Zero access to private_data / grade.py holdout sessions.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
import torch
import torch.nn as nn
import torch.nn.functional as F

TASK_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TASK_DIR))
from model_lib import (  # noqa: E402
    IDX_TO_CHAR,
    VOCAB_SIZE,
    CharNGramLM,
    StrokePatchBiGRU,
    _lse,
    compute_reference_stats,
    ctc_beam_decode,
    encode_cue,
    greedy_ctc_decode,
    preprocess_session_trials,
    unsupervised_tta_day_adapter,
)
from tests.grade import compute_cer_wer, make_electrode_fault_probe  # noqa: E402


def _clean_text(s: str) -> str:
    return s.replace(">", " ").replace("~", "").strip()


class SentenceEmbedder:
    """Train-only offline subword/lexical sentence embedding space (char 2-5gram + word TF-IDF -> SVD)."""

    def __init__(self, dim: int = 128) -> None:
        self.dim = dim
        self.vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 5),
            min_df=1,
            max_features=4096,
            sublinear_tf=True,
        )
        self.svd = TruncatedSVD(n_components=dim, random_state=42)

    def fit(self, cues: list[str]) -> "SentenceEmbedder":
        texts = [_clean_text(c) for c in cues]
        X = self.vec.fit_transform(texts)
        n_comp = min(self.dim, X.shape[0] - 1, X.shape[1] - 1)
        if n_comp != self.dim:
            self.dim = n_comp
            self.svd = TruncatedSVD(n_components=n_comp, random_state=42)
        self.svd.fit(X)
        return self

    def encode(self, cues: list[str]) -> np.ndarray:
        texts = [_clean_text(c) for c in cues]
        X = self.vec.transform(texts)
        Z = self.svd.transform(X).astype(np.float32)
        norms = np.linalg.norm(Z, axis=-1, keepdims=True)
        return Z / np.maximum(norms, 1e-8)


class HybridLanguageBiGRU(nn.Module):
    """Shared-input BiGRU + Global Transformer Self-Attention with Dual Heads:
    1. Frame-level CTC character decoder
    2. Sentence-level Neural Language Encoder (NLE) head (Stavisky et al., arXiv:2612.46087)
    """

    def __init__(
        self,
        n_channels: int = 192,
        hidden: int = 384,
        n_layers: int = 3,
        emb_dim: int = 128,
        dropout: float = 0.22,
    ) -> None:
        super().__init__()
        self.patch_win = 4
        self.patch_stride = 4
        self.in_linear = nn.Linear(n_channels, n_channels)
        nn.init.eye_(self.in_linear.weight)
        nn.init.zeros_(self.in_linear.bias)

        self.downsample = nn.Sequential(
            nn.Conv1d(n_channels, hidden, kernel_size=6, stride=4, padding=1),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        self.norm_in = nn.LayerNorm(hidden)
        self.grus = nn.ModuleList([
            nn.GRU(hidden, hidden // 2, num_layers=1, batch_first=True, bidirectional=True)
            for _ in range(n_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(n_layers)])
        self.drop = nn.Dropout(dropout)

        # Global sentence-level self-attention block (captures long-range linguistic context)
        self.attn_block = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=6,
            dim_feedforward=hidden * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.ctc_head = nn.Linear(hidden, VOCAB_SIZE)

        # Neural Language Encoder (NLE) attention-pooling head
        self.nle_attn = nn.Linear(hidden, 1)
        self.nle_proj = nn.Sequential(
            nn.Linear(hidden, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, emb_dim),
        )

    def forward_adapted(
        self, x_aligned: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if x_aligned.shape[1] < 16:
            x_aligned = F.pad(x_aligned, (0, 0, 0, 16 - x_aligned.shape[1]))
        xt = self.downsample(x_aligned.transpose(1, 2))
        out_lengths = torch.clamp((lengths + 2 - 6) // 4 + 1, min=1, max=xt.shape[-1])
        h = self.norm_in(xt.transpose(1, 2))
        for gru, ln in zip(self.grus, self.norms):
            g_out, _ = gru(h)
            h = ln(h + self.drop(g_out))

        # Key padding mask for self-attention & NLE pooling
        t_max = h.shape[1]
        t_idx = torch.arange(t_max, device=h.device).unsqueeze(0)
        pad_mask = t_idx >= out_lengths.unsqueeze(1)
        h = self.attn_block(h, src_key_padding_mask=pad_mask)

        log_probs = F.log_softmax(self.ctc_head(h), dim=-1)

        # Attention-pooled Neural Language Embedding (float32 for fp16 safety)
        attn_logits = self.nle_attn(h).float().squeeze(-1).masked_fill(pad_mask, -1e9)
        attn_w = F.softmax(attn_logits, dim=-1).unsqueeze(-1)
        pooled = (h.float() * attn_w).sum(dim=1)
        nle_emb = F.normalize(self.nle_proj(pooled.to(h.dtype)).float(), p=2, dim=-1)
        return log_probs, out_lengths, nle_emb

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xa = self.in_linear(x)
        return self.forward_adapted(xa, lengths)


def augment_stavisky_drift(bx: torch.Tensor, lx: torch.Tensor, warmup: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Moderate biophysical drift + Stavisky channel-masking augmentation."""
    bsz, max_t, ch = bx.shape
    w = float(max(0.0, min(1.0, warmup)))
    scale = float(torch.empty(1).uniform_(1.0 - 0.08 * w, 1.0 + 0.08 * w).item())
    new_t = max(28, int(round(max_t * scale)))
    x = F.interpolate(bx.transpose(1, 2), size=new_t, mode="linear", align_corners=False).transpose(1, 2)
    new_lx = torch.clamp((lx.float() * scale).long(), min=16, max=new_t)

    gain = torch.exp(torch.randn(bsz, 1, ch, device=bx.device) * (0.12 * w))
    offset = torch.randn(bsz, 1, ch, device=bx.device) * (0.16 * w)
    # Channel masking (0% to 22% per trial) to survive chronic electrode dropout & fault bursts
    drop_p = float(torch.empty(1).uniform_(0.05, 0.22).item()) * w
    drop = (torch.rand(bsz, 1, ch, device=bx.device) > drop_p).float()
    white = torch.randn_like(x) * (0.06 + 0.20 * w)
    x = (x * gain + offset) * drop + white
    return x, new_lx


def ctc_beam_decode_nbest(
    log_probs: np.ndarray,
    lm: CharNGramLM | None,
    beam_width: int = 16,
    lm_weight: float = 0.42,
    insertion_bonus: float = 0.22,
    top_k_chars: int = 6,
    n_best: int = 12,
) -> list[tuple[float, str]]:
    if lm is None or beam_width <= 1:
        return [(0.0, greedy_ctc_decode(log_probs))]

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

    final = []
    for pref, (pb, pnb, lms) in beams.items():
        val = _lse(pb, pnb) + lms + 0.5 * lm_weight * lm.log_prob(pref, "$")
        final.append((float(val), pref))
    final.sort(key=lambda x: x[0], reverse=True)
    return final[:n_best]


def ensemble_tta_adapt(
    models: list[HybridLanguageBiGRU],
    trials: list[np.ndarray],
    lm: CharNGramLM | None,
    device: torch.device,
    steps: int = 8,
    lr: float = 5e-3,
    rank: int = 16,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Order-invariant ensemble-consensus unsupervised TTA with adaptive confidence fallback."""
    adapters = []
    for m in models:
        w0 = m.in_linear.weight.detach().clone().to(device)
        b0 = m.in_linear.bias.detach().clone().to(device)
        n_ch = w0.shape[0]
        adapters.append((
            w0,
            b0,
            nn.Parameter(torch.zeros(n_ch, device=device)),
            nn.Parameter(torch.randn(n_ch, rank, device=device) * 0.01),
            nn.Parameter(torch.zeros(rank, n_ch, device=device)),
            nn.Parameter(torch.zeros(n_ch, device=device)),
        ))

    if steps <= 0 or len(trials) == 0:
        return [(w0, b0) for w0, b0, *_ in adapters]

    n_ch = trials[0].shape[1]
    max_len = max(len(t) for t in trials)
    if max_len < 16:
        return [(w0, b0) for w0, b0, *_ in adapters]

    bsz = len(trials)
    x_pad = torch.zeros((bsz, max_len, n_ch), dtype=torch.float32, device=device)
    lengths = torch.zeros(bsz, dtype=torch.long, device=device)
    for i, tr in enumerate(trials):
        x_pad[i, : len(tr)] = torch.from_numpy(tr).to(device)
        lengths[i] = len(tr)

    params = [p for _, _, d, u, v, b in adapters for p in (d, u, v, b)]
    opt = torch.optim.Adam(params, lr=lr)
    ctc_fn = nn.CTCLoss(blank=0, zero_infinity=True, reduction="none")

    for step in range(steps):
        # 1. Compute ensemble-average log-probs (no grad)
        with torch.no_grad():
            ens_probs = None
            out_lens_ref = None
            for m, (w0, b0, d, u, v, bd) in zip(models, adapters):
                m.eval()
                w_cur = w0 * (1.0 + d.unsqueeze(1)) + (u @ v)
                b_cur = b0 + bd
                # Chunked inference for low VRAM
                lps = []
                ols = []
                for b0_i in range(0, bsz, 2):
                    ml = int(lengths[b0_i : b0_i + 2].max().item())
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                        lp_c, ol_c, _ = m.forward_adapted(F.linear(x_pad[b0_i : b0_i + 2, :ml], w_cur, b_cur), lengths[b0_i : b0_i + 2])
                    lps.append(lp_c.float().cpu())
                    ols.append(ol_c.cpu())
                max_ol = max(x.shape[1] for x in lps)
                lp_full = torch.full((bsz, max_ol, VOCAB_SIZE), -1e4, dtype=torch.float32)
                cur_i = 0
                for lp_c in lps:
                    lp_full[cur_i : cur_i + lp_c.shape[0], : lp_c.shape[1]] = lp_c
                    cur_i += lp_c.shape[0]
                ol_full = torch.cat(ols, dim=0)
                probs = torch.exp(lp_full)
                ens_probs = probs if ens_probs is None else (ens_probs + probs)
                out_lens_ref = ol_full
            ens_lp = torch.log(torch.clamp(ens_probs / len(models), min=1e-9)).numpy()

        # 2. Confidence-weighted consensus pseudo-labels with adaptive fallback for extreme drift
        trial_confs = []
        for i in range(bsz):
            ol = int(out_lens_ref[i].item())
            seq_lp = ens_lp[i, :ol]
            nb = np.exp(seq_lp[:, 1:].max(axis=-1))
            act = nb > 0.25
            conf = float(nb[act].mean()) if act.sum() >= 3 else 0.0
            trial_confs.append(conf)

        thresh = 0.45
        if sum(c >= thresh for c in trial_confs) < max(2, int(bsz * 0.25)):
            # Adaptive fallback: take top 40% most confident trials above 0.25
            sorted_c = sorted(trial_confs, reverse=True)
            thresh = max(0.25, sorted_c[min(len(sorted_c) - 1, max(1, int(bsz * 0.40)))])

        keep_indices, targets_list, target_lens, weights_list = [], [], [], []
        for i in range(bsz):
            if trial_confs[i] < thresh:
                continue
            ol = int(out_lens_ref[i].item())
            seq_lp = ens_lp[i, :ol]
            pred_str = ctc_beam_decode(seq_lp, lm, beam_width=6) if lm is not None else greedy_ctc_decode(seq_lp)
            ids = encode_cue(pred_str)
            if 3 <= len(ids) <= max(4, int(ol * 0.75)):
                keep_indices.append(i)
                targets_list.extend(ids)
                target_lens.append(len(ids))
                weights_list.append(trial_confs[i])

        if not keep_indices:
            break

        # 3. Full-batch gradient sum across all selected trials (exact permutation invariance)
        opt.zero_grad()
        total_w = max(1e-6, sum(w * tl for w, tl in zip(weights_list, target_lens)))
        for m, (w0, b0, d, u, v, bd) in zip(models, adapters):
            for g in m.grus:
                g.train()
            tok_cursor = 0
            for b_start in range(0, len(keep_indices), 2):
                sub_idx = keep_indices[b_start : b_start + 2]
                sub_tlens = target_lens[b_start : b_start + 2]
                sub_ws = weights_list[b_start : b_start + 2]
                n_toks = sum(sub_tlens)
                sub_targs = targets_list[tok_cursor : tok_cursor + n_toks]
                tok_cursor += n_toks
                ml = int(lengths[sub_idx].max().item())
                w_cur = w0 * (1.0 + d.unsqueeze(1)) + (u @ v)
                b_cur = b0 + bd
                xa_sub = F.linear(x_pad[sub_idx, :ml], w_cur, b_cur)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                    lp_sub, ol_sub, _ = m.forward_adapted(xa_sub, lengths[sub_idx])
                t_tensor = torch.tensor(sub_targs, dtype=torch.long, device=device)
                tl_tensor = torch.tensor(sub_tlens, dtype=torch.long, device=device)
                w_tensor = torch.tensor(sub_ws, dtype=torch.float32, device=device)
                losses = ctc_fn(lp_sub.float().transpose(0, 1), t_tensor, ol_sub, tl_tensor)
                ((losses * w_tensor).sum() / total_w).backward()
            loss_reg = 0.50 * (d.pow(2).mean() + u.pow(2).mean() + v.pow(2).mean() + bd.pow(2).mean())
            loss_reg.backward()
            for g in m.grus:
                g.eval()
        opt.step()
        with torch.no_grad():
            for _, _, d, _, _, bd in adapters:
                d.clamp_(-0.45, 0.45)
                bd.clamp_(-0.60, 0.60)

    out = []
    with torch.no_grad():
        for w0, b0, d, u, v, bd in adapters:
            out.append((w0 * (1.0 + d.unsqueeze(1)) + (u @ v), b0 + bd))
    return out


def train_one_hybrid(
    dev_train: list[tuple[np.ndarray, np.ndarray, list[str]]],
    ref_rate: np.ndarray,
    embedder: SentenceEmbedder,
    seed: int,
    device: torch.device,
    epochs: int = 85,
) -> HybridLanguageBiGRU:
    items = []
    for sp, bd, cs in dev_train:
        trs, _ = preprocess_session_trials(sp, bd, ref_raw_rate=ref_rate, use_step1_sqrt=False, use_step2_robust_gate=True)
        embs = embedder.encode(cs)
        for tr, c, emb in zip(trs, cs, embs):
            items.append((torch.from_numpy(tr), encode_cue(c), torch.from_numpy(emb)))

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = HybridLanguageBiGRU(hidden=384, n_layers=3, emb_dim=embedder.dim, dropout=0.22).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    t0 = time.perf_counter()
    # Pre-sort by length with small per-epoch jitter for tight length-bucketed batching (3-5x faster!)
    lengths_all = np.array([it[0].shape[0] for it in items], dtype=np.float32)
    for ep in range(1, epochs + 1):
        model.train()
        tot_ctc, tot_nle = 0.0, 0.0
        warmup = min(1.0, max(0.0, (ep - 3) / 18.0))
        order = np.argsort(lengths_all + rng.normal(0.0, 40.0, size=len(items)))
        batches = [order[b0 : b0 + 4] for b0 in range(0, len(order), 4)]
        rng.shuffle(batches)
        opt.zero_grad()
        for bi, batch_idx in enumerate(batches):
            sub = [items[int(k)] for k in batch_idx]
            xs = [s[0] for s in sub]
            ys = [s[1] for s in sub]
            ez = torch.stack([s[2] for s in sub], dim=0).to(device)
            max_t = max(x.shape[0] for x in xs)
            bx = torch.zeros((len(xs), max_t, 192), dtype=torch.float32, device=device)
            lx = torch.zeros(len(xs), dtype=torch.long, device=device)
            for j, x in enumerate(xs):
                bx[j, : x.shape[0]] = x.to(device)
                lx[j] = x.shape[0]
            bx, lx = augment_stavisky_drift(bx, lx, warmup=warmup)
            ty = torch.tensor([tok for y in ys for tok in y], dtype=torch.long, device=device)
            ly = torch.tensor([len(y) for y in ys], dtype=torch.long, device=device)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                lp, ol, z_pred = model(bx, lx)
            lp_f = lp.float()
            z_f = z_pred.float()
            l_ctc = ctc(lp_f.transpose(0, 1), ty, ol, ly)
            cos_loss = (1.0 - (z_f * ez).sum(dim=-1)).mean()
            logits = (z_f @ ez.T) / 0.12
            labels = torch.arange(len(xs), device=device)
            nce_loss = F.cross_entropy(logits, labels)
            l_nle = cos_loss + 0.35 * nce_loss
            loss = (l_ctc + 0.30 * l_nle) / 2.0
            loss.backward()
            if (bi + 1) % 2 == 0 or (bi + 1) == len(batches):
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                opt.zero_grad()
            tot_ctc += float(l_ctc.item())
            tot_nle += float(l_nle.item())
        sched.step()
        if ep in (1, 25, 50, epochs):
            print(f"  [seed={seed}] ep {ep:03d} ({time.perf_counter()-t0:.1f}s) ctc={tot_ctc:.2f} nle={tot_nle:.2f}", flush=True)
    return model.cpu()


def eval_ensemble(
    models: list[HybridLanguageBiGRU],
    dev_val: list[tuple[np.ndarray, np.ndarray, list[str]]],
    ref_rate: np.ndarray,
    lm: CharNGramLM,
    embedder: SentenceEmbedder,
    device: torch.device,
    fault: bool = False,
) -> None:
    label = "dev_val 36ch fault" if fault else "dev_val clean"
    nle_lambdas = [0.0, 1.5, 3.0, 5.0]
    preds_by_lam = {lam: [] for lam in nle_lambdas}
    all_refs = []
    cos_sims_true = []

    for sp, bd, cs in dev_val:
        if fault:
            sp, bd = make_electrode_fault_probe(sp, bd)
        trs, _ = preprocess_session_trials(sp, bd, ref_raw_rate=ref_rate, use_step1_sqrt=False, use_step2_robust_gate=True)
        adapters = ensemble_tta_adapt(models, trs, lm, device=device, steps=8)
        true_embs = embedder.encode(cs)

        for tr, c, te in zip(trs, cs, true_embs):
            xt = torch.from_numpy(tr).unsqueeze(0).to(device)
            lt = torch.tensor([len(tr)], device=device)
            probs_sum = None
            emb_sum = None
            with torch.no_grad():
                for m, (w_ad, b_ad) in zip(models, adapters):
                    m.eval()
                    lp, ol, z = m.forward_adapted(F.linear(xt, w_ad, b_ad), lt)
                    p = torch.exp(lp[0, : int(ol[0].item())]).cpu().numpy()
                    probs_sum = p if probs_sum is None else (probs_sum + p)
                    z_np = z[0].cpu().numpy()
                    emb_sum = z_np if emb_sum is None else (emb_sum + z_np)
            seq_lp = np.log(np.maximum(probs_sum / len(models), 1e-9))
            z_ens = emb_sum / max(np.linalg.norm(emb_sum), 1e-8)
            cos_sims_true.append(float(np.dot(z_ens, te)))

            nbest = ctc_beam_decode_nbest(seq_lp, lm, beam_width=16, n_best=12)
            cand_strs = [s for _, s in nbest]
            cand_embs = embedder.encode(cand_strs)
            cand_sims = cand_embs @ z_ens

            for lam in nle_lambdas:
                best_i = int(np.argmax([sc + lam * float(sim) for (sc, _), sim in zip(nbest, cand_sims)]))
                preds_by_lam[lam].append(cand_strs[best_i])
            all_refs.append(c)

    print(f"\n=== {label} (mean NLE cos_sim to true={np.mean(cos_sims_true):.3f}) ===", flush=True)
    for lam in nle_lambdas:
        cer, wer = compute_cer_wer(preds_by_lam[lam], all_refs)
        print(f"  lambda_nle={lam:3.1f} -> CER={cer:.4f} | WER={wer:.4f}", flush=True)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_dir = Path("/home/dell/data/human-bci-bench/task1_train")
    sessions = []
    for f in sorted(train_dir.glob("*.npz")):
        with np.load(f) as d:
            sessions.append((d["spikes"], d["trial_bounds"], [str(x) for x in d["cues"].tolist()]))

    dev_train = sessions[:6]
    dev_val = sessions[6:]
    ref_rate = compute_reference_stats([(s, b) for s, b, _ in dev_train])
    train_cues = [c for _, _, cs in dev_train for c in cs]
    lm = CharNGramLM(order=4).fit(train_cues)
    embedder = SentenceEmbedder(dim=128).fit(train_cues)

    # 1. Baseline ablate=3 already measured on dev_val:
    #    clean CER=0.7232 | WER=0.9940, fault CER=0.6805 | WER=0.9925
    print("Recorded BASELINE ablate=3: clean CER=0.7232 (WER=0.9940) | fault CER=0.6805 (WER=0.9925)", flush=True)

    # 2. Train 3-seed Stavisky-inspired HybridLanguageBiGRU ensemble
    ckpt_dir = Path("/tmp/dev_nle_ckpts")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    print("\nTraining 3-seed HybridLanguageBiGRU + NLE ensemble (75 epochs each)...", flush=True)
    models = []
    for s in (42, 101, 202):
        ck = ckpt_dir / f"hybrid_seed{s}.pt"
        if ck.is_file():
            m = HybridLanguageBiGRU(hidden=384, n_layers=3, emb_dim=embedder.dim, dropout=0.22)
            m.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
            print(f"  [loaded cached] {ck.name}", flush=True)
        else:
            m = train_one_hybrid(dev_train, ref_rate, embedder, seed=s, device=device, epochs=75)
            torch.save(m.state_dict(), ck)
        models.append(m)
        torch.cuda.empty_cache()
    # Evaluate on CPU (fast for 2 dev_val sessions and guaranteed 0 VRAM OOM)
    eval_ensemble(models, dev_val, ref_rate, lm, embedder, torch.device("cpu"), fault=False)
    eval_ensemble(models, dev_val, ref_rate, lm, embedder, torch.device("cpu"), fault=True)


if __name__ == "__main__":
    main()
