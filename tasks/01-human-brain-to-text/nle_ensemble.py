#!/usr/bin/env python3
"""Stavisky-inspired Dual-Head Neural Language Encoder (NLE) + Deep Ensemble
+ Order-Invariant Ensemble-Consensus TTA + N-Best NLE Reranking for Task 01.

Inspired by Fogg, Card, Brandman & Stavisky (arXiv:2612.46087) and deep-ensemble
speech decoding (bioRxiv 2026.06.02.729705):
- Drift-safe linear smoothed rates + 5%-95% trimmed robust channel-reliability shield
- Shared input affine layer + 3-layer LayerNorm-Residual BiGRU + Pre-LN Self-Attention
- Joint frame-level CTC + attention-pooled sentence-level NLE head (cosine + InfoNCE)
- Channel-masking (5%-22%) + biophysical gain/offset/time-stretch augmentation
- Order-invariant ensemble-consensus pseudo-label TTA with adaptive confidence fallback
- N-best CTC+LM beam search rescored by cosine similarity to the ensemble NLE embedding
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
import torch
import torch.nn as nn
import torch.nn.functional as F

from model_lib import (
    IDX_TO_CHAR,
    VOCAB_SIZE,
    CharNGramLM,
    _lse,
    ctc_beam_decode,
    encode_cue,
    greedy_ctc_decode,
)


def _clean_text(s: str) -> str:
    return s.replace(">", " ").replace("~", "").strip()


class SentenceEmbedder:
    """Train-only offline subword/lexical sentence embedding space (char 2-5gram TF-IDF -> SVD)."""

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

    def to_dict(self) -> dict:
        return {
            "dim": self.dim,
            "vocabulary": {k: int(v) for k, v in self.vec.vocabulary_.items()},
            "idf": self.vec.idf_.astype(np.float32),
            "components": self.svd.components_.astype(np.float32),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SentenceEmbedder":
        emb = cls(dim=int(data["dim"]))
        emb.vec.vocabulary_ = {str(k): int(v) for k, v in data["vocabulary"].items()}
        emb.vec.idf_ = np.asarray(data["idf"], dtype=np.float64)
        emb.vec._tfidf._idf_diag = None
        # Fit minimal dummy to initialize internal scipy sparse diag cleanly
        from scipy.sparse import diags
        n_feat = len(emb.vec.idf_)
        emb.vec._tfidf.idf_ = emb.vec.idf_
        emb.vec._tfidf._idf_diag = diags(emb.vec.idf_, offsets=0, shape=(n_feat, n_feat), format="csr", dtype=np.float64)
        emb.svd.components_ = np.asarray(data["components"], dtype=np.float64)
        return emb


class HybridLanguageBiGRU(nn.Module):
    """Shared-input BiGRU + Global Transformer Self-Attention with Dual Heads (CTC + NLE)."""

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

        t_max = h.shape[1]
        t_idx = torch.arange(t_max, device=h.device).unsqueeze(0)
        pad_mask = t_idx >= out_lengths.unsqueeze(1)
        h = self.attn_block(h, src_key_padding_mask=pad_mask)

        log_probs = F.log_softmax(self.ctc_head(h), dim=-1)

        attn_logits = self.nle_attn(h).float().squeeze(-1).masked_fill(pad_mask, -1e9)
        attn_w = F.softmax(attn_logits, dim=-1).unsqueeze(-1)
        pooled = (h.float() * attn_w).sum(dim=1)
        nle_emb = F.normalize(self.nle_proj(pooled.to(h.dtype)).float(), p=2, dim=-1)
        return log_probs, out_lengths, nle_emb

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xa = self.in_linear(x)
        return self.forward_adapted(xa, lengths)


def augment_stavisky_drift(bx: torch.Tensor, lx: torch.Tensor, warmup: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, max_t, ch = bx.shape
    w = float(max(0.0, min(1.0, warmup)))
    scale = float(torch.empty(1).uniform_(1.0 - 0.08 * w, 1.0 + 0.08 * w).item())
    new_t = max(28, int(round(max_t * scale)))
    x = F.interpolate(bx.transpose(1, 2), size=new_t, mode="linear", align_corners=False).transpose(1, 2)
    new_lx = torch.clamp((lx.float() * scale).long(), min=16, max=new_t)

    gain = torch.exp(torch.randn(bsz, 1, ch, device=bx.device) * (0.12 * w))
    offset = torch.randn(bsz, 1, ch, device=bx.device) * (0.16 * w)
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
    """Order-invariant ensemble-consensus unsupervised TTA with per-chunk backward (low VRAM)."""
    adapters = []
    for idx_m, m in enumerate(models):
        w0 = m.in_linear.weight.detach().clone().to(device)
        b0 = m.in_linear.bias.detach().clone().to(device)
        n_ch = w0.shape[0]
        # Deterministic seed for u_mat so trial-order reversal gives identical initialization
        gen = torch.Generator(device="cpu").manual_seed(1000 + idx_m)
        u_init = (torch.randn(n_ch, rank, generator=gen) * 0.01).to(device)
        adapters.append((
            w0,
            b0,
            nn.Parameter(torch.zeros(n_ch, device=device)),
            nn.Parameter(u_init),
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

    for _ in range(steps):
        with torch.no_grad():
            ens_probs = None
            out_lens_ref = None
            for m, (w0, b0, d, u, v, bd) in zip(models, adapters):
                m.eval()
                w_cur = w0 * (1.0 + d.unsqueeze(1)) + (u @ v)
                b_cur = b0 + bd
                lps, ols = [], []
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
