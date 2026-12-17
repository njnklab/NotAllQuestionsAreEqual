"""Conditional profile estimation and local acoustic feature helpers."""

from __future__ import annotations

import csv
import math
from typing import List, Optional, Tuple

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from torch import nn

from sense.constants import CACHE_DIR, DATA_DIR
from sense.data.dataset import (
    _filter_tokens_by_intervals as _filter_tokens_by_intervals,
)
from sense.models.exact_sum_dp import forward_tables, observed_log_prob, safe_logsumexp
from sense.models.sparse_control import fit_control_prior


def proj_matrix(J: int, device: torch.device, dtype=torch.float32) -> torch.Tensor:
    return torch.eye(J, device=device, dtype=dtype) - torch.ones(
        (J, J), device=device, dtype=dtype
    ) / float(J)


def severity_strata(y: np.ndarray) -> np.ndarray:
    s = y.sum(axis=1)
    bins = np.zeros(len(s), dtype=np.int64)
    bins[(s >= 1) & (s <= 4)] = 1
    bins[(s >= 5) & (s <= 9)] = 2
    bins[s >= 10] = 3
    return bins


def make_total_basis(totals: np.ndarray, s_max: int) -> np.ndarray:
    sn = (totals.astype(np.float64) / float(s_max)) * 2.0 - 1.0
    return np.stack([np.ones_like(sn), sn, sn**2, sn**3], axis=1).astype(np.float32)


def ensemble_log_prob(seed_lps: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    m = np.max(seed_lps, axis=0)
    ens = m + np.log(np.mean(np.exp(seed_lps - m[None, :]), axis=0))
    return ens, np.mean(seed_lps, axis=0)


def paired_bootstrap(
    lp_new: np.ndarray,
    lp_ref: np.ndarray,
    mask: np.ndarray,
    n_boot: int = 2000,
    seed: int = 123,
) -> dict:
    diff = (lp_new - lp_ref)[mask]
    n = len(diff)
    if not n:
        return {
            "n_star": 0,
            **dict.fromkeys(
                ("diff", "ci95_lo", "ci95_hi", "se", "p_two"), float("nan")
            ),
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    est = float(diff.mean())
    lo, hi = float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
    p_two = float(2.0 * min(np.mean(means <= 0.0), np.mean(means >= 0.0)))
    return {
        "n_star": int(n),
        "diff": est,
        "ci95_lo": lo,
        "ci95_hi": hi,
        "se": float(means.std(ddof=1)),
        "p_two": min(1.0, p_two),
    }


def precompute_log_q0_obs(
    log_items: torch.Tensor, log_mix: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    chosen = (
        log_items[None]
        .expand(len(y), -1, -1, -1)
        .gather(-1, y[:, None, :, None].expand(-1, len(log_mix), -1, 1))
        .squeeze(-1)
        .sum(-1)
    )
    return torch.logsumexp(chosen + log_mix[None, :], dim=1)


def batched_observed_cond_log_prob(
    log_items: torch.Tensor,
    log_mix: torch.Tensor,
    ev: torch.Tensor,
    y: torch.Tensor,
    totals: torch.Tensor,
    log_q0_obs: torch.Tensor,
) -> torch.Tensor:
    B_c, N, J, _ = ev.shape
    weights = log_items[None, None, :, :, :] + ev[:, :, None, :, :]
    final = forward_tables(weights)[-1]
    log_z_all = safe_logsumexp(final + log_mix[None, None, :, None], dim=-2)
    log_z = log_z_all.gather(-1, totals[None, :, None].expand(B_c, N, 1)).squeeze(-1)
    energy = ev.gather(-1, y[None, :, :, None].expand(B_c, N, J, 1)).squeeze(-1).sum(-1)
    return log_q0_obs[None, :] + energy - log_z


def fit_single_prior(
    y_tr: np.ndarray, K: int, sm: float, device: torch.device, seed_base: int = 11
) -> Tuple[torch.Tensor, torch.Tensor]:
    J = y_tr.shape[1]
    s_max = 3 * J
    mask = (y_tr.sum(1) > 0) & (y_tr.sum(1) < s_max)
    y_t = torch.as_tensor(y_tr, dtype=torch.long)
    ev0 = torch.zeros((len(y_tr), J, 4), dtype=torch.float64)
    seeds = (
        (seed_base,)
        if K == 1
        else (seed_base, seed_base + 12, seed_base + 26, seed_base + 42)
    )
    best_pr, best_ll = None, -1e18
    for sd in seeds:
        pr = fit_control_prior(y_tr, components=K, smoothing=sm, seed=sd, epochs=110)
        ll = float(
            observed_log_prob(pr.log_items.double(), pr.log_mixture.double(), ev0, y_t)[
                mask
            ]
            .mean()
            .item()
        )
        if ll > best_ll:
            best_ll, best_pr = ll, pr
    return best_pr.log_items.to(
        device=device, dtype=torch.float32
    ), best_pr.log_mixture.to(device=device, dtype=torch.float32)


def select_prior_cfg_inner_cv(
    y_tr: np.ndarray, in_splits: List[Tuple[np.ndarray, np.ndarray]]
) -> Tuple[int, float, float]:
    J = y_tr.shape[1]
    s_max = 3 * J
    mask = (y_tr.sum(1) > 0) & (y_tr.sum(1) < s_max)
    best_sc, best_cfg = -1e18, (1, 0.5)
    for K in (1, 2, 4, 8):
        for sm in (0.25, 0.5, 1.0, 2.0):
            oof = np.zeros(len(y_tr), dtype=np.float64)
            for itr, iva in in_splits:
                seeds = (11, 23, 37) if K > 1 else (11,)
                y_va_t = torch.as_tensor(y_tr[iva], dtype=torch.long)
                ev0 = torch.zeros((len(iva), J, 4), dtype=torch.float64)
                lps = []
                for sd in seeds:
                    pr = fit_control_prior(
                        y_tr[itr], components=K, smoothing=sm, seed=sd, epochs=90
                    )
                    lps.append(
                        observed_log_prob(
                            pr.log_items.double(), pr.log_mixture.double(), ev0, y_va_t
                        ).numpy()
                    )
                oof[iva], _ = ensemble_log_prob(np.stack(lps, axis=0))
            sc = float(oof[mask].mean())
            if sc > best_sc:
                best_sc, best_cfg = sc, (K, sm)
    return best_cfg[0], best_cfg[1], best_sc


def eval_prior_lp(
    log_items: torch.Tensor, log_mix: torch.Tensor, y: np.ndarray
) -> np.ndarray:
    y_t = torch.as_tensor(y, dtype=torch.long, device=log_items.device)
    ev0 = torch.zeros(
        (len(y), y.shape[1], 4), dtype=log_items.dtype, device=log_items.device
    )
    with torch.inference_mode():
        return observed_log_prob(log_items, log_mix, ev0, y_t).cpu().numpy()


def standardize_and_project(
    X_tr: np.ndarray, X_ev: np.ndarray, pca_dim: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray]:
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-5)
    Z_tr = ((X_tr - mu) / sd).astype(np.float32)
    Z_ev = ((X_ev - mu) / sd).astype(np.float32)
    if pca_dim is not None:
        k = min(pca_dim, Z_tr.shape[0] - 1, Z_tr.shape[1])
        _, svals, Vt = np.linalg.svd(Z_tr, full_matrices=False)
        V = Vt[:k].T.astype(np.float32)
        return Z_tr @ V, Z_ev @ V
    if Z_tr.shape[0] < Z_tr.shape[1]:
        _, svals, Vt = np.linalg.svd(Z_tr, full_matrices=False)
        keep = svals > 1e-6 * svals[0]
        V = Vt[keep].T.astype(np.float32)
        return Z_tr @ V, Z_ev @ V
    return Z_tr, Z_ev


def fit_convex_linear_lbfgs(
    log_items: torch.Tensor,
    log_mix: torch.Tensor,
    Z_tr: Optional[torch.Tensor],
    Phi_tr: torch.Tensor,
    y_tr: torch.Tensor,
    A_mat: Optional[torch.Tensor],
    lam_x: float,
    lam_s: float = 1.0,
    M_tr: Optional[torch.Tensor] = None,
    lam_m: float = 10.0,
    max_iter: int = 80,
) -> Tuple[Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor]]:
    device = log_items.device
    J = log_items.shape[1]
    P = proj_matrix(J, device)
    cats = torch.arange(4, device=device, dtype=torch.float32)
    n = float(len(y_tr))
    ss = math.sqrt(1.0 + lam_s / n)
    sx = math.sqrt(1.0 + lam_x / n)
    sm = math.sqrt(1.0 + lam_m / n)

    W_s_r = nn.Parameter(torch.zeros((J, Phi_tr.shape[1]), device=device))
    params = [W_s_r]
    W_x_r = None
    if Z_tr is not None and A_mat is not None and A_mat.shape[1] > 0:
        W_x_r = nn.Parameter(
            torch.zeros((A_mat.shape[1], Z_tr.shape[1]), device=device)
        )
        params.append(W_x_r)
    W_m_r = None
    if M_tr is not None and M_tr.shape[1] > 0:
        W_m_r = nn.Parameter(torch.zeros((J, M_tr.shape[1]), device=device))
        params.append(W_m_r)
    opt = torch.optim.LBFGS(
        params,
        lr=1.0,
        max_iter=max_iter,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-7,
        tolerance_change=1e-10,
    )

    def closure():
        opt.zero_grad()
        W_s = W_s_r / ss
        b = (Phi_tr @ W_s.T) @ P.T
        reg = 0.5 * lam_s * (W_s.square().sum() / n)
        if W_x_r is not None:
            W_x = W_x_r / sx
            b = b + ((Z_tr @ W_x.T) @ A_mat.T)
            reg = reg + 0.5 * lam_x * (W_x.square().sum() / n)
        if W_m_r is not None:
            W_m = W_m_r / sm
            b = b + ((M_tr @ W_m.T) @ P.T)
            reg = reg + 0.5 * lam_m * (W_m.square().sum() / n)
        loss = (
            -observed_log_prob(log_items, log_mix, b[..., None] * cats, y_tr).mean()
            + reg
        )
        loss.backward()
        return loss

    opt.step(closure)
    return (
        (W_x_r.detach() / sx) if W_x_r is not None else None,
        W_s_r.detach() / ss,
        (W_m_r.detach() / sm) if W_m_r is not None else None,
    )


@torch.inference_mode()
def predict_linear_lbfgs_lp(
    log_items: torch.Tensor,
    log_mix: torch.Tensor,
    Z_ev: Optional[torch.Tensor],
    Phi_ev: torch.Tensor,
    y_ev: torch.Tensor,
    A_mat: Optional[torch.Tensor],
    W_x: Optional[torch.Tensor],
    W_s: torch.Tensor,
    M_ev: Optional[torch.Tensor] = None,
    W_m: Optional[torch.Tensor] = None,
    return_ev: bool = False,
):
    device = log_items.device
    J = log_items.shape[1]
    P = proj_matrix(J, device)
    cats = torch.arange(4, device=device, dtype=torch.float32)
    b = (Phi_ev @ W_s.T) @ P.T
    if Z_ev is not None and A_mat is not None and W_x is not None:
        b = b + ((Z_ev @ W_x.T) @ A_mat.T)
    if M_ev is not None and W_m is not None:
        b = b + ((M_ev @ W_m.T) @ P.T)
    ev = b[..., None] * cats
    lp = observed_log_prob(log_items, log_mix, ev, y_ev).cpu().numpy()
    return (lp, ev) if return_ev else lp


def fit_batched_linear_tilt(
    log_items: torch.Tensor,
    log_mix: torch.Tensor,
    Z_tr: torch.Tensor,
    Phi_tr: torch.Tensor,
    y_tr: torch.Tensor,
    A_batch: torch.Tensor,
    lam_x_vec: torch.Tensor,
    lam_s: float = 1.0,
    steps: int = 100,
    chunk_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor]:
    device = log_items.device
    B_all, J, k_max = A_batch.shape
    N, d_x = Z_tr.shape
    d_s = Phi_tr.shape[1]
    P = proj_matrix(J, device)
    cats = torch.arange(4, device=device, dtype=torch.float32)
    totals = y_tr.sum(-1)
    log_q0 = precompute_log_q0_obs(log_items, log_mix, y_tr)
    K = log_items.shape[0]
    eff_chunk = max(8, min(chunk_size, int(260_000_000 // max(1, N * K * J * 4 * 12))))

    Wx_out, Ws_out = [], []
    for st in range(0, B_all, eff_chunk):
        en = min(B_all, st + eff_chunk)
        bc = en - st
        A_c, lx_c = A_batch[st:en], lam_x_vec[st:en]
        # Adam step size is +-lr in raw space, while |W*| ~ 1/(1 + lam/N);
        # setting s_c = 1 + lam/N keeps |W_raw*| = O(1e-2) across ALL lam in [1, 1e6]!
        s_c = 1.0 + lx_c / float(N)  # (bc,)
        s_s = 1.0 + lam_s / float(N)
        Wx_raw = nn.Parameter(torch.zeros((bc, k_max, d_x), device=device))
        Ws_raw = nn.Parameter(torch.zeros((bc, J, d_s), device=device))
        opt = torch.optim.Adam([Wx_raw, Ws_raw], lr=0.06)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=steps, eta_min=1e-4
        )
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            Wx = Wx_raw / s_c[:, None, None]
            Ws = Ws_raw / s_s
            u = torch.einsum("nd,bkd->bnk", Z_tr, Wx)
            b_x = torch.einsum("bnk,bjk->bnj", u, A_c)
            b_s = torch.einsum("nd,bjd->bnj", Phi_tr, Ws) @ P.T
            ev = (b_x + b_s)[..., None] * cats
            lp = batched_observed_cond_log_prob(
                log_items, log_mix, ev, y_tr, totals, log_q0
            )
            nll = -lp.mean(dim=1)
            reg = 0.5 * lx_c * (
                Wx.square().sum(dim=(1, 2)) / float(N)
            ) + 0.5 * lam_s * (Ws.square().sum(dim=(1, 2)) / float(N))
            (nll + reg).sum().backward()
            opt.step()
            sched.step()
        Wx_out.append((Wx_raw / s_c[:, None, None]).detach())
        Ws_out.append((Ws_raw / s_s).detach())
    return torch.cat(Wx_out, dim=0), torch.cat(Ws_out, dim=0)


@torch.inference_mode()
def predict_batched_linear_tilt_lp(
    log_items: torch.Tensor,
    log_mix: torch.Tensor,
    Z_ev: torch.Tensor,
    Phi_ev: torch.Tensor,
    y_ev: torch.Tensor,
    A_batch: torch.Tensor,
    Wx: torch.Tensor,
    Ws: torch.Tensor,
    chunk_size: int = 128,
) -> np.ndarray:
    device = log_items.device
    B_all, J, _ = A_batch.shape
    N = len(y_ev)
    P = proj_matrix(J, device)
    cats = torch.arange(4, device=device, dtype=torch.float32)
    totals = y_ev.sum(-1)
    log_q0 = precompute_log_q0_obs(log_items, log_mix, y_ev)
    K = log_items.shape[0]
    eff_chunk = max(8, min(chunk_size, int(260_000_000 // max(1, N * K * J * 4 * 8))))
    out = []
    for st in range(0, B_all, eff_chunk):
        en = min(B_all, st + eff_chunk)
        u = torch.einsum("nd,bkd->bnk", Z_ev, Wx[st:en])
        b_x = torch.einsum("bnk,bjk->bnj", u, A_batch[st:en])
        b_s = torch.einsum("nd,bjd->bnj", Phi_ev, Ws[st:en]) @ P.T
        ev = (b_x + b_s)[..., None] * cats
        out.append(
            batched_observed_cond_log_prob(log_items, log_mix, ev, y_ev, totals, log_q0)
            .cpu()
            .numpy()
        )
    return np.concatenate(out, axis=0)


def build_cohort_cv_cache(
    y_dev: np.ndarray,
    gender_dev: np.ndarray,
    device: torch.device,
    n_outer: int = 5,
    n_inner: int = 4,
    outer_seed: int = 42,
) -> dict:
    """Construct nested splits and fit the questionnaire priors."""
    N, J = y_dev.shape
    s_max = 3 * J
    mask_dev = (y_dev.sum(1) > 0) & (y_dev.sum(1) < s_max)
    phi_dev = make_total_basis(y_dev.sum(1), s_max)
    outer_splits = list(
        StratifiedKFold(n_splits=n_outer, shuffle=True, random_state=outer_seed).split(
            np.zeros(N), severity_strata(y_dev)
        )
    )

    folds = []
    for f_idx, (tr_idx, va_idx) in enumerate(outer_splits):
        y_tr = y_dev[tr_idx]
        m_tr_nz = (y_tr.sum(1) > 0) & (y_tr.sum(1) < s_max)
        nz_tr_local = np.where(m_tr_nz)[0]

        # Select (K*, sm*) using inner CV on ALL y_tr (stratified)
        st_all = severity_strata(y_tr)
        _, c_all = np.unique(st_all, return_counts=True)
        if c_all.min() < n_inner:
            st_all = (y_tr.sum(1) >= np.median(y_tr.sum(1))).astype(int)
        in_splits_all = list(
            StratifiedKFold(
                n_splits=n_inner, shuffle=True, random_state=100 + f_idx
            ).split(np.zeros(len(y_tr)), st_all)
        )
        K_star, sm_star, prior_icv = select_prior_cfg_inner_cv(y_tr, in_splits_all)

        # Outer prior: strictly fitted on y_tr
        li_out, lm_out = fit_single_prior(
            y_tr, K_star, sm_star, device, seed_base=11 + f_idx
        )

        # Refit the prior on each inner training partition, including boundary rows.
        in_folds = []
        for ii, (itr_all, iva_all) in enumerate(in_splits_all):
            li_in, lm_in = fit_single_prior(
                y_tr[itr_all], K_star, sm_star, device, seed_base=31 + 10 * f_idx + ii
            )
            itr_nz = itr_all[
                (y_tr[itr_all].sum(1) > 0) & (y_tr[itr_all].sum(1) < s_max)
            ]
            iva_nz = iva_all[
                (y_tr[iva_all].sum(1) > 0) & (y_tr[iva_all].sum(1) < s_max)
            ]
            # Also map iva_nz back to indices within nz_tr_local (0..len(nz_tr_local)-1)
            local_map = {int(orig): pos for pos, orig in enumerate(nz_tr_local)}
            iva_nz_pos = np.array([local_map[int(o)] for o in iva_nz], dtype=np.int64)
            in_folds.append(
                {
                    "itr_all": itr_all,
                    "iva_all": iva_all,
                    "itr_nz": itr_nz,
                    "iva_nz": iva_nz,
                    "iva_nz_pos": iva_nz_pos,
                    "li": li_in,
                    "lm": lm_in,
                }
            )

        folds.append(
            {
                "fold": f_idx,
                "tr_idx": tr_idx,
                "va_idx": va_idx,
                "nz_tr_local": nz_tr_local,
                "K": K_star,
                "sm": sm_star,
                "prior_icv": prior_icv,
                "li_out": li_out,
                "lm_out": lm_out,
                "in_folds": in_folds,
            }
        )
    return {"folds": folds, "mask_dev": mask_dev, "phi_dev": phi_dev}


def load_edaic_intervals_and_text(
    rec_id: str,
) -> Tuple[List[Tuple[float, float]], List[str], str]:
    """Return timestamps, an empty compatibility list and the timing source."""
    p_dir = DATA_DIR / "E-DAIC" / f"{rec_id}_P"
    up_csv = p_dir / f"{rec_id}_TRANSCRIPT.csv"
    mx_csv = p_dir / f"{rec_id}_Transcript.csv"
    intervals, utts = [], []
    if up_csv.exists():
        with up_csv.open("r", encoding="utf-8", errors="ignore") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                if str(row.get("speaker", "")).strip().lower() == "participant":
                    try:
                        s, e = float(row["start_time"]), float(row["stop_time"])
                        if e > s:
                            intervals.append((s, e))
                    except (KeyError, ValueError, TypeError):
                        pass
        return intervals, utts, "diarized_participant"
    if mx_csv.exists():
        with mx_csv.open("r", encoding="utf-8", errors="ignore") as fh:
            for row in csv.DictReader(fh):
                try:
                    s, e = float(row["Start_Time"]), float(row["End_Time"])
                    if e > s:
                        intervals.append((s, e))
                except (KeyError, ValueError, TypeError):
                    pass
        return intervals, utts, "asr_unlabelled"
    return [], [], "missing"


def load_egemaps_aligned(npz_name: str, recs: List[dict]) -> np.ndarray:
    with np.load(CACHE_DIR / npz_name, allow_pickle=False) as z:
        features, ids = z["features"], z["sids"]
    if len(ids) != len(features) or len(set(ids)) != len(ids):
        raise ValueError("Require a unique local key for each eGeMAPS row")
    lookup = {str(s): x for s, x in zip(ids, features)}
    rows = []
    for r in recs:
        sid = str(r["subject_id"])
        rec_id = str(r.get("source_record_id") or sid.split(":")[-1])
        v = lookup.get(sid)
        if v is None:
            v = lookup.get(rec_id)
        if v is None:
            v = lookup.get(sid.replace(":", "_"))
        if v is None:
            raise KeyError("Missing eGeMAPS row")
        rows.append(
            np.nan_to_num(v.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        )
    return np.stack(rows)
