"""Total calibration, expected item tables and the recorded-sex analysis."""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import profile_fit
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F

from sense.models.exact_sum_dp import conditional_marginals




def _to_f32(arr: Optional[np.ndarray], device: torch.device) -> Optional[torch.Tensor]:
    if arr is None:
        return None
    return torch.as_tensor(arr, dtype=torch.float32, device=device)


def _to_long(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(arr, dtype=torch.long, device=device)


def _safe_auc(y_bin: np.ndarray, score: np.ndarray) -> float:
    if len(np.unique(y_bin)) < 2:
        return float("nan")
    try:
        return float(roc_auc_score(y_bin, score))
    except Exception:
        return float("nan")


def _gpu_svd_ridge_multi(
    Z_tr: np.ndarray,
    Y_tr: np.ndarray,
    Z_ev: np.ndarray,
    alphas: Sequence[float],
    device: torch.device,
) -> np.ndarray:
    """Multi-target ridge predictions from a shared economy SVD.
    Y_tr: [N, M] -> returns predictions [len(alphas), N_ev, M].
    """
    Ztr = torch.as_tensor(Z_tr, dtype=torch.float64, device=device)
    Zev = torch.as_tensor(Z_ev, dtype=torch.float64, device=device)
    Ytr = torch.as_tensor(Y_tr, dtype=torch.float64, device=device)
    if Ytr.ndim == 1:
        Ytr = Ytr[:, None]
    z_mu = Ztr.mean(dim=0, keepdim=True)
    y_mu = Ytr.mean(dim=0, keepdim=True)
    Zc = Ztr - z_mu
    Yc = Ytr - y_mu
    Zev_c = Zev - z_mu
    U, s, Vh = torch.linalg.svd(Zc, full_matrices=False)
    UtY = U.T @ Yc  # [r, M]
    ZV = Zev_c @ Vh.T  # [N_ev, r]
    preds = []
    s2 = s * s
    for a in alphas:
        filt = s / (s2 + float(a))
        pr = (ZV * filt[None, :]) @ UtY + y_mu
        preds.append(pr)
    return torch.stack(preds, dim=0).cpu().numpy()  # [A, N_ev, M]


def _prior_item_tables(
    log_items: torch.Tensor, log_mix: torch.Tensor
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    _, J, _ = log_items.shape
    ev_zero = torch.zeros((1, J, 4), dtype=log_items.dtype, device=log_items.device)
    marg, _ = conditional_marginals(log_items, log_mix, ev_zero)
    cp = marg[0].detach().cpu().numpy()
    cmean = (cp * np.arange(4, dtype=np.float64)[None, None, :]).sum(axis=-1)
    cge2 = cp[..., 2] + cp[..., 3]
    return cp, cmean, cge2


def _fit_empirical_total_prior(
    s_tr: np.ndarray, s_max: int, alpha: float = 0.5
) -> np.ndarray:
    cnt = np.bincount(s_tr.astype(int), minlength=s_max + 1).astype(np.float64)
    return (cnt + alpha) / (cnt.sum() + alpha * (s_max + 1))


def _calibrate_discrete_total_probs(
    s_pred_tr: np.ndarray,
    s_true_tr: np.ndarray,
    s_pred_ev: np.ndarray,
    s_max: int,
    in_splits: List[Tuple[np.ndarray, np.ndarray]],
    prior_emp_tr: np.ndarray,
) -> Tuple[np.ndarray, dict]:
    """Strictly nested exponential-family tilt over empirical prior p_A(S):
    log p_B(S=s | x) = log p_A(s) + w0 * z(x) * s_norm + w1 * z(x) * I(s=0) - log Z(x)
    """
    mu = float(np.mean(s_pred_tr))
    sd = float(np.std(s_pred_tr)) + 1e-6
    z_tr = (s_pred_tr - mu) / sd
    z_ev = (s_pred_ev - mu) / sd
    log_pa = np.log(np.clip(prior_emp_tr, 1e-8, 1.0))
    s_grid = np.arange(s_max + 1, dtype=np.float64)
    s_norm = (s_grid - s_grid.mean()) / (s_grid.std() + 1e-6)
    is_zero = (s_grid == 0).astype(np.float64)

    def _fit_tilt(
        z_sub: np.ndarray, y_sub: np.ndarray, log_pa_sub: np.ndarray, l2: float
    ) -> np.ndarray:
        w = torch.zeros(2, dtype=torch.float64, requires_grad=True)
        zt, yt = (
            torch.as_tensor(z_sub, dtype=torch.float64),
            torch.as_tensor(y_sub, dtype=torch.long),
        )
        lpa = torch.as_tensor(log_pa_sub, dtype=torch.float64)
        sn, iz = (
            torch.as_tensor(s_norm, dtype=torch.float64),
            torch.as_tensor(is_zero, dtype=torch.float64),
        )
        opt = torch.optim.LBFGS([w], lr=1.0, max_iter=35, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            logits = (
                lpa[None, :]
                + w[0] * zt[:, None] * sn[None, :]
                + w[1] * zt[:, None] * iz[None, :]
            )
            loss = F.cross_entropy(logits, yt) + 0.5 * l2 * (w**2).sum() / float(
                len(yt)
            )
            loss.backward()
            return loss

        opt.step(closure)
        return w.detach().numpy()

    def _predict_probs(
        z_sub: np.ndarray, log_pa_sub: np.ndarray, w: np.ndarray
    ) -> np.ndarray:
        logits = (
            log_pa_sub[None, :]
            + w[0] * z_sub[:, None] * s_norm[None, :]
            + w[1] * z_sub[:, None] * is_zero[None, :]
        )
        logits = logits - logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        return p / p.sum(axis=1, keepdims=True)

    l2_grid = [0.01, 0.1, 1.0, 5.0, 25.0, 100.0, 1000.0]
    best_l2, best_ll = l2_grid[0], -1e18
    for l2 in l2_grid:
        oof_ll = []
        for itr, iva in in_splits:
            lpa_in = np.log(
                np.clip(
                    _fit_empirical_total_prior(s_true_tr[itr], s_max, 0.5), 1e-8, 1.0
                )
            )
            w_in = _fit_tilt(z_tr[itr], s_true_tr[itr], lpa_in, l2)
            p_va = _predict_probs(z_tr[iva], lpa_in, w_in)
            oof_ll.append(
                np.log(
                    np.clip(
                        p_va[np.arange(len(iva)), s_true_tr[iva].astype(int)],
                        1e-12,
                        1.0,
                    )
                )
            )
        sc = float(np.concatenate(oof_ll).mean())
        if sc > best_ll:
            best_ll, best_l2 = sc, l2

    w_out = _fit_tilt(z_tr, s_true_tr, log_pa, best_l2)
    return _predict_probs(z_ev, log_pa, w_out), {
        "best_l2": float(best_l2),
        "w": [float(v) for v in w_out],
    }


def run_exp5_demographic_audit(
    cohort_name: str,
    encoders: Dict[str, np.ndarray],
    y_dev: np.ndarray,
    gender_dev: np.ndarray,
    cv_cache: dict,
    item_names: Sequence[str],
    device: torch.device,
) -> dict:
    t0 = time.monotonic()
    N, J = y_dev.shape
    s_dev = y_dev.sum(1)
    mask_nd = cv_cache["mask_dev"]
    phi_dev = cv_cache["phi_dev"]
    P_gpu = profile_fit.proj_matrix(J, device)
    valid_sex = (gender_dev == 0) | (gender_dev == 1)
    mask_nd_sex = mask_nd & valid_sex

    # Fixed-Total Sex Difference per Symptom
    idx_ns = np.where(mask_nd_sex)[0]
    y_ns = y_dev[idx_ns].astype(np.float64)
    g_ns = (gender_dev[idx_ns] == 1).astype(np.float64)
    s_ns = s_dev[idx_ns]
    uniq_s = np.unique(s_ns)
    D_mat = np.zeros((len(idx_ns), 1 + len(uniq_s)), dtype=np.float64)
    D_mat[:, 0] = g_ns
    for ui, sv in enumerate(uniq_s):
        D_mat[:, 1 + ui] = (s_ns == sv).astype(np.float64)
    XtX_inv = np.linalg.pinv(D_mat.T @ D_mat)
    dof = max(1, len(idx_ns) - D_mat.shape[1])

    rng_s = np.random.default_rng(777)
    s_locs = [np.where(s_ns == sv)[0] for sv in uniq_s]
    n_p = 2000
    g_til = g_ns.copy()
    for loc in s_locs:
        g_til[loc] -= g_til[loc].mean()
    denom = float(np.sum(g_til**2)) + 1e-12
    perm_gtils = []
    for _ in range(n_p):
        gp = g_ns.copy()
        for loc in s_locs:
            if len(loc) > 1:
                gp[loc] = rng_s.permutation(gp[loc])
            gp[loc] -= gp[loc].mean()
        perm_gtils.append(gp)

    sex_item_shifts = []
    for j in range(J):
        beta = XtX_inv @ (D_mat.T @ y_ns[:, j])
        resid = y_ns[:, j] - D_mat @ beta
        se_g = math.sqrt(
            max(float(np.sum(resid**2) / dof) * float(XtX_inv[0, 0]), 1e-12)
        )
        diff_g = float(beta[0])
        y_til = y_ns[:, j].copy()
        for loc in s_locs:
            y_til[loc] -= y_til[loc].mean()
        null_betas = np.array([float(np.dot(gpt, y_til) / denom) for gpt in perm_gtils])
        sex_item_shifts.append(
            {
                "item": item_names[j],
                "female_minus_male_at_fixed_S": diff_g,
                "se": se_g,
                "ci95_lo": diff_g - 1.96 * se_g,
                "ci95_hi": diff_g + 1.96 * se_g,
                "p_perm_two": float(
                    (1 + np.sum(np.abs(null_betas) >= abs(diff_g))) / (n_p + 1)
                ),
            }
        )

    lam_grid_s = [0.2, 1.0, 5.0, 25.0, 100.0, 400.0]
    lam_grid_sex = [0.5, 2.0, 10.0, 50.0, 250.0, 1200.0]
    lam_grid_x = [2.0, 10.0, 50.0, 250.0, 1200.0, 6000.0, 30000.0, 150000.0, 750000.0]
    A_x_b = P_gpu[None, :, :].expand(len(lam_grid_x), -1, -1).contiguous()
    l_x_t = torch.as_tensor(lam_grid_x, dtype=torch.float32, device=device)

    sex_feat = (gender_dev == 1).astype(np.float32)[:, None]
    lp_step1_qS = np.zeros(N, dtype=np.float64)
    lp_step2_qSZ = np.zeros(N, dtype=np.float64)
    best_ls_folds, best_lsex_folds = [], []

    for fd in cv_cache["folds"]:
        tr_idx, va_idx = fd["tr_idx"], fd["va_idx"]
        y_tr, y_va = y_dev[tr_idx], y_dev[va_idx]
        phi_tr, phi_va = phi_dev[tr_idx], phi_dev[va_idx]
        sf_tr, sf_va = sex_feat[tr_idx], sex_feat[va_idx]
        li_out, lm_out = fd["li_out"], fd["lm_out"]
        nz_tr = fd["nz_tr_local"]

        best_ls, bsc = lam_grid_s[0], -1e18
        for ls in lam_grid_s:
            scs = []
            for inf in fd["in_folds"]:
                _, Ws, _ = profile_fit.fit_convex_linear_lbfgs(
                    inf["li"],
                    inf["lm"],
                    None,
                    _to_f32(phi_tr[inf["itr_nz"]], device),
                    _to_long(y_tr[inf["itr_nz"]], device),
                    None,
                    1e6,
                    ls,
                    max_iter=55,
                )
                scs.append(
                    profile_fit.predict_linear_lbfgs_lp(
                        inf["li"],
                        inf["lm"],
                        None,
                        _to_f32(phi_tr[inf["iva_nz"]], device),
                        _to_long(y_tr[inf["iva_nz"]], device),
                        None,
                        None,
                        Ws,
                    )
                )
            if float(np.concatenate(scs).mean()) > bsc:
                bsc, best_ls = float(np.concatenate(scs).mean()), ls
        best_ls_folds.append(best_ls)

        _, Ws1, _ = profile_fit.fit_convex_linear_lbfgs(
            li_out,
            lm_out,
            None,
            _to_f32(phi_tr[nz_tr], device),
            _to_long(y_tr[nz_tr], device),
            None,
            1e6,
            best_ls,
            max_iter=70,
        )
        lp_step1_qS[va_idx] = profile_fit.predict_linear_lbfgs_lp(
            li_out,
            lm_out,
            None,
            _to_f32(phi_va, device),
            _to_long(y_va, device),
            None,
            None,
            Ws1,
        )

        best_lsex, bsc2 = lam_grid_sex[0], -1e18
        for lm_v in lam_grid_sex:
            scs = []
            for inf in fd["in_folds"]:
                Sitr, Siva = profile_fit.standardize_and_project(
                    sf_tr[inf["itr_nz"]], sf_tr[inf["iva_nz"]], pca_dim=None
                )
                _, Ws, Wm = profile_fit.fit_convex_linear_lbfgs(
                    inf["li"],
                    inf["lm"],
                    None,
                    _to_f32(phi_tr[inf["itr_nz"]], device),
                    _to_long(y_tr[inf["itr_nz"]], device),
                    None,
                    1e6,
                    best_ls,
                    M_tr=_to_f32(Sitr, device),
                    lam_m=lm_v,
                    max_iter=55,
                )
                scs.append(
                    profile_fit.predict_linear_lbfgs_lp(
                        inf["li"],
                        inf["lm"],
                        None,
                        _to_f32(phi_tr[inf["iva_nz"]], device),
                        _to_long(y_tr[inf["iva_nz"]], device),
                        None,
                        None,
                        Ws,
                        M_ev=_to_f32(Siva, device),
                        W_m=Wm,
                    )
                )
            if float(np.concatenate(scs).mean()) > bsc2:
                bsc2, best_lsex = float(np.concatenate(scs).mean()), lm_v
        best_lsex_folds.append(best_lsex)

        Zstr, Zsva = profile_fit.standardize_and_project(sf_tr, sf_va, pca_dim=None)
        _, Ws2, Wm2 = profile_fit.fit_convex_linear_lbfgs(
            li_out,
            lm_out,
            None,
            _to_f32(phi_tr[nz_tr], device),
            _to_long(y_tr[nz_tr], device),
            None,
            1e6,
            best_ls,
            M_tr=_to_f32(Zstr[nz_tr], device),
            lam_m=best_lsex,
            max_iter=75,
        )
        lp_step2_qSZ[va_idx] = profile_fit.predict_linear_lbfgs_lp(
            li_out,
            lm_out,
            None,
            _to_f32(phi_va, device),
            _to_long(y_va, device),
            None,
            None,
            Ws2,
            M_ev=_to_f32(Zsva, device),
            W_m=Wm2,
        )

    delta_Z = profile_fit.paired_bootstrap(lp_step2_qSZ, lp_step1_qS, mask_nd_sex)

    enc_results = {}
    for enc_name, X_enc in encoders.items():
        oof_sex_prob = np.full(N, np.nan, dtype=np.float64)
        for fd in cv_cache["folds"]:
            tr_v = fd["tr_idx"][valid_sex[fd["tr_idx"]]]
            va_v = fd["va_idx"][valid_sex[fd["va_idx"]]]
            Ztr, Zva = profile_fit.standardize_and_project(
                X_enc[tr_v], X_enc[va_v], pca_dim=None
            )
            clf = LogisticRegression(C=0.1, max_iter=400).fit(
                Ztr, (gender_dev[tr_v] == 1).astype(int)
            )
            oof_sex_prob[va_v] = clf.predict_proba(Zva)[:, 1]
        v2s_auc = _safe_auc(
            (gender_dev[valid_sex] == 1).astype(int), oof_sex_prob[valid_sex]
        )
        v2s_acc = float(
            np.mean((oof_sex_prob[valid_sex] >= 0.5) == (gender_dev[valid_sex] == 1))
        )

        lp_qSX, lp_qSZX = np.zeros(N, dtype=np.float64), np.zeros(N, dtype=np.float64)
        perm_all_r, perm_all_s, perm_all_c = (
            np.zeros(N),
            np.zeros(N),
            np.zeros(N, dtype=bool),
        )
        perm_sex_r, perm_sex_s, perm_sex_c = (
            np.zeros(N),
            np.zeros(N),
            np.zeros(N, dtype=bool),
        )
        perm_szx_r, perm_szx_s, perm_szx_c = (
            np.zeros(N),
            np.zeros(N),
            np.zeros(N, dtype=bool),
        )

        for f_i, fd in enumerate(cv_cache["folds"]):
            tr_idx, va_idx = fd["tr_idx"], fd["va_idx"]
            X_tr, X_va = X_enc[tr_idx], X_enc[va_idx]
            y_tr, y_va = y_dev[tr_idx], y_dev[va_idx]
            phi_tr, phi_va = phi_dev[tr_idx], phi_dev[va_idx]
            sf_tr, sf_va = sex_feat[tr_idx], sex_feat[va_idx]
            g_va = gender_dev[va_idx]
            li_out, lm_out = fd["li_out"], fd["lm_out"]
            nz_tr = fd["nz_tr_local"]
            best_ls, best_lsex = best_ls_folds[f_i], best_lsex_folds[f_i]
            Phi_tr_nz_t, y_tr_nz_t = (
                _to_f32(phi_tr[nz_tr], device),
                _to_long(y_tr[nz_tr], device),
            )
            Phi_va_t, y_va_t = _to_f32(phi_va, device), _to_long(y_va, device)

            # Fast batched inner CV for q(Y|S,X)
            oof_in_x = np.zeros((len(lam_grid_x), len(nz_tr)), dtype=np.float64)
            oof_in_zx = np.zeros((len(lam_grid_x), len(nz_tr)), dtype=np.float64)
            for inf in fd["in_folds"]:
                Zitr, Ziva = profile_fit.standardize_and_project(
                    X_tr[inf["itr_nz"]], X_tr[inf["iva_nz"]], pca_dim=None
                )
                Sitr, Siva = profile_fit.standardize_and_project(
                    sf_tr[inf["itr_nz"]], sf_tr[inf["iva_nz"]], pca_dim=None
                )
                Zitr_t, Ziva_t = _to_f32(Zitr, device), _to_f32(Ziva, device)
                Pitr_t, Piva_t = (
                    _to_f32(phi_tr[inf["itr_nz"]], device),
                    _to_f32(phi_tr[inf["iva_nz"]], device),
                )
                Yitr_t, Yiva_t = (
                    _to_long(y_tr[inf["itr_nz"]], device),
                    _to_long(y_tr[inf["iva_nz"]], device),
                )
                pos = inf["iva_nz_pos"]
                Wxb, Wsb = profile_fit.fit_batched_linear_tilt(
                    inf["li"],
                    inf["lm"],
                    Zitr_t,
                    Pitr_t,
                    Yitr_t,
                    A_x_b,
                    l_x_t,
                    lam_s=best_ls,
                    steps=55,
                )
                oof_in_x[:, pos] = profile_fit.predict_batched_linear_tilt_lp(
                    inf["li"], inf["lm"], Ziva_t, Piva_t, Yiva_t, A_x_b, Wxb, Wsb
                )
                # For q(Y|S,Z,X), append standardized sex to Phi block for fast batched inner tuning!
                Ps_itr_t = torch.cat([Pitr_t, _to_f32(Sitr, device)], dim=1)
                Ps_iva_t = torch.cat([Piva_t, _to_f32(Siva, device)], dim=1)
                Wxbz, Wsbz = profile_fit.fit_batched_linear_tilt(
                    inf["li"],
                    inf["lm"],
                    Zitr_t,
                    Ps_itr_t,
                    Yitr_t,
                    A_x_b,
                    l_x_t,
                    lam_s=best_ls,
                    steps=55,
                )
                oof_in_zx[:, pos] = profile_fit.predict_batched_linear_tilt_lp(
                    inf["li"], inf["lm"], Ziva_t, Ps_iva_t, Yiva_t, A_x_b, Wxbz, Wsbz
                )

            best_lx = lam_grid_x[int(np.argmax(oof_in_x.mean(axis=1)))]
            best_lzx = lam_grid_x[int(np.argmax(oof_in_zx.mean(axis=1)))]

            Ztr, Zva = profile_fit.standardize_and_project(X_tr, X_va, pca_dim=None)
            Ztr_nz_t, Zva_t = _to_f32(Ztr[nz_tr], device), _to_f32(Zva, device)
            Wx_x, Ws_x, _ = profile_fit.fit_convex_linear_lbfgs(
                li_out,
                lm_out,
                Ztr_nz_t,
                Phi_tr_nz_t,
                y_tr_nz_t,
                P_gpu,
                best_lx,
                best_ls,
                max_iter=75,
            )
            lp_va_x = profile_fit.predict_linear_lbfgs_lp(
                li_out, lm_out, Zva_t, Phi_va_t, y_va_t, P_gpu, Wx_x, Ws_x
            )
            lp_qSX[va_idx] = lp_va_x

            Zstr, Zsva = profile_fit.standardize_and_project(sf_tr, sf_va, pca_dim=None)
            Zsva_t = _to_f32(Zsva, device)
            Wx_zx, Ws_zx, Wm_zx = profile_fit.fit_convex_linear_lbfgs(
                li_out,
                lm_out,
                Ztr_nz_t,
                Phi_tr_nz_t,
                y_tr_nz_t,
                P_gpu,
                best_lzx,
                best_ls,
                M_tr=_to_f32(Zstr[nz_tr], device),
                lam_m=best_lsex,
                max_iter=75,
            )
            lp_va_zx = profile_fit.predict_linear_lbfgs_lp(
                li_out,
                lm_out,
                Zva_t,
                Phi_va_t,
                y_va_t,
                P_gpu,
                Wx_zx,
                Ws_zx,
                M_ev=Zsva_t,
                W_m=Wm_zx,
            )
            lp_qSZX[va_idx] = lp_va_zx

            s_va = y_va.sum(1)
            rng_pa = np.random.default_rng(1000 + f_i)

            def _run_perm(extra_g, eval_fn, real_lp):
                cov_loc = np.zeros(len(va_idx), dtype=bool)
                strata_locs = []
                for sv in np.unique(s_va):
                    if sv <= 0 or sv >= 3 * J:
                        continue
                    locs = (
                        [np.where(s_va == sv)[0]]
                        if extra_g is None
                        else [
                            np.where((s_va == sv) & (extra_g == gv))[0]
                            for gv in np.unique(extra_g)
                        ]
                    )
                    for loc in locs:
                        if len(loc) >= 2:
                            cov_loc[loc] = True
                            strata_locs.append(loc)
                shufs = []
                for _ in range(20):
                    p_idx = np.arange(len(va_idx))
                    for loc in strata_locs:
                        pl = rng_pa.permutation(loc)
                        for ii_p in range(len(loc)):
                            if pl[ii_p] == loc[ii_p]:
                                sw = (ii_p + 1) % len(loc)
                                pl[ii_p], pl[sw] = pl[sw], pl[ii_p]
                        p_idx[loc] = pl
                    shufs.append(eval_fn(p_idx))
                return real_lp, np.mean(shufs, axis=0), cov_loc

            perm_all_r[va_idx], perm_all_s[va_idx], perm_all_c[va_idx] = _run_perm(
                None,
                lambda pi: profile_fit.predict_linear_lbfgs_lp(
                    li_out, lm_out, Zva_t[pi], Phi_va_t, y_va_t, P_gpu, Wx_x, Ws_x
                ),
                lp_va_x,
            )
            perm_sex_r[va_idx], perm_sex_s[va_idx], perm_sex_c[va_idx] = _run_perm(
                g_va,
                lambda pi: profile_fit.predict_linear_lbfgs_lp(
                    li_out, lm_out, Zva_t[pi], Phi_va_t, y_va_t, P_gpu, Wx_x, Ws_x
                ),
                lp_va_x,
            )
            perm_szx_r[va_idx], perm_szx_s[va_idx], perm_szx_c[va_idx] = _run_perm(
                g_va,
                lambda pi: profile_fit.predict_linear_lbfgs_lp(
                    li_out,
                    lm_out,
                    Zva_t[pi],
                    Phi_va_t,
                    y_va_t,
                    P_gpu,
                    Wx_zx,
                    Ws_zx,
                    M_ev=Zsva_t,
                    W_m=Wm_zx,
                ),
                lp_va_zx,
            )

        enc_results[enc_name] = {
            "voice_to_sex_auroc": float(v2s_auc),
            "voice_to_sex_acc": float(v2s_acc),
            "step1_qS": float(lp_step1_qS[mask_nd_sex].mean()),
            "step2_qSZ": float(lp_step2_qSZ[mask_nd_sex].mean()),
            "step3_qSX_no_sex": float(lp_qSX[mask_nd_sex].mean()),
            "step3_qSZX_with_sex": float(lp_qSZX[mask_nd_sex].mean()),
            "delta_Z_given_S": delta_Z,
            "delta_X_given_S": profile_fit.paired_bootstrap(lp_qSX, lp_step1_qS, mask_nd_sex),
            "delta_X_given_SZ": profile_fit.paired_bootstrap(
                lp_qSZX, lp_step2_qSZ, mask_nd_sex
            ),
            "perm_same_total_qSX": profile_fit.paired_bootstrap(
                perm_all_r, perm_all_s, perm_all_c & valid_sex
            ),
            "perm_sex_matched_qSX": profile_fit.paired_bootstrap(
                perm_sex_r, perm_sex_s, perm_sex_c & valid_sex
            ),
            "perm_sex_matched_qSZX": profile_fit.paired_bootstrap(
                perm_szx_r, perm_szx_s, perm_szx_c & valid_sex
            ),
        }
        er = enc_results[enc_name]
        print(
            f"  [{cohort_name} | {enc_name:11s}] SexAUROC={er['voice_to_sex_auroc']:.3f} | "
            f"dZ={er['delta_Z_given_S']['diff']:+.4f} | dX|S={er['delta_X_given_S']['diff']:+.4f} | "
            f"dX|S,Z={er['delta_X_given_SZ']['diff']:+.4f} [{er['delta_X_given_SZ']['ci95_lo']:+.4f},{er['delta_X_given_SZ']['ci95_hi']:+.4f}] | "
            f"PermAll={er['perm_same_total_qSX']['diff']:+.4f} -> PermSex={er['perm_sex_matched_qSX']['diff']:+.4f}",
            flush=True,
        )

    print(
        f"=== [EXP 5 DEMOGRAPHIC AUDIT: {cohort_name} COMPLETE in {time.monotonic() - t0:.1f}s] ===",
        flush=True,
    )
    return {
        "cohort": cohort_name,
        "n_valid_sex_nondeg": int(mask_nd_sex.sum()),
        "n_female_nondeg": int(((gender_dev == 1) & mask_nd_sex).sum()),
        "n_male_nondeg": int(((gender_dev == 0) & mask_nd_sex).sum()),
        "delta_Z_given_S": delta_Z,
        "sex_item_shifts_at_fixed_S": sex_item_shifts,
        "encoders": enc_results,
    }
