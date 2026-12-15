"""Estimate power and item recovery across signal strengths and sample sizes."""

from __future__ import annotations

import math
import time
from typing import Optional, Tuple

import profile_fit
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

from sense.constants import RESULTS_DIR
from sense.models.sparse_control import fit_control_prior
from sense.utils import write_json




def _to_f32(arr, device):
    return torch.as_tensor(arr, dtype=torch.float32, device=device)


def _to_long(arr, device):
    return torch.as_tensor(arr, dtype=torch.long, device=device)


def _simulate_conditional_cohort(
    n_target_nd: int,
    tau: float,
    regime: str,
    rng: np.random.Generator,
    J: int = 8,
    D: int = 64,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    N_raw = int(math.ceil(n_target_nd * 1.45)) + 50
    eta = rng.normal(0.0, 1.0, size=(N_raw, 1))
    item_bias = np.array([0.05, 0.0, 0.25, 0.35, -0.05, -0.15, -0.10, -0.55])
    thresholds = np.array([-0.35, 0.70, 1.60])

    X = rng.normal(0.0, 1.0, size=(N_raw, D)).astype(np.float32)
    w_sev = rng.normal(0.0, 1.0, size=(1, D)).astype(np.float32)
    w_sev /= np.linalg.norm(w_sev)
    X = X + (2.0 * eta @ w_sev).astype(np.float32)

    if regime == "sparse_k2":
        drivers = np.array([0, 5], dtype=np.int64)
        u = rng.normal(0.0, 1.0, size=(N_raw, 2))
        w_u = rng.normal(0.0, 1.0, size=(2, D)).astype(np.float32)
        w_u /= np.linalg.norm(w_u, axis=1, keepdims=True)
        X = X + (3.0 * u @ w_u).astype(np.float32)
        cond_shift = np.zeros((N_raw, J), dtype=np.float64)
        cond_shift[:, 0] = tau * u[:, 0]
        cond_shift[:, 5] = tau * u[:, 1]
    elif regime == "dense_all":
        drivers = np.arange(J, dtype=np.int64)
        u = rng.normal(0.0, 1.0, size=(N_raw, 3))
        w_u = rng.normal(0.0, 1.0, size=(3, D)).astype(np.float32)
        w_u /= np.linalg.norm(w_u, axis=1, keepdims=True)
        X = X + (3.0 * u @ w_u).astype(np.float32)
        load = np.array(
            [
                [1.0, 0.8, -0.6, -0.7, -0.5, 0.7, 0.3, -0.9],
                [-0.4, 0.5, 1.0, 0.9, 0.6, -0.6, -0.8, -0.2],
                [0.3, -0.6, 0.2, -0.3, 0.9, 0.8, -0.7, 0.5],
            ],
            dtype=np.float64,
        )
        load = load / np.linalg.norm(load, axis=0, keepdims=True)
        cond_shift = tau * (u @ load)
    else:
        raise ValueError(regime)

    z_lat = (
        0.85 * eta
        + item_bias[None, :]
        + cond_shift
        + rng.normal(0.0, 0.68, size=(N_raw, J))
    )
    y = np.sum(z_lat[..., None] > thresholds[None, None, :], axis=-1).astype(np.int64)
    s = y.sum(1)
    nd_idx = np.where((s > 0) & (s < 3 * J))[0][:n_target_nd]
    return X[nd_idx], y[nd_idx], drivers


def _fast_5fold_cond_eval(
    X: np.ndarray,
    y: np.ndarray,
    device: torch.device,
    run_sparse_f1: bool = False,
    true_drivers: Optional[np.ndarray] = None,
) -> dict:
    N, J = y.shape
    s_max = 3 * J
    phi = profile_fit.make_total_basis(y.sum(1), s_max)
    P_gpu = profile_fit.proj_matrix(J, device)
    st = profile_fit.severity_strata(y)
    _, c = np.unique(st, return_counts=True)
    if c.min() < 5:
        st = (y.sum(1) >= np.median(y.sum(1))).astype(int)
    splits = list(
        StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(
            np.zeros(N), st
        )
    )

    lp_q0, lp_q1 = np.zeros(N, dtype=np.float64), np.zeros(N, dtype=np.float64)
    lam_grid = [5.0, 30.0, 180.0, 1200.0, 10000.0, 100000.0]
    A_b = P_gpu[None, :, :].expand(len(lam_grid), -1, -1).contiguous()
    l_t = torch.as_tensor(lam_grid, dtype=torch.float32, device=device)

    for fi, (tr_idx, va_idx) in enumerate(splits):
        X_tr, X_va = X[tr_idx], X[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]
        phi_tr, phi_va = phi[tr_idx], phi[va_idx]

        pr = fit_control_prior(
            y_tr, components=2, smoothing=0.5, seed=11 + fi, epochs=50
        )
        li = pr.log_items.to(device=device, dtype=torch.float32)
        lm = pr.log_mixture.to(device=device, dtype=torch.float32)

        mid = len(tr_idx) // 2
        Ztr_a, Zva_a = profile_fit.standardize_and_project(
            X_tr[:mid], X_tr[mid:], pca_dim=None
        )
        Ztr_b, Zva_b = profile_fit.standardize_and_project(
            X_tr[mid:], X_tr[:mid], pca_dim=None
        )
        in_scores = np.zeros(len(lam_grid), dtype=np.float64)
        for Zit, Pit, Yit, Ziv, Piv, Yiv in (
            (Ztr_a, phi_tr[:mid], y_tr[:mid], Zva_a, phi_tr[mid:], y_tr[mid:]),
            (Ztr_b, phi_tr[mid:], y_tr[mid:], Zva_b, phi_tr[:mid], y_tr[:mid]),
        ):
            Wxb, Wsb = profile_fit.fit_batched_linear_tilt(
                li,
                lm,
                _to_f32(Zit, device),
                _to_f32(Pit, device),
                _to_long(Yit, device),
                A_b,
                l_t,
                lam_s=5.0,
                steps=38,
            )
            in_scores += profile_fit.predict_batched_linear_tilt_lp(
                li,
                lm,
                _to_f32(Ziv, device),
                _to_f32(Piv, device),
                _to_long(Yiv, device),
                A_b,
                Wxb,
                Wsb,
            ).mean(axis=1)
        best_lam = lam_grid[int(np.argmax(in_scores))]

        Phi_tr_t, y_tr_t = _to_f32(phi_tr, device), _to_long(y_tr, device)
        Phi_va_t, y_va_t = _to_f32(phi_va, device), _to_long(y_va, device)
        _, Ws0, _ = profile_fit.fit_convex_linear_lbfgs(
            li, lm, None, Phi_tr_t, y_tr_t, None, 1e6, 5.0, max_iter=35
        )
        lp_q0[va_idx] = profile_fit.predict_linear_lbfgs_lp(
            li, lm, None, Phi_va_t, y_va_t, None, None, Ws0
        )

        Ztr, Zva = profile_fit.standardize_and_project(X_tr, X_va, pca_dim=None)
        Wx1, Ws1, _ = profile_fit.fit_convex_linear_lbfgs(
            li,
            lm,
            _to_f32(Ztr, device),
            Phi_tr_t,
            y_tr_t,
            P_gpu,
            best_lam,
            5.0,
            max_iter=45,
        )
        lp_q1[va_idx] = profile_fit.predict_linear_lbfgs_lp(
            li, lm, _to_f32(Zva, device), Phi_va_t, y_va_t, P_gpu, Wx1, Ws1
        )

    bs = profile_fit.paired_bootstrap(
        lp_q1, lp_q0, np.ones(N, dtype=bool), n_boot=1000, seed=123
    )
    detected = bool(bs["ci95_lo"] > 0.0)

    f1 = None
    if run_sparse_f1 and true_drivers is not None:
        pr_f = fit_control_prior(y, components=2, smoothing=0.5, seed=99, epochs=50)
        li_f = pr_f.log_items.to(device=device, dtype=torch.float32)
        lm_f = pr_f.log_mixture.to(device=device, dtype=torch.float32)
        Zf, _ = profile_fit.standardize_and_project(X, X[:2], pca_dim=None)
        Wxf, _, _ = profile_fit.fit_convex_linear_lbfgs(
            li_f,
            lm_f,
            _to_f32(Zf, device),
            _to_f32(phi, device),
            _to_long(y, device),
            P_gpu,
            100.0,
            5.0,
            max_iter=40,
        )
        norms = np.linalg.norm((P_gpu @ Wxf).detach().cpu().numpy(), axis=1)
        top2 = set(np.argsort(norms)[-len(true_drivers) :].tolist())
        td = set(int(i) for i in true_drivers)
        f1 = float(2.0 * len(top2 & td) / (len(top2) + len(td)))

    return {
        "diff": bs["diff"],
        "ci95_lo": bs["ci95_lo"],
        "detected": detected,
        "top2_f1": f1,
    }


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Conditional simulation and item recovery"
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run one synthetic fit without writing results",
    )
    args = parser.parse_args()
    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.smoke:
        torch.set_num_threads(1)
        X, y, drivers = _simulate_conditional_cohort(
            100, 0.34, "sparse_k2", np.random.default_rng(7)
        )
        print(_fast_5fold_cond_eval(X, y, device, True, drivers))
        return
    sample_sizes = [100, 181, 400, 1000, 1828]
    regimes = {
        "sparse_k2": [0.0, 0.16, 0.24, 0.34, 0.48, 0.65, 0.90],
        "dense_all": [0.0, 0.10, 0.17, 0.25, 0.36, 0.52, 0.72],
    }
    n_reps = 20
    out = {"sample_sizes": sample_sizes, "n_reps": n_reps, "regimes": {}}
    out_path = RESULTS_DIR / "exp6_power_mde.json"

    for reg_name, taus in regimes.items():
        true_gains = {}
        for tau in taus:
            if tau == 0.0:
                true_gains[str(tau)] = 0.0
                continue
            rng_as = np.random.default_rng(9000 + int(round(tau * 1000)))
            Xa, ya, _ = _simulate_conditional_cohort(4000, tau, reg_name, rng_as)
            true_gains[str(tau)] = float(
                max(0.0, _fast_5fold_cond_eval(Xa, ya, device)["diff"])
            )
        print(
            f"\n=== [EXP 6 POWER CURVES: {reg_name}] Calibrated gains (nats/person): {true_gains} ===",
            flush=True,
        )

        grid_res, mde_80 = {}, {}
        for N_star in sample_sizes:
            rows = []
            for tau in taus:
                diffs, dets, f1s = [], [], []
                for rep in range(n_reps):
                    rng = np.random.default_rng(
                        100000 + 1000 * N_star + 50 * int(round(tau * 100)) + rep
                    )
                    Xs, ys, drv = _simulate_conditional_cohort(
                        N_star, tau, reg_name, rng
                    )
                    r = _fast_5fold_cond_eval(
                        Xs,
                        ys,
                        device,
                        run_sparse_f1=(reg_name == "sparse_k2" and tau > 0),
                        true_drivers=drv,
                    )
                    diffs.append(r["diff"])
                    dets.append(1.0 if r["detected"] else 0.0)
                    if r["top2_f1"] is not None:
                        f1s.append(r["top2_f1"])
                row = {
                    "tau": float(tau),
                    "true_gain_nats": float(true_gains[str(tau)]),
                    "mean_detected_gain": float(np.mean(diffs)),
                    "sd_detected_gain": float(np.std(diffs, ddof=1)),
                    "power": float(np.mean(dets)),
                    "mean_top2_f1": float(np.mean(f1s)) if f1s else None,
                }
                rows.append(row)
                print(
                    f"  {reg_name:10s} N*={N_star:4d} tau={tau:4.2f} (calibrated={row['true_gain_nats']:.4f}) "
                    f"-> Power={row['power'] * 100:5.1f}% | Gain={row['mean_detected_gain']:+.4f}"
                    + (
                        f" | Top2-F1={row['mean_top2_f1']:.3f}"
                        if row["mean_top2_f1"] is not None
                        else ""
                    ),
                    flush=True,
                )
            grid_res[str(N_star)] = rows

            pows = np.array([r["power"] for r in rows])
            gnats = np.array([r["true_gain_nats"] for r in rows])
            tau_arr = np.array([r["tau"] for r in rows])
            mde_val, mde_tau = None, None
            for i in range(len(pows) - 1):
                if pows[i] < 0.80 <= pows[i + 1]:
                    frac = (0.80 - pows[i]) / max(pows[i + 1] - pows[i], 1e-9)
                    mde_val = float(gnats[i] + frac * (gnats[i + 1] - gnats[i]))
                    mde_tau = float(tau_arr[i] + frac * (tau_arr[i + 1] - tau_arr[i]))
                    break
            mde_80[str(N_star)] = {
                "mde_nats_80power": mde_val,
                "mde_tau_80power": mde_tau,
                "type1_error_tau0": float(rows[0]["power"]),
            }

        out["regimes"][reg_name] = {
            "taus": taus,
            "asymptotic_true_gains": true_gains,
            "by_sample_size": grid_res,
            "mde_80_summary": mde_80,
        }
        print(f"  >>> 80%-Power MDE summary ({reg_name}): {mde_80}", flush=True)
        write_json(out_path, out)

    out["elapsed_sec"] = float(time.monotonic() - t0)
    write_json(out_path, out)


if __name__ == "__main__":
    main()
