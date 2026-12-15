"""Fit and score the questionnaire-only and speech-augmented conditional models.

The default reads development features from SENSE_ROOT. The optional --matrix
path accepts one locally pooled cohort instead. Only aggregates are written.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np
import torch
from decompose import d, decompose, s

from sense.constants import (
    CACHE_DIR,
    CORPORA,
    DEFAULT_ENCODERS,
    ITEM_NAMES,
    RESULTS_DIR,
)
from sense.models.exact_sum_dp import conditional_marginals
from sense.utils import device_auto, write_json

ENCODERS = {"E-DAIC": "emotion2vec", "SENTIC": "WavLM"}
PENALTY_S = (0.2, 1.0, 5.0, 25.0, 100.0, 400.0)
PENALTY_X = (2.0, 10.0, 50.0, 250.0, 1200.0, 6000.0, 30000.0, 150000.0, 750000.0)


def profile_counts(y):
    """Pairs can span folds. Pairs sharing a zero total are excluded."""
    totals = y.sum(1)

    def pairs(keys):
        return sum(comb(c, 2) for c in Counter(keys).values())

    n = pairs(totals[totals > 0])
    n_equal = pairs(map(tuple, y[totals > 0]))
    return dict(
        n=len(y),
        items=y.shape[1],
        zero=(totals == 0).sum(),
        one_to_four=((totals > 0) & (totals < 5)).sum(),
        five_to_nine=((totals >= 5) & (totals < 10)).sum(),
        ten_or_more=(totals >= 10).sum(),
        maximum=(totals == 3 * y.shape[1]).sum(),
        quartiles=np.percentile(totals, [25, 50, 75]),
        n_score_12=(totals == 12).sum(),
        profiles_at_12=len(set(map(tuple, y[totals == 12]))),
        pairs_same_positive_total=n,
        pairs_different_profiles=n - n_equal,
        percent_different=100 * (1 - n_equal / n) if n else None,
    )


def load_local(name, audit):
    rows = json.loads((CACHE_DIR / "development.json").read_text())
    recs = [
        r
        for split in ("train", "val")
        for r in rows
        if r["split"] == split and r["corpus"] == name
    ]
    if len(set(r["subject_id"] for r in recs)) != len(recs):
        raise ValueError("Require a unique local key per participant")
    y = np.array([r["items"] for r in recs])
    sex = np.array(
        [
            {"female": 1, "male": 0}.get(
                str((r.get("metadata") or {}).get("gender", "")).lower(), 2
            )
            for r in recs
        ]
    )
    paths = {ENCODERS[name]: DEFAULT_ENCODERS[name]}
    if audit:
        paths.update(
            {"WavLM": "wavlm_edaic"}
            if name == "E-DAIC"
            else {"emotion2vec": "emotion2vec_sentic"}
        )
    features = {}
    labelled = [] if name == "E-DAIC" else None
    for enc, sub in paths.items():
        pooled = []
        for r in recs:
            key = r["subject_id"].replace(":", "_")
            with np.load(
                CACHE_DIR / "features" / sub / "full" / (key + ".npz"),
                allow_pickle=False,
            ) as data:
                f = data["features"]
                if name == "E-DAIC":
                    ts = data["timestamps"].astype(np.float32)
                    rid = r.get("source_record_id") or r["subject_id"].split(":")[-1]
                    intervals, _, source = d.load_edaic_intervals_and_text(rid)
                    if enc == ENCODERS[name]:
                        labelled.append(source == "diarized_participant")
                    f, _ = d._filter_tokens_by_intervals(f, ts, intervals)
            if f.ndim != 3 or not len(f):
                raise ValueError("Expected speech features [time, layer, channel]")
            f = f.astype(np.float32)
            pooled.append(
                f.mean((0, 1)) if enc == ENCODERS[name] else f.mean(1).mean(0)
            )
        features[enc] = np.stack(pooled)
    if audit:
        features["eGeMAPS"] = d.load_egemaps_aligned(
            "egemaps_" + name.lower().replace("-", "") + ".npz", recs
        )
    return y, features, sex, np.array(labelled) if labelled is not None else None


def load_matrix(name, path, audit):
    """Read pooled features and complete responses in matching participant order."""
    with np.load(path, allow_pickle=False) as z:
        y = z["y"]
        features = {ENCODERS[name]: z["X"].astype(np.float32)}
        sex = z["sex"] if audit else np.full(len(y), 2)
        if audit:
            for enc in ("emotion2vec", "WavLM", "eGeMAPS"):
                if enc in z and enc != ENCODERS[name]:
                    features[enc] = z[enc].astype(np.float32)
        labelled = z["speaker_labelled"] if "speaker_labelled" in z else None
    return y, features, sex, labelled


def tune(x, y, phi, fd, projection, device):
    """Select calibration first, then select the speech penalty on the same inner folds."""
    train = fd["tr_idx"]
    n = len(fd["nz_tr_local"])
    scores = np.zeros((len(PENALTY_S), n))
    xscores = np.zeros((len(PENALTY_X), n))
    batch = projection[None].expand(len(PENALTY_X), -1, -1)
    grid = torch.tensor(PENALTY_X, dtype=torch.float32, device=device)
    cache = []
    for inner in fd["in_folds"]:
        tr = train[inner["itr_nz"]]
        va = train[inner["iva_nz"]]
        if not tr.size or not va.size:
            raise ValueError("Insufficient nonboundary observations in an inner fold")
        pos = inner["iva_nz_pos"]
        li, lm = inner["li"], inner["lm"]
        z, v = d.standardize_and_project(x[tr], x[va])
        z, v, p, r, t, u = (
            torch.as_tensor(a, device=device)
            for a in (z, v, phi[tr], phi[va], y[tr], y[va])
        )
        cache.append((pos, li, lm, z, v, p, r, t, u))
        for idx, ls in enumerate(PENALTY_S):
            _, ws, _ = d.fit_convex_linear_lbfgs(
                li, lm, None, p, t, None, 1.0, lam_s=ls
            )
            scores[idx, pos] = d.predict_linear_lbfgs_lp(
                li, lm, None, r, u, None, None, ws
            )
    ls = PENALTY_S[np.argmax(scores.mean(1))]
    for pos, li, lm, z, v, p, r, t, u in cache:
        wx, ws = d.fit_batched_linear_tilt(
            li, lm, z, p, t, batch, grid, lam_s=ls, steps=100
        )
        xscores[:, pos] = d.predict_batched_linear_tilt_lp(
            li, lm, v, r, u, batch, wx, ws
        )
    return ls, PENALTY_X[np.argmax(xscores.mean(1))]


def fit_profiles(x, y, cv, device):
    """Joint log scores and exact marginal probabilities on each held-out fold."""
    n, j = y.shape
    total = y.sum(1)
    phi = cv["phi_dev"]
    proj = d.proj_matrix(j, device)
    joint = np.full((2, n), np.nan)
    probs = np.full((2, n, j, 4), np.nan)
    fold = np.full(n, -1)
    params = []
    for fd in cv["folds"]:
        tr = fd["tr_idx"][fd["nz_tr_local"]]
        va = fd["va_idx"]
        assert np.all(fold[va] == -1)
        fold[va] = fd["fold"]
        li, lm = fd["li_out"], fd["lm_out"]
        ls, lx = tune(x, y, phi, fd, proj, device)
        params.append(
            dict(
                fold=fd["fold"],
                K=fd["K"],
                sm=fd["sm"],
                best_lam_s=ls,
                best_lam_dense=lx,
            )
        )
        z, v = d.standardize_and_project(x[tr], x[va])
        z, v, p, r, t, u = (
            torch.as_tensor(a, device=device)
            for a in (z, v, phi[tr], phi[va], y[tr], y[va])
        )
        for m in range(2):
            a = proj if m else None
            wx, ws, _ = d.fit_convex_linear_lbfgs(
                li, lm, z if m else None, p, t, a, lx if m else 1.0, lam_s=ls
            )
            joint[m, va], ev = d.predict_linear_lbfgs_lp(
                li, lm, v if m else None, r, u, a, wx, ws, return_ev=True
            )
            with torch.inference_mode():
                for start in range(0, len(va), 32):
                    ids = va[start : start + 32]
                    q, _ = conditional_marginals(
                        li.double(), lm.double(), ev[start : start + 32].double()
                    )
                    probs[m, ids] = (
                        q[
                            torch.arange(len(ids), device=device),
                            torch.as_tensor(total[ids], device=device),
                        ]
                        .cpu()
                        .numpy()
                    )
        print("Completed outer fold", fd["fold"] + 1, flush=True)
    assert (fold >= 0).all() and np.isfinite(joint).all()
    assert np.max(abs(probs.sum(-1) - 1)) < 1e-11
    assert np.max(abs((probs @ np.arange(4)).sum(-1) - total)) < 1e-9
    return params, fold, joint, probs


def score_profiles(y, joint, probs):
    observed = np.take_along_axis(
        probs, np.broadcast_to(y, (2, *y.shape))[..., None], axis=-1
    ).squeeze(-1)
    if not np.all(observed > 0):
        raise ArithmeticError("Observed category has zero probability")
    logobs = np.log(observed)
    total = y.sum(1)
    eligible = (total > 0) & (total < 3 * y.shape[1])
    strata = {
        "1-4": (total >= 1) & (total <= 4),
        "5-9": (total >= 5) & (total <= 9),
        "10+": eligible & (total >= 10),
        "pooled": eligible,
    }
    out = {}
    for group, mask in strata.items():
        if mask.any():
            out[group] = {
                "joint": d.paired_bootstrap(joint[1], joint[0], mask),
                "items": [
                    d.paired_bootstrap(logobs[1, :, j], logobs[0, :, j], mask)
                    for j in range(y.shape[1])
                ],
            }
    return out


def sensitivity(y, fold, joint, labelled=None):
    """Vary the evaluation subset while keeping the original fitted models fixed."""
    total = y.sum(1)
    eligible = (total > 0) & (total < 3 * y.shape[1])
    masks = {f"omit_fold_{i + 1}": eligible & (fold != i) for i in np.unique(fold)}
    if labelled is not None:
        if labelled.shape != total.shape or not np.isin(labelled, [True, False]).all():
            raise ValueError("Expected a binary speaker-label indicator for each row")
        masks["speaker_labelled_only"] = eligible & labelled.astype(bool)
    summary = {}
    for key, mask in masks.items():
        if mask.any():
            summary[key] = d.paired_bootstrap(joint[1], joint[0], mask)
            summary[key].update(
                mean_reference=joint[0, mask].mean(), mean_speech=joint[1, mask].mean()
            )
            if key.startswith("omit_fold"):
                held_out = eligible & ~mask
                if held_out.any():
                    summary[key].update(
                        omitted_fold_n=held_out.sum(),
                        omitted_fold_gain=(
                            joint[1, held_out] - joint[0, held_out]
                        ).mean(),
                    )
    return summary


def run(name, y, features, sex, device, audit, labelled=None):
    if (
        y.ndim != 2
        or y.shape[1] != len(ITEM_NAMES[name])
        or not np.isin(y, [0, 1, 2, 3]).all()
    ):
        raise ValueError(
            "Require complete PHQ responses on the original four-category scale"
        )
    y = y.astype(np.int64)
    if not all(
        z.ndim == 2 and len(z) == len(y) and z.shape[1] > 0 and np.isfinite(z).all()
        for z in features.values()
    ):
        raise ValueError(
            "Each feature matrix must have one finite vector per participant"
        )
    if audit:
        if (
            sex.shape != (len(y),)
            or not np.isin(sex, [0, 1, 2]).all()
            or not {0, 1}.issubset(set(sex))
        ):
            raise ValueError(
                "Expected both recorded groups and optional missing code 2"
            )
        if ((sex == 2) & (y.sum(1) > 0) & (y.sum(1) < 3 * y.shape[1])).any():
            raise ValueError(
                "The recorded-sex analysis requires labels for all nonboundary rows"
            )
    x = features[ENCODERS[name]]
    cv = d.build_cohort_cv_cache(y, sex, device)
    params, fold, joint, probs = fit_profiles(x, y, cv, device)
    results = dict(
        counts=profile_counts(y),
        fold_details=params,
        conditional=score_profiles(y, joint, probs),
        decomposition=decompose(name, x, y, fold, joint),
        sensitivity=sensitivity(y, fold, joint, labelled),
    )
    audit_results = (
        s.run_exp5_demographic_audit(
            name, features, y, sex, cv, ITEM_NAMES[name], device
        )
        if audit
        else None
    )
    return results, audit_results


def main():
    import os

    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=CORPORA, help="Default runs both cohorts")
    parser.add_argument(
        "--matrix",
        type=Path,
        help="Local NPZ containing X and y in the same order. Requires --cohort.",
    )
    parser.add_argument(
        "--sex-audit",
        action="store_true",
        help="Also run the conditional analysis with recorded sex",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=RESULTS_DIR,
        help="Directory for aggregate JSON summaries",
    )
    parser.add_argument("--device", default=device_auto(), choices=("cpu", "cuda"))
    args = parser.parse_args()
    if args.matrix and not args.cohort:
        parser.error("--matrix requires --cohort")
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
    all_results = {}
    audits = {}
    for name in [args.cohort] if args.cohort else CORPORA:
        y, features, sex, labelled = (
            load_matrix(name, args.matrix, args.sex_audit)
            if args.matrix
            else load_local(name, args.sex_audit)
        )
        key = name.lower().replace("-", "") + "_unified"
        all_results[key], audits[name] = run(
            name, y, features, sex, device, args.sex_audit, labelled
        )
    write_json(args.output / "final_unified_core.json", all_results)
    if args.sex_audit:
        write_json(
            args.output / "npj_dm_suite.json", dict(exp5_demographic_audit=audits)
        )


if __name__ == "__main__":
    main()
