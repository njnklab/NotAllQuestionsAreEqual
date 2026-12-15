"""Fit paired linear heads using participant-level outer folds on frozen speech features."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


def fit_head(x, targets, x_eval, model):
    # Averaging the training loss makes regularization comparable across sample sizes.
    if model == "ridge":
        return Ridge(alpha=len(x), solver="cholesky").fit(x, targets).predict(x_eval)
    outputs = []
    for labels in targets.T:
        classes = np.unique(labels)
        if len(classes) == 1:
            outputs.append(np.full(len(x_eval), classes[0]))
        else:
            head = LogisticRegression(C=1.0 / (0.1 * len(x)), max_iter=2500, tol=1e-5)
            head.fit(x, labels)
            assert head.n_iter_.max() < head.max_iter, (
                "Multinomial optimization did not converge"
            )
            outputs.append(head.predict_proba(x_eval) @ head.classes_)
    return np.column_stack(outputs)


def predict(x, y, train, test, model, scalar_only):
    scaler = StandardScaler().fit(x[train])
    features = scaler.transform(x[train])
    heldout = scaler.transform(x[test])
    total = y[train].sum(axis=1, keepdims=True)
    # Heads are fitted to their own targets, including the independently fitted scalar ridge.
    scalar = fit_head(features, total, heldout, model).reshape(-1)
    direct = None if scalar_only else fit_head(features, y[train], heldout, model)
    return scalar, direct


def run(root, cohort, model):
    with np.load(root / "inputs" / f"{cohort}.npz") as data:
        x, y, fold = data["X"].astype(float), data["y"], data["fold"]
    s_outer = np.full(len(y), np.nan)
    s_inner = np.full((5, len(y)), np.nan)
    direct = np.full(y.shape, np.nan)
    for f in range(5):
        tr, ev = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        s_outer[ev], direct[ev] = predict(x, y, tr, ev, model, False)
        strata = np.digitize(y[tr].sum(axis=1), [1, 5, 10])
        cv = StratifiedKFold(3, shuffle=True, random_state=100 + f)
        for inner_tr, inner_ev in cv.split(tr, strata):
            s_inner[f, tr[inner_ev]], _ = predict(
                x, y, tr[inner_tr], tr[inner_ev], model, True
            )
        print(cohort, model, "fold", f + 1, flush=True)
    file = root / "preds" / f"{cohort}_{model}.npz"
    tmp = file.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, s_oof=s_outer, direct_oof=direct, s_inner=s_inner)
    tmp.replace(file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("cohort", choices=["edaic", "sentic"])
    parser.add_argument("model", choices=["ridge", "multinomial"])
    args = parser.parse_args()
    run(args.root, args.cohort, args.model)
