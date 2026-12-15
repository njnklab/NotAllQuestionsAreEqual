"""Emotionally Rich adaptation using external selection and ELM modules."""

import argparse
import ast
import contextlib
import importlib.util
import io
import math
import pickle
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, normalize


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def icas_select(directory, embedding, affect, durations):
    # The upstream module performs reads from the authors' absolute paths on
    # import, so compile just the unmodified function from the pinned source.
    source = directory / "Test_Session_SelectedSegments.py"
    nodes = ast.parse(source.read_bytes()).body
    fn = next(
        n
        for n in nodes
        if isinstance(n, ast.FunctionDef) and n.name == "get_chosen_features"
    )
    env = {"np": np, "pd": pd, "pickle": pickle, "math": math}
    exec(compile(ast.Module([fn], type_ignores=[]), str(source), "exec"), env)
    with tempfile.TemporaryDirectory() as tmp:
        prefix = Path(tmp)
        names = [str(i) + ".wav" for i in range(len(embedding))]
        pd.DataFrame(
            {
                "AVECParticipant_ID": [1] * len(names),
                "Wav-path": names,
                "Duration": durations,
            }
        ).to_csv(prefix / "map.csv", index=False)
        pd.DataFrame(embedding).to_pickle(prefix / "emb.pkl")
        pd.DataFrame(affect, columns=["arousal", "valence", "dominance"]).to_pickle(
            prefix / "avd.pkl"
        )
        with contextlib.redirect_stdout(io.StringIO()):
            mean, _, sd, _ = env[fn.name](
                prefix / "map.csv",
                prefix / "emb.pkl",
                prefix / "avd.pkl",
                70,
                "dominance_diff",
                False,
            )
        return np.concatenate((mean, sd), axis=1)


def predict(features, targets, train, evaluate, elm_cls, c):
    scaler = StandardScaler().fit(features[train])
    xtr = np.insert(normalize(scaler.transform(features[train])), 0, 1, axis=1)
    xev = np.insert(normalize(scaler.transform(features[evaluate])), 0, 1, axis=1)
    target_scaler = StandardScaler().fit(targets[train])
    head = elm_cls(c=c, kernel="linear", is_classification=False, weighted=True)
    head.fit(xtr, target_scaler.transform(targets[train]))
    return target_scaler.inverse_transform(head.predict(xev))


def fit_both(x, y, fold, model, c, output):
    s = y.sum(axis=1, keepdims=True)
    direct = np.full(y.shape, np.nan)
    scalar = np.full(len(y), np.nan)
    inner = np.full((5, len(y)), np.nan)
    for f in range(5):
        tr, ev = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        direct[ev] = predict(x, y, tr, ev, model, c)
        scalar[ev] = predict(x, s, tr, ev, model, c).ravel()
        cv = StratifiedKFold(3, shuffle=True, random_state=100 + f)
        for itr, iev in cv.split(tr, np.digitize(s[tr, 0], [1, 5, 10])):
            inner[f, tr[iev]] = predict(x, s, tr[itr], tr[iev], model, c).ravel()
        assert np.isfinite(inner[f, tr]).all() and np.isnan(inner[f, ev]).all()
    # Linear ELM with identical feature maps gives additivity before clipping.
    assert np.isfinite(direct).all() and np.max(np.abs(direct.sum(1) - scalar)) < 1e-6
    np.savez_compressed(output, s_oof=scalar, direct_oof=direct, s_inner=inner)


def run(work, cache, upstream, cohort):
    with np.load(work / "inputs" / f"{cohort}.npz") as f:
        y, fold = f["y"], f["fold"]
    features = []
    digits = 3 if cohort == "edaic" else 4
    for r in range(len(y)):
        with np.load(cache / f"row_{r:0{digits}d}.npz", allow_pickle=False) as data:
            e, a = data["E"], data["A"]
            durations = np.diff(data["times"], axis=1).ravel()
        assert e.shape == (len(durations), 1024) and a.shape == (len(durations), 3)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            features.append(icas_select(upstream, e, a, durations)[0])
    x = np.stack(features)
    assert x.shape == (len(y), 2048) and np.isfinite(x).all()
    elm = import_file("elm", upstream / "elm_kernel.py").ELM
    fit_both(x, y, fold, elm, 10, work / "preds" / f"{cohort}_yu_2025.npz")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "cache", "upstream"):
        p.add_argument(name, type=Path)
    p.add_argument("cohort", choices=["edaic", "sentic"])
    run(**vars(p.parse_args()))
