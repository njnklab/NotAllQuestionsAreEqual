"""Fit three ordinary prediction methods from the same 88 eGeMAPSv02 features.
Keep participant-level arrays in a private workspace.
"""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

HERE = Path("outputs/exchange")
SRC = Path.cwd()
OUT = HERE / "private"
CACHE = SRC / "outputs" / "cache"
PAIRED = SRC / "outputs" / "paired" / "inputs"
os.umask(0o077)
OUT.mkdir(exist_ok=True, parents=True, mode=0o700)
OUT.chmod(0o700)


def masked(record):
    from math import gcd

    import opensmile
    import soundfile as sf
    from scipy.signal import resample_poly

    signal, sr = sf.read(record["audio_paths"][0], always_2d=True, dtype="float32")
    signal = signal.mean(1)
    if sr != 16000:
        g = gcd(sr, 16000)
        signal = resample_poly(signal, 16000 // g, sr // g).astype("float32")
    keep = np.zeros(len(signal), dtype=bool)
    for seg in record["speaker_segments"]:
        assert seg["role"] == "participant"
        i, j = round(seg["start"] * 16000), round(seg["end"] * 16000)
        keep[max(0, i) : max(0, min(len(signal), j))] = True
    assert keep.sum() > 16000
    signal[~keep] = 0
    smile = opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.Functionals,
    )
    z = smile.process_signal(signal, 16000)
    return z.columns.tolist(), z.iloc[0].to_numpy(dtype="float64")


def prepare(key, mask):
    ds = "E-DAIC" if key == "edaic" else "SENTIC"
    rec = json.loads((CACHE / "development.json").read_text())
    rr = [
        r
        for split in ["train", "val"]
        for r in rec
        if r["corpus"] == ds and r["split"] == split
    ]
    with np.load(PAIRED / (key + ".npz")) as dat:
        y, fold = dat["y"].astype(float), dat["fold"].astype(int)
    np.testing.assert_array_equal(y, [r["items"] for r in rr])
    with np.load(CACHE / f"egemaps_{key}.npz") as dat:
        ix = {s: i for i, s in enumerate(dat["sids"])}
        assert len(ix) == len(dat["sids"])
        ids = [ix[r["subject_id"]] for r in rr]
        assert len(set(ids)) == len(rr) == len(fold)
        names = dat["feat_names"]
        X = dat["features"][ids].astype(float)
    with np.load(CACHE / "egemaps_edaic.npz") as ref:
        np.testing.assert_array_equal(names, ref["feat_names"])
    if mask == "matched":
        ok = np.array([bool(r["speaker_segments"]) for r in rr])
        assert key == "edaic" and ok.any()
        X, y, fold = X[ok], y[ok], fold[ok]
    elif mask:
        ok = np.array([bool(r["speaker_segments"]) for r in rr])
        assert key == "edaic" and ok.any()
        rr = [r for i, r in enumerate(rr) if ok[i]]
        with ProcessPoolExecutor(
            max_workers=int(os.getenv("ACOUSTIC_WORKERS", "8"))
        ) as pool:
            feats = []
            for i, (nm, x) in enumerate(pool.map(masked, rr)):
                np.testing.assert_array_equal(nm, names)
                feats.append(x)
                if (i + 1) % 30 == 0:
                    print("Participant masked", i + 1, len(rr), flush=True)
        X = np.stack(feats)
        y, fold = y[ok], fold[ok]
    assert (
        X.shape == (len(y), 88)
        and np.isfinite(X).all()
        and np.unique(fold).tolist() == list(range(5))
    )
    return X, y, fold


def fit(key, masked=False):
    k = ("edaic_matched" if masked == "matched" else "edaic_masked") if masked else key
    X, y, fold = prepare(key, masked)
    if masked is True:
        np.savez_compressed(OUT / "masked_inputs.npz", X=X, y=y, fold=fold)
    print(k, X.shape, y.shape, np.bincount(fold), flush=True)
    preds = np.full((3, *y.shape), np.nan)
    Z = np.full_like(X, np.nan)
    for f in range(5):
        tr, te = fold != f, fold == f
        sc = StandardScaler().fit(X[tr])
        u = sc.transform(X[tr])
        v = sc.transform(X[te])
        constant = sc.var_ == 0
        if constant.any():
            print(
                k, "fold", f, "constant columns", np.flatnonzero(constant), flush=True
            )
            u[:, constant] = 0.0
            v[:, constant] = 0.0
        assert np.isfinite(u).all() and np.isfinite(v).all()
        Z[te] = v
        center = y[tr].mean(0)
        preds[0, te] = (
            Ridge(alpha=float(sum(tr)), solver="cholesky").fit(u, y[tr]).predict(v)
        )
        preds[1, te] = center + KernelRidge(
            alpha=1.0, kernel="rbf", gamma=1 / X.shape[1]
        ).fit(u, y[tr] - center).predict(v)
        preds[2, te] = (
            RandomForestRegressor(
                n_estimators=500,
                max_features=0.5,
                min_samples_leaf=5,
                random_state=20261213 + f,
                n_jobs=6,
            )
            .fit(u, y[tr])
            .predict(v)
        )
        print(k, "fold", f, "done", flush=True)
    assert np.isfinite(preds).all() and np.isfinite(Z).all()
    preds = np.clip(preds, 0, 3)
    print(k, "RMSE", np.sqrt(((preds - y) ** 2).mean((1, 2))), flush=True)
    np.savez_compressed(OUT / (k + ".tmp.npz"), p=preds, X=X, Z=Z, y=y, fold=fold)
    os.replace(OUT / (k + ".tmp.npz"), OUT / (k + ".npz"))


if __name__ == "__main__":
    if "matched" in sys.argv:
        fit("edaic", "matched")
    elif "masked" in sys.argv:
        fit("edaic", True)
    else:
        fit("edaic")
        fit("sentic")
