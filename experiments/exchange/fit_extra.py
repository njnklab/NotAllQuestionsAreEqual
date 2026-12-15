"""Two extra Fig. 3a controls. Reuse the exact subject order and splits from fit_acoustic."""

import os
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVR

ROOT = Path("outputs/exchange")
PREV = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "private"
OUT = ROOT / "private"
os.umask(0o077)
OUT.mkdir(exist_ok=True, parents=True, mode=0o700)
OUT.chmod(0o700)
warnings.simplefilter("error", ConvergenceWarning)
for key in ("edaic", "sentic"):
    # All fits and early stopping are internal to the corresponding training fold.
    with np.load(PREV / (key + ".npz")) as data:
        X, y, fold, Z, p = (data[t] for t in ["X", "y", "fold", "Z", "p"])
    assert p.shape == (3, *y.shape) and len(X) == len(y) and X.shape[1] == 88
    pred = np.full((2, *y.shape), np.nan)
    for f in range(5):
        tr = fold != f
        te = ~tr
        sc = StandardScaler().fit(X[tr])
        u = sc.transform(X[tr])
        v = sc.transform(X[te])
        np.testing.assert_allclose(v, Z[te], atol=1.0e-12)
        seed = 20261213 + f
        lr = MultiOutputRegressor(
            LinearSVR(
                C=0.1,
                epsilon=0.1,
                loss="epsilon_insensitive",
                max_iter=30000,
                random_state=seed,
                tol=1e-4,
            )
        )
        pred[0, te] = lr.fit(u, y[tr]).predict(v)
        mlp = MLPRegressor(
            hidden_layer_sizes=(32,),
            activation="relu",
            solver="adam",
            learning_rate_init=0.002,
            alpha=0.01,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=25,
            max_iter=700,
            random_state=seed,
        )
        pred[1, te] = mlp.fit(u, y[tr]).predict(v)
        print(key, f, "iterations", max(m.n_iter_ for m in lr.estimators_), mlp.n_iter_)
    assert np.isfinite(pred).all()
    extra = pred.clip(0, 3)
    print(key, "RMSE", np.sqrt(((extra - y) ** 2).mean((1, 2))))
    np.savez_compressed(
        OUT / (key + "_five.npz"), p=np.concatenate([p, extra]), y=y, fold=fold, Z=Z
    )
