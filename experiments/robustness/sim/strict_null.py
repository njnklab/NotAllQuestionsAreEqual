"""Independent control for the Fig. 6 scoring procedure. No empirical data."""

from pathlib import Path
import numpy as np
import csv
import torch
import time
from scipy.stats import binomtest
import simulation_power as m

here = Path.cwd()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(1)
if device.type == "cuda":
    torch.cuda.set_per_process_memory_fraction(0.14)
t = time.monotonic()
out = []
for r in range(40):
    for n in (181, 1828):
        seed = 17000000 + 10 * r + int(n == 1828)
        rng = np.random.default_rng(seed)
        _, y, _ = m._simulate_conditional_cohort(n, 0.0, "sparse_k2", rng)
        assert len(y) == n
        # X is independent of Y conditional on the integer total S, by construction.
        s = y.sum(1).astype("float64")
        w = rng.normal(size=64)
        w /= np.linalg.norm(w)
        X = (rng.normal(size=(n, 64)) + 2 * ((s[:, None] - 6) / 5) * w[None, :]).astype(
            "float32"
        )
        z = m._fast_5fold_cond_eval(X, y, device)
        assert np.isfinite(z["diff"]) and np.isfinite(z["ci95_lo"])
        out.append(
            dict(
                n=n,
                replicate=r,
                seed=seed,
                gain=z["diff"],
                lower=z["ci95_lo"],
                detected=int(z["detected"]),
            )
        )
        print(r, n, round(time.monotonic() - t, 1), flush=True)
        with open(here / "null_runs.csv", "w") as f:
            wr = csv.DictWriter(f, fieldnames=out[0])
            wr.writeheader()
            wr.writerows(out)
for n in (181, 1828):
    rows = [row for row in out if row["n"] == n]
    k = sum(i["detected"] for i in rows)
    print(
        n,
        k,
        len(rows),
        binomtest(k, len(rows)).proportion_ci(),
        np.mean([i["gain"] for i in rows]),
    )
