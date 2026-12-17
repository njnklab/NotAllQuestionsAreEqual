"""Re-estimate outer forecasts using aggregate fold choices and report uncertainty."""

import numpy as np, torch, csv
import conditional as c, decompose as dec
from selection import single_row_mask
from sklearn.model_selection import StratifiedKFold

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
d = c.d
device = torch.device("cpu")
y, m, sex, _ = c.load_local("SENTIC", False)
x = m[c.ENCODERS["SENTIC"]]
keep = single_row_mask(y)
x, y = x[keep], y[keep]
tot = y.sum(1)
phi = d.make_total_basis(tot, 27)
out = np.full((len(y), 2), np.nan)
for k, (tr, te) in enumerate(
    StratifiedKFold(5, shuffle=True, random_state=42).split(x, d.severity_strata(y))
):
    fd = next(csv.DictReader(open(f"single_42_{k}.csv")))
    li, lm = d.fit_single_prior(
        y[tr], int(fd["K"]), float(fd["sm"]), device, seed_base=11 + k
    )
    tr = tr[tot[tr] > 0]
    te = te[tot[te] > 0]
    z, v = d.standardize_and_project(x[tr], x[te])
    Z, V, p, r, t, u = map(torch.as_tensor, (z, v, phi[tr], phi[te], y[tr], y[te]))
    for m in range(2):
        a = d.proj_matrix(9, device) if m else None
        wx, ws, _ = d.fit_convex_linear_lbfgs(
            li,
            lm,
            Z if m else None,
            p,
            t,
            a,
            float(fd["best_lam_dense"]) if m else 1.0,
            lam_s=float(fd["best_lam_s"]),
        )
        out[te, m] = d.predict_linear_lbfgs_lp(
            li, lm, V if m else None, r, u, a, wx, ws
        )
    discrepancy = abs(out[te, 1].mean() - out[te, 0].mean() - float(fd["gain"]))
    print(k, discrepancy)
    assert discrepancy < 1e-5
q = out[tot > 0]
r, _ = dec.bootstrap(
    "SENTIC",
    "one questionnaire",
    ["score0", "score1", "gain"],
    np.c_[q, q[:, 1] - q[:, 0]],
)
print(r)
with open("subset_bootstrap.csv", "w") as f:
    w = csv.DictWriter(f, fieldnames=r)
    w.writeheader()
    w.writerow(r)
