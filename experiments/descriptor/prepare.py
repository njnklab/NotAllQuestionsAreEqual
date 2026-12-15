"""Only development records; never loads the held-out cohort or uses text features."""

import importlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

os.umask(0o077)
root = Path("outputs/descriptor")
dest = root / "private"
dest.mkdir(exist_ok=True, parents=True, mode=0o700)
d = importlib.import_module("profile_fit")
torch.set_num_threads(1)


def dev(c):
    rows = json.loads((d.CACHE_DIR / "development.json").read_text())
    recs = [
        r
        for s in ["train", "val"]
        for r in rows
        if r["corpus"] == c and r["split"] == s
    ]
    assert len(set(r["subject_id"] for r in recs)) == len(recs)
    y = np.array([r["items"] for r in recs], dtype=np.int64)
    g = np.array(
        [
            {"female": 1, "male": 0}.get(
                str((r.get("metadata") or {}).get("gender", "")).lower(), 2
            )
            for r in recs
        ]
    )
    eligible = (y.sum(1) > 0) & (y.sum(1) < 3 * y.shape[1])
    if np.any(g[eligible] == 2):
        raise ValueError(
            "Recorded-sex stratification requires known codes on eligible rows"
        )
    assert y.shape[1] == {"E-DAIC": 8, "SENTIC": 9}[c]
    return recs, y, g


def build(c, mode):
    t0 = time.monotonic()
    recs, y, g = dev(c)
    prefix = dest / f"{c}_{mode}"
    print("Start", c, mode, flush=True)
    if mode == "cv":
        cv = d.build_cohort_cv_cache(y, g, torch.device("cpu"))
        torch.save(dict(cv=cv, y=y, g=g), str(prefix) + ".pt")
        print("priors", [(f["K"], f["sm"]) for f in cv["folds"]], flush=True)
    elif mode == "egemaps":
        xx = d.load_egemaps_aligned(
            "egemaps_" + ("edaic" if c == "E-DAIC" else "sentic") + ".npz", recs
        )
        np.savez(prefix, x=xx, y=y)
    else:
        raise ValueError("Mode must be cv or egemaps")
    print("Done", c, mode, time.monotonic() - t0, flush=True)


if __name__ == "__main__":
    build(*sys.argv[1:])
