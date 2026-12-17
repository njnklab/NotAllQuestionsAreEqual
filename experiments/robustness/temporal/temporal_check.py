"""Check raw duration, fold coverage and reported aggregates using private inputs."""

import os

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
from pathlib import Path
import csv
import json
import numpy as np
import soundfile as sf
from sense.constants import CACHE_DIR
import profile_fit as d
from sklearn.model_selection import StratifiedKFold

base = Path(os.environ["SENSE_TIME_CACHE"])
allrows = json.loads((CACHE_DIR / "development.json").read_text())
for name in ("E-DAIC", "SENTIC"):
    recs = [
        r
        for s in ("train", "val")
        for r in allrows
        if r["corpus"] == name and r["split"] == s
    ]
    y = np.asarray([r["items"] for r in recs])
    f = np.full(len(y), -1)
    for k, (_, v) in enumerate(
        StratifiedKFold(5, shuffle=True, random_state=42).split(y, d.severity_strata(y))
    ):
        f[v] = k
    use = []
    duration_err = []
    for i, r in enumerate(recs):
        if name == "E-DAIC":
            _, _, source = d.load_edaic_intervals_and_text(
                r.get("source_record_id") or r["subject_id"].split(":")[-1]
            )
            if source != "diarized_participant":
                continue
        assert len(r["audio_paths"]) == 1
        use.append(i)
        if os.path.exists(r["audio_paths"][0]):
            a = sf.info(r["audio_paths"][0])
            duration_err.append(
                abs(a.frames / a.samplerate - float(r["metadata"]["duration_seconds"]))
            )
    y = y[use]
    f = f[use]
    print(
        name, "metadata cross-check", len(duration_err), max(duration_err, default=None)
    )
    eligible = (y.sum(1) > 0) & (y.sum(1) < 3 * y.shape[1])
    counts = []
    orders = []
    choices = []
    for k in range(5):
        outer = np.flatnonzero((f == k) & eligible)
        inner = []
        for q in range(5):
            with np.load(base / name / f"{k}_{q}.npz") as x:
                va, m = x["va"], int(x["m"])
                assert np.array_equal(x["y"][m:], y[va])
                assert abs(x["z"][: x["n"][:m].sum()].mean(0)).max() < 1e-4
                assert np.isfinite(x["timing"]).all()
                if q == 4:
                    assert np.array_equal(va, outer)
                    counts.extend(x["n"][m:])
                    orders.extend(va)
                    choices.append((int(x["K"]), float(x["sm"]), float(x["ls"])))
                else:
                    assert not np.intersect1d(va, outer).size
                    inner.extend(va)
        assert np.array_equal(sorted(inner), np.flatnonzero((f != k) & eligible))
    assert np.array_equal(sorted(orders), np.flatnonzero(eligible))
    print(
        name,
        "eligible #, token lengths, prior/smoothing/calibration",
        len(counts),
        np.quantile(counts, [0, 0.5, 1]),
        choices,
    )
    for prefix in ("", "rescaled_"):
        tag = prefix + name
        if not Path(tag + "_temporal.csv").exists():
            continue

        rows = list(csv.DictReader(open(tag + "_temporal.csv")))
        folds = list(csv.DictReader(open(tag + "_temporal_folds.csv")))
        sums = {}
        for row in rows:
            assert int(row["n"]) == len(counts)
            assert (
                abs(
                    float(row["log_model"]) - float(row["log_ref"]) - float(row["gain"])
                )
                < 1e-12
            )
            if row["ref"] == "total":
                sub = [r for r in folds if r["mode"] == row["method"]]
                assert len(sub) == 5 and sum(int(r["n"]) for r in sub) == len(counts)
                assert (
                    abs(
                        sum(int(r["n"]) * float(r["gain"]) for r in sub) / len(counts)
                        - float(row["gain"])
                    )
                    < 1e-12
                )
                sums[row["method"]] = float(row["gain"])
            else:
                assert (
                    abs(sums[row["method"]] - sums[row["ref"]] - float(row["gain"]))
                    < 1e-12
                )
        print(tag, "all reporting checks passed")
