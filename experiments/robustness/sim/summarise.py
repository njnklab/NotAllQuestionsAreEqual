"""Summarise matched simulated replicates. Requires only the standard library."""

import argparse
import csv
import math
from pathlib import Path
import statistics

# Independent calibration in the 64-feature generator and original counts.
TAU = {"weak": 0.16, "signal": 0.24, "strong": 0.34, "strict": 0.0}
GAIN64 = {
    "weak": 0.021733021736145018,
    "signal": 0.049024673163890836,
    "strong": 0.09125067305564881,
    "strict": "",
}
PUBLISHED = {
    "weak": {181: (0, 2), 1828: (15, 1)},
    "signal": {181: (4, 1), 1828: (20, 3)},
    "strong": {181: (5, 2), 1828: (20, 13)},
    "strict": {181: (0, ""), 1828: (1, "")},
}


def ci(k, n):
    """Clopper--Pearson interval by inverting the binomial tail."""

    def bound(hits):
        if not hits:
            return 0.0
        lo, hi = 0.0, 1.0
        for _ in range(64):
            p = (lo + hi) / 2
            prob = math.fsum(
                math.comb(n, i) * (p**i) * (1 - p) ** (n - i)
                for i in range(hits, n + 1)
            )
            if prob > 0.025:
                hi = p
            else:
                lo = p
        return (lo + hi) / 2

    return bound(k), 1 - bound(n - k)


def readrows(path):
    unique = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            key = (row["scenario"], int(row["n"]), int(row["d"]), int(row["rep"]))
            assert key not in unique
            assert math.isfinite(float(row["gain"])) and math.isfinite(
                float(row["lower"])
            )
            assert (float(row["lower"]) > 0) == bool(int(row["detect"]))
            assert row["recover"] in (("",) if key[0] == "strict" else ("0", "1"))
            unique[key] = row
    return unique


def digest(rows, case, n, d, count):
    selected = [rows[case, n, d, r] for r in range(count)]
    assert len({int(x["seed"]) for x in selected}) == count
    assert all(
        x["seed"] == rows[case, n, 64, i]["seed"] for i, x in enumerate(selected)
    )
    assert all(float(x["tau"]) == TAU[case] for x in selected)
    gains = [float(z["gain"]) for z in selected]
    z = dict(
        condition=case,
        tau=TAU[case],
        calibration64=GAIN64[case],
        n=n,
        d=d,
        runs=count,
        mean_gain=statistics.mean(gains),
        sd_gain=statistics.stdev(gains),
    )
    for metric in ("detect", "recover"):
        if metric == "recover" and case == "strict":
            k = lo = hi = ""
        else:
            k = sum(int(row[metric]) for row in selected)
            lo, hi = ci(k, count)
        z.update({metric: k, metric + "_lo": lo, metric + "_hi": hi})
    z["detected_and_recovered"] = (
        sum(int(row["detect"]) * int(row["recover"]) for row in selected)
        if case != "strict"
        else ""
    )
    return z


def metric(z, key):
    if z[key] == "":
        return "---"
    k = z[key]
    return rf"${k}\,[{100 * z[key + '_lo']:.2f},{100 * z[key + '_hi']:.2f}]$"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=int, default=100)
    p.add_argument("--cases", nargs="+", choices=list(TAU), default=list(TAU))
    p.add_argument("--file", type=Path, default=Path("sensitivity_runs.csv"))
    p.add_argument("--prefix", default="")
    args = p.parse_args()
    data = readrows(args.file)
    out, output, check = [], [], []
    for case in args.cases:
        for n in (181, 1828):
            for d in (64, 768):
                z = digest(data, case, n, d, args.runs)
                first = 40 if case == "strict" else 20
                if d == 64 and args.runs >= first:
                    base = digest(data, case, n, d, first)
                    k, h = PUBLISHED[case][n]
                    match = (base["detect"], base["recover"]) == (k, h)
                    check.append(
                        dict(
                            condition=case,
                            n=n,
                            first=first,
                            published_detect=k,
                            rerun_detect=base["detect"],
                            published_both=h,
                            rerun_both=base["recover"],
                            match=match,
                        )
                    )
                    if not match:
                        print("Check numerical sensitivity for", case, n, check[-1])
                out.append(z)
                if d == 64:
                    label = rf"${TAU[case]:.2f}$" if case != "strict" else "Control"
                    if n == 181:
                        output.append(r"\midrule")
                else:
                    label = ""
                label_n = f"{n:,}" if d == 64 else ""
                output.append(
                    rf"{label} & {label_n} & {d} & ${z['mean_gain']:+.5f}$ & "
                    rf"{metric(z, 'detect')} & {metric(z, 'recover')} \\"
                )
    for name, entries in [("sensitivity_summary", out), ("seed_check", check)]:
        if not entries:
            continue
        with open(args.prefix + name + ".csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=entries[0].keys())
            w.writeheader()
            w.writerows(entries)
    for z in out:
        print(
            z["condition"],
            z["n"],
            z["d"],
            z["runs"],
            "mean",
            round(z["mean_gain"], 5),
            "det",
            z["detect"],
            "rec",
            z["recover"],
            "joint",
            z["detected_and_recovered"],
        )
    Path(args.prefix + "body.tex").write_text("\n".join(output) + "\n")


if __name__ == "__main__":
    main()
