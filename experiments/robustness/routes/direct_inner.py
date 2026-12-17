"""Generate the additional three-fold direct forecasts for route_checks.py.

Call one adapter per process to isolate upstream imports. The paired workflow
must already have prepared row-aligned features, folds and s_inner forecasts.
Only load authorised, trusted local upstream code and data.
"""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import numpy as np
from sklearn.model_selection import StratifiedKFold

ADAPTERS = {
    "ridge": "routes/fit_linear.py",
    "yu_2025": "adapters/emotionally_rich/fit.py",
    "gabor": "adapters/gaborformer/fit.py",
    "amast": "adapters/amast/transfer.py",
    "star": "adapters/published_audio/fit_frames.py",
    "cfrafn": "adapters/cfrafn/fit.py",
    "pdream": "adapters/pdream/fit_pdream.py",
    "gomez": "adapters/hubert_gru/fit.py",
    "abafnet_full": "adapters/abafnet/fit.py",
    "dalf": "adapters/dalf/transfer.py",
}


def adapter(args):
    path = args.experiments_dir / ADAPTERS[args.method]
    if not path.is_file():
        raise FileNotFoundError(
            "Set --experiments-dir to the public experiments directory"
        )
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("inner_" + args.method, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare(args, inp, y, scratch):
    """Return a direct-only fit using the adapter's inner scalar seed policy."""
    m = adapter(args)
    method = args.method
    key = args.cohort
    cache = args.cache
    n = len(y)
    if method == "ridge":
        x = inp["X"].astype(float)
        return lambda tr, ev, f, k: m.predict(x, y, tr, ev, "ridge", False)[1]
    if method == "yu_2025":
        rows = []
        digits = 3 if key == "edaic" else 4
        for i in range(n):
            with np.load(cache / f"row_{i:0{digits}d}.npz", allow_pickle=False) as d:
                durations = np.diff(d["times"], axis=1).ravel()
                rows.append(m.icas_select(args.source, d["E"], d["A"], durations)[0])
        x = np.stack(rows)
        assert x.shape == (n, 2048) and np.isfinite(x).all()
        elm = m.import_file("elm", args.source / "elm_kernel.py").ELM
        return lambda tr, ev, f, k: m.predict(x, y, tr, ev, elm, 10)
    import torch

    torch.set_num_threads({"pdream": 3, "amast": 2, "abafnet_full": 2}.get(method, 1))

    def bank(folder):
        return np.stack(
            [np.load(folder / f"row_{i:04}.npy", allow_pickle=False) for i in range(n)]
        )

    if method == "amast":
        x = bank(cache)
        assert x.shape == (n, 768) and np.isfinite(x).all()
        return lambda tr, ev, f, k: m.fit_head(x, y, tr, ev, 8001 + 3 * f + k)
    if method == "dalf":
        x = torch.from_numpy(bank(cache))
        assert x.shape == (n, 128) and x.isfinite().all()
        target = torch.from_numpy(y.astype("float32"))
        return lambda tr, ev, f, k: m.fit_head(x, target, tr, ev, 330 + 10 * f + k)
    if method == "gomez":
        records = m.people(args.root, key)
        assert np.array_equal(y, [r["items"] for r in records])
        x, owner = m.segments(args.root, args.source, method, key, records)
        build = m.build_template(args.source)
        target = y.astype(float)
        return lambda tr, ev, f, k: m.fit_predict(
            build, method, x, owner, target, tr, ev, True, 330 + 10 * f + k, args.device
        )
    if method == "pdream":
        manifest = json.loads(
            (args.root / "outputs/cache/development.json").read_text()
        )
        label = {"edaic": "E-DAIC", "sentic": "SENTIC"}[key]
        records = [
            r
            for s in ("train", "val")
            for r in manifest
            if r["corpus"] == label and r["split"] == s
        ]
        assert np.array_equal(y, [r["items"] for r in records])
        rows = []
        for i, r in enumerate(records):
            with np.load(cache / key / f"row_{i:04}.npz", allow_pickle=False) as d:
                assert d["id"].item() == str(r["subject_id"])
                rows.append(d["X"])
        counts = np.asarray([len(z) for z in rows])
        owner = np.repeat(np.arange(n), counts)
        means = np.stack([z.mean(0) for z in rows])
        x = np.concatenate(rows)
        assert x.dtype == np.float32 and np.isfinite(x).all()
        return lambda tr, ev, f, k: m.predict(
            x, owner, counts, means, y, tr, ev, 42 + f
        )
    if method == "cfrafn":
        torch.set_num_threads(4 if args.device == "cpu" else 1)
        cls, weights = m.load_source(args)
        e = np.empty((n, 6, 88), dtype=np.float32)
        v = np.empty((n, 6, 128), dtype=np.float32)
        for i in range(n):
            with np.load(
                cache / "features" / f"{key}_{i:04}.npz", allow_pickle=False
            ) as row:
                e[i], v[i] = row["ege"], row["vgg"]
        assert np.isfinite(e).all() and np.isfinite(v).all()
        return lambda tr, ev, f, k: m.fit(
            args,
            cls,
            weights,
            e,
            v,
            y,
            tr,
            ev,
            1101 + 10 * f + k,
            False,
            scratch / f"f{f}_{k}.npz",
        )
    if method == "star":
        ids = np.load(cache / f"{key}_index.npy", allow_pickle=False)
        assert len(ids) == n
        rows = []
        for row in ids:
            with np.load(cache / key / f"{row}.npz", allow_pickle=False) as d:
                rows.append(d["star"])
        x = torch.as_tensor(np.stack(rows))
        return lambda tr, ev, f, k: m.fit(
            cache, x, y, tr, ev, "star", 42 + f, args.epochs, torch.device("cuda")
        )
    torch.set_float32_matmul_precision("high")
    if method == "gabor":
        torch.backends.cudnn.benchmark = True
        cls = m.check_source(args.source)
        x = np.stack(
            [np.load(cache / f"{key}_{i:04}.npy", allow_pickle=False) for i in range(n)]
        )
        assert x.shape == (n, 110) and np.isfinite(x).all()
        return lambda tr, ev, f, k: m.fit(
            cls, x, y, tr, ev, 1101 + 10 * f + k, False, scratch / f"f{f}_{k}.npz"
        )
    if method == "abafnet_full":
        torch.backends.cudnn.benchmark = False
        author = m.load_author(args.source)
        u = np.linspace(0, 1, 256)[:, None]
        blue = np.array([31, 119, 180]) / 255
        magma = m.mpl.colormaps["magma"](u[:, 0])[:, :3]
        palette = torch.as_tensor(
            np.stack((1 - u + u * blue, magma, magma)),
            device="cuda",
            dtype=torch.float32,
        )
        views = torch.from_numpy(bank(cache / key)).cuda()
        hsf = bank(cache / (key + "_hsf"))
        assert hsf.shape == (n, 6552) and np.isfinite(hsf).all()
        # Reuse the scalar training-fold weights, including their validation split.
        # run_one also checks these row indices against its own training split.
        for f in range(5):
            for k in range(3):
                old = args.wam_dir / f"{key}_f{f}_wam_inner{k}.npz"
                with np.load(old, allow_pickle=False) as weights:
                    w = weights["weights"]
                    assert w.shape == (4,) and (w > 0).all() and np.isclose(w.sum(), 1)
                    np.savez_compressed(
                        scratch / f"f{f}_wam_{k}.npz",
                        weights=w,
                        train=weights["train"],
                        val=weights["val"],
                    )
        return lambda tr, ev, f, k: m.run_one(
            author,
            views,
            palette,
            y,
            tr,
            ev,
            42 + f,
            False,
            scratch / f"f{f}_{k}.npz",
            hsf,
            args.source,
        )
    raise ValueError(method)


def crossfit(y, fold, fit):
    n, j = y.shape
    out = np.full((5, n, j), np.nan)
    for f in range(5):
        pool = np.flatnonzero(fold != f)
        strata = np.digitize(y[pool].sum(1), [1, 5, 10])
        cv = StratifiedKFold(3, shuffle=True, random_state=100 + f)
        for k, (train, test) in enumerate(cv.split(pool, strata)):
            tr, ev = pool[train], pool[test]
            assert not np.intersect1d(tr, ev).size
            assert np.isnan(out[f, ev]).all()
            pred = fit(tr, ev, f, k)
            if pred.shape != (len(ev), j) or not np.isfinite(pred).all():
                raise ValueError("Invalid inner direct estimates")
            out[f, ev] = pred
        assert np.isnan(out[f, fold == f]).all() and np.isfinite(out[f, pool]).all()
        print("Completed outer training fold", f + 1, flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--experiments-dir", type=Path, default=Path(__file__).resolve().parents[2]
    )
    p.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Private workspace containing outputs/paired",
    )
    p.add_argument(
        "--source", type=Path, help="Trusted upstream checkout for the selected adapter"
    )
    p.add_argument(
        "--cache", type=Path, help="Prepared inputs specific to the selected adapter"
    )
    p.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda",
        help="Device for cfrafn and gomez",
    )
    p.add_argument("--wam-dir", type=Path, help="ABAFnet scalar fits_four folder")
    p.add_argument("--epochs", type=int, default=15, help="StaRPENet training epochs")
    p.add_argument("cohort", choices=["edaic", "sentic"])
    p.add_argument("method", choices=sorted(ADAPTERS))
    args = p.parse_args()
    if args.method not in {"ridge", "gomez"} and not args.cache:
        p.error("Supply --cache for this method")
    if (
        args.method in {"yu_2025", "gabor", "cfrafn", "abafnet_full", "gomez"}
        and not args.source
    ):
        p.error("Supply --source for this method")
    if args.method == "abafnet_full" and not args.wam_dir:
        p.error("Supply --wam-dir pointing to the scalar fits_four folder")
    if not __debug__:
        p.error("Run with assertions enabled")
    os.umask(0o077)
    paired = args.root / "outputs/paired"
    dest = paired / "inner" / f"{args.cohort}_{args.method}.npz"
    if dest.exists():
        raise FileExistsError("Existing direct_inner archive retained")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with (
        TemporaryDirectory(dir=dest.parent) as tmp,
        np.load(paired / "inputs" / (args.cohort + ".npz"), allow_pickle=False) as inp,
    ):
        y, fold = inp["y"], inp["fold"]
        assert (
            y.shape[1] == {"edaic": 8, "sentic": 9}[args.cohort]
            and np.isin(y, [0, 1, 2, 3]).all()
        )
        assert fold.shape == (len(y),) and set(fold) == set(range(5))
        with np.load(paired / "preds" / dest.name, allow_pickle=False) as outer:
            assert outer["direct_oof"].shape == y.shape
            assert np.array_equal(
                np.isfinite(outer["s_inner"]), np.arange(5)[:, None] != fold[None, :]
            )
        fit = prepare(args, inp, y, Path(tmp))
        out = crossfit(y, fold, fit)
        path = Path(tmp) / "result.npz"
        np.savez_compressed(path, direct_inner=out)
        os.link(path, dest)


if __name__ == "__main__":
    main()
