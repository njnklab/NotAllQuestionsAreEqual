"""Retrain the published CFRAFN fusion network on the two SENSE acoustic tasks."""

import argparse
import hashlib
import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch import nn

SIBLING = Path(__file__).resolve().parent.parent / "gaborformer/fit.py"
spec = importlib.util.spec_from_file_location("paired_scoring", SIBLING)
scoring = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scoring)
MODEL = "CFRAFN (2026, eGeMAPS + VGGish)"
WEIGHT_HASH = "63efca77932a9f38cefa8dedb2009545b6d1bb7e6c952d0b5a643d21bfbf0542"


def load_source(args):
    modelpath = args.source / "code/tools/model.py"
    with modelpath.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == WEIGHT_HASH
    spec = importlib.util.spec_from_file_location("cfrafn_upstream", modelpath)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.DEVICE = torch.device(args.device)
    pre = args.source / "result/preprocess"
    cols = (pre / "eGe_feature_cumul1.txt").read_text().splitlines()
    weights = (
        pd.read_csv(pre / "sorted_feature_importance.csv", index_col=0)
        .iloc[:, 0]
        .loc[cols]
    )
    assert len(weights) == 88 and weights.notna().all() and weights.min() >= 0
    return mod.CFRAFN, weights


def resample_then_fix_length(x, factor):
    dims = x.shape[1]
    length = int(dims * factor)
    coords = torch.linspace(0, dims - 1, length, device=x.device, dtype=x.dtype)[:dims]
    left = coords.floor().long()
    right = (left + 1).clamp_max(dims - 1)
    out = torch.lerp(x[:, left], x[:, right], coords - left)
    return nn.functional.pad(out, (0, dims - out.shape[1]))


def feature_aug(x, rng):
    # Vectorized implementation of the six equiprobable transformations in code/main.py.
    n, dims = x.shape
    choice = torch.randint(6, (n,), device=x.device, generator=rng)
    stretch = torch.randint(3, (n,), device=x.device, generator=rng)
    out = x.clone()
    noise = choice == 1
    out[noise] = x[noise] + 0.05 * torch.randn(
        x[noise].shape, device=x.device, generator=rng
    )
    shift = choice == 2
    out[shift] = nn.functional.pad(x[shift, :-2], (2, 0))
    for i, factor in enumerate((0.5, 1.5, 2.0)):
        idx = (choice == 3) & (stretch == i)
        out[idx] = resample_then_fix_length(x[idx], factor)
    out[choice == 4, dims // 2 :] = 0
    out[choice == 5, : dims // 2] = 0
    return out


def fit(args, cls, weights, e, v, y, tr, ev, seed, scalar, out):
    if out.is_file():
        with np.load(out) as f:
            assert np.array_equal(f["ev"], ev) and np.isfinite(f["pred"]).all()
            return f["pred"]
    assert not np.intersect1d(tr, ev).size
    a, b = train_test_split(
        tr,
        test_size=0.25,
        random_state=seed,
        stratify=np.digitize(y[tr].sum(axis=1), [1, 5, 10]),
    )
    # The original CDVset 6:2:2 train/validation/test allocation corresponds to 3:1 within development.
    target = y.mean(axis=1, keepdims=True) if scalar else y
    d = target.shape[1]

    def matrix(value):
        return torch.tensor(value, dtype=torch.float32, device=args.device)

    train_e, train_v = matrix(e[a].reshape(-1, 88)), matrix(v[a].reshape(-1, 128))
    train_y = matrix(np.repeat(target[a], 6, axis=0))
    valid_e, valid_v, valid_y = matrix(e[b, 0]), matrix(v[b, 0]), matrix(target[b])
    test_e, test_v = matrix(e[ev, 0]), matrix(v[ev, 0])
    torch.manual_seed(seed)
    net = cls(
        input_dim_eGeMAPS=88,
        input_dim_VGGish=128,
        feature_weights=weights,
        expansion=2,
        dropout=0.1,
        conv_out_channels=128,
        transformed_feature_dim=256,
        resblock_kernel_size=3,
        cls_dim=128,
    ).to(args.device)
    if not scalar:
        net.classifier[-2] = nn.Linear(128, d).to(args.device)
    torch.manual_seed(seed + 1)
    rng = torch.Generator(device=args.device).manual_seed(seed + 2)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0005, weight_decay=0.0002)
    best = float("inf")
    since = 0
    start = 0
    best_epoch = 0
    best_state = None
    checkpoint = out.with_suffix(".pth")
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        assert state["seed"] == seed and np.array_equal(state["ev"], ev)
        net.load_state_dict(state["net"])
        optimizer.load_state_dict(state["opt"])
        rng.set_state(state["rng"])
        torch.set_rng_state(state["cpu_rng"])
        if args.device == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
        best, best_epoch, since, start, best_state = (
            state["best"],
            state["best_epoch"],
            state["since"],
            state["epoch"],
            state["best_state"],
        )
        del state

    def predict(x, z):
        with torch.autocast(
            device_type=args.device, dtype=torch.bfloat16, enabled=args.device == "cuda"
        ):
            return net(x, z).float() * 3

    t = start - 1
    for t in range(start, 1000):
        net.train()
        optimizer.zero_grad(set_to_none=True)
        ae = feature_aug(train_e, rng)
        av = feature_aug(train_v, rng)
        loss = nn.functional.mse_loss(predict(ae, av), train_y)
        loss.backward()
        optimizer.step()
        net.eval()
        with torch.inference_mode():
            vl = nn.functional.mse_loss(predict(valid_e, valid_v), valid_y).item()
        if not np.isfinite(vl):
            raise ValueError(f"nonfinite validation error: {out.name}, epoch {t + 1}")
        if vl < best:
            best = vl
            best_epoch = t + 1
            since = 0
            best_state = {
                k: a.detach().cpu().clone() for k, a in net.state_dict().items()
            }
        else:
            since += 1
        if since >= 100:
            break
        if (t + 1) % 25 == 0 or t == 0:
            state = dict(
                net=net.state_dict(),
                opt=optimizer.state_dict(),
                rng=rng.get_state(),
                cpu_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state() if args.device == "cuda" else None,
                best=best,
                best_epoch=best_epoch,
                best_state=best_state,
                since=since,
                epoch=t + 1,
                seed=seed,
                ev=ev,
            )
            tmp = checkpoint.with_suffix(".tmp.pth")
            torch.save(state, tmp)
            os.replace(tmp, checkpoint)
            print(out.stem, t + 1, best_epoch, round(best, 5), flush=True)
    net.load_state_dict(best_state)
    net.eval()
    with torch.inference_mode():
        pred = predict(test_e, test_v).cpu().numpy()
    if scalar:
        pred = pred[:, 0] * y.shape[1]
    assert np.isfinite(pred).all()
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        pred=pred,
        ev=ev,
        fit_idx=a,
        val_idx=b,
        seed=seed,
        epochs=t + 1,
        best_epoch=best_epoch,
    )
    os.replace(tmp, out)
    checkpoint.unlink(missing_ok=True)
    return pred


def main(args):
    torch.set_num_threads(4 if args.device == "cpu" else 1)
    os.umask(0o077)
    for name in ("fits", "preds", "results", "report"):
        (args.work / name).mkdir(exist_ok=True, parents=True)
    if not (args.work / "inputs").exists():
        (args.work / "inputs").symlink_to(
            (args.base / "inputs").resolve(), target_is_directory=True
        )
    cls, weights = load_source(args)
    for cohort, (full, n) in scoring.COHORTS.items():
        files = [args.cache / "features" / f"{cohort}_{i:04}.npz" for i in range(n)]
        if not all(f.is_file() for f in files):
            raise FileNotFoundError("Prepare all local feature files first")
        with np.load(args.base / "inputs" / f"{cohort}.npz") as file:
            y, fold = file["y"], file["fold"]
        e = np.empty((n, 6, 88), dtype=np.float32)
        v = np.empty((n, 6, 128), dtype=np.float32)
        for i, f in enumerate(files):
            with np.load(f) as row:
                e[i], v[i] = row["ege"], row["vgg"]
        assert np.isfinite(e).all() and np.isfinite(v).all()
        direct = np.full(y.shape, np.nan)
        scalar = np.full(n, np.nan)
        inner = np.full((5, n), np.nan)
        for f in range(5):
            tr, ev = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
            name = cohort + f"_f{f}"
            seed = 1100 + 10 * f

            def arm(trows, erows, sd, one, label):
                return fit(
                    args,
                    cls,
                    weights,
                    e,
                    v,
                    y,
                    trows,
                    erows,
                    sd,
                    one,
                    args.work / "fits" / (name + "_" + label + ".npz"),
                )

            scalar[ev] = arm(tr, ev, seed, True, "total")
            direct[ev] = arm(tr, ev, seed, False, "direct")
            split = StratifiedKFold(3, shuffle=True, random_state=100 + f).split(
                tr, np.digitize(y[tr].sum(axis=1), [1, 5, 10])
            )
            for k, (itr, iev) in enumerate(split):
                inner[f, tr[iev]] = arm(
                    tr[itr], tr[iev], seed + k + 1, True, f"inner{k}"
                )
        assert np.array_equal(
            np.isfinite(inner), np.arange(5)[:, None] != fold[None, :]
        )
        assert np.isfinite(direct).all() and np.isfinite(scalar).all()
        np.savez_compressed(
            args.work / "preds" / f"{cohort}_cfrafn.npz",
            direct_oof=direct,
            s_oof=scalar,
            s_inner=inner,
        )
        scoring.score(args, cohort, "cfrafn", MODEL)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("repo", "base", "cache", "source", "work"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    main(p.parse_args())
