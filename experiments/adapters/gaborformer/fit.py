"""Retrain the upstream Gaborformer MODMA regression configuration on SENSE cohorts."""

import argparse
import hashlib
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import MinMaxScaler
from torch import nn

MODELSHA = "fa38a8422290cf701c770d7a71b0c3b9161531f837752c647ae8e9c97fc47d86"
ATTNSHA = "1418504f805bcfae6748e571486096b92d110d33e866ac6efb1643abca731f61"
FEATURESHA = "93ce152341d781a102c4164839b5122e7478fa125cf010e7b657c3e28b546d61"
COHORTS = {"edaic": ("E-DAIC", 213), "sentic": ("SENTIC", 4134)}
MODEL = "Gaborformer (2026, MODMA feature set)"


def check_source(source):
    for suffix, expected in [
        ("model/gaborformer.py", MODELSHA),
        ("conformer/conformer.py", ATTNSHA),
        ("feature csv/selected_features.csv", FEATURESHA),
    ]:
        with (source / suffix).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == expected, suffix
    sys.path.insert(0, str(source))
    from model.gaborformer import gaborformer

    return gaborformer


def fit(gaborformer, x, labels, tr, ev, seed, scalar, out):
    if out.is_file():
        with np.load(out) as existing:
            assert (
                np.array_equal(existing["idx"], ev)
                and np.isfinite(existing["pred"]).all()
            )
            return existing["pred"]
    assert not np.intersect1d(tr, ev).size
    fit_idx, val_idx = train_test_split(
        tr,
        test_size=0.2,
        random_state=seed,
        stratify=np.digitize(labels[tr].sum(axis=1), [1, 5, 10]),
    )
    scaler = MinMaxScaler().fit(x[fit_idx])
    data = torch.tensor(
        scaler.transform(x), dtype=torch.float32, device="cuda"
    ).unsqueeze(1)
    target_np = labels.mean(axis=1, keepdims=True) if scalar else labels
    target = torch.tensor(target_np, dtype=torch.float32, device="cuda")
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = gaborformer(
        dim=128,
        depth=3,
        dim_head=64,
        heads=8,
        ff_mult=4,
        conv_expansion_factor=2,
        conv_kernel_size=31,
        attn_dropout=0.1,
        ff_dropout=0.1,
        conv_dropout=0.1,
        conv_causal=False,
        sample_length=110,
        num_classes=target.shape[1],
    ).cuda()
    opt = torch.optim.Adam(model.parameters(), lr=0.0001, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", patience=5, factor=0.5
    )
    loss_fn = nn.SmoothL1Loss()
    # Both routes get the same sample permutations, independent of the dimensionality of the head.
    shuffle = torch.Generator(device="cuda").manual_seed(seed + 1)
    torch.manual_seed(seed + 2)
    checkpoint = out.with_suffix(".pth")
    epoch = 0
    if checkpoint.is_file():
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        assert np.array_equal(state["fit_idx"], fit_idx) and np.array_equal(
            state["ev"], ev
        )
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        shuffle.set_state(state["generator"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        epoch = state["epochs"]
        del state
    tr_t = torch.tensor(fit_idx, dtype=torch.long, device="cuda")
    va_t = torch.tensor(val_idx, dtype=torch.long, device="cuda")

    def forward(idx):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            output = model(data[idx])[0]
        return output.float()

    for epoch0 in range(epoch, 50):
        model.train()
        for selected in torch.randperm(
            len(tr_t), device="cuda", generator=shuffle
        ).split(32):
            indices = tr_t[selected]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(forward(indices), target[indices])
            loss.backward()
            opt.step()
        model.eval()
        with torch.inference_mode():
            val_loss = (
                torch.stack(
                    [loss_fn(forward(idx), target[idx]) for idx in va_t.split(32)]
                )
                .mean()
                .item()
            )
        if not np.isfinite(val_loss):
            raise ValueError(
                f"non-finite validation loss in {out.name} at epoch {epoch0 + 1}"
            )
        sched.step(val_loss)
        if (epoch0 + 1) % 5 == 0 or epoch0 == 0:
            state = dict(
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                scheduler=sched.state_dict(),
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(),
                generator=shuffle.get_state(),
                epochs=epoch0 + 1,
                fit_idx=fit_idx,
                ev=ev,
            )
            tmp = checkpoint.with_suffix(".tmp.pth")
            torch.save(state, tmp)
            os.replace(tmp, checkpoint)
            print(out.stem, epoch0 + 1, round(val_loss, 5), flush=True)
    model.eval()
    with torch.inference_mode():
        pred = (
            torch.cat(
                [forward(idx) for idx in torch.tensor(ev, device="cuda").split(32)]
            )
            .cpu()
            .numpy()
        )
    if scalar:
        pred = pred[:, 0] * labels.shape[1]
    assert np.isfinite(pred).all()
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp, pred=pred, idx=ev, fit_idx=fit_idx, valid_idx=val_idx, seed=seed
    )
    os.replace(tmp, out)
    checkpoint.unlink(missing_ok=True)
    return pred


def run(args):
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    gabor = check_source(args.source)
    for cohort, (full, n) in COHORTS.items():
        with np.load(args.base / "inputs" / f"{cohort}.npz") as data:
            y, fold = data["y"], data["fold"]
        files = [args.cache / f"{cohort}_{i:04}.npy" for i in range(n)]
        if not all(f.exists() for f in files):
            raise FileNotFoundError("Prepare all local feature files first")
        x = np.stack([np.load(f) for f in files])
        assert x.shape == (n, 110) and np.isfinite(x).all()
        out = np.full(n, np.nan)
        direct = np.full(y.shape, np.nan)
        inner = np.full((5, n), np.nan)
        fits = args.work / "fits"
        fits.mkdir(exist_ok=True)
        for f in range(5):
            tr, ev = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
            prefix = f"{cohort}_f{f}"
            sd = 1100 + 10 * f
            out[ev] = fit(gabor, x, y, tr, ev, sd, True, fits / (prefix + "_total.npz"))
            direct[ev] = fit(
                gabor, x, y, tr, ev, sd, False, fits / (prefix + "_direct.npz")
            )
            splits = StratifiedKFold(3, shuffle=True, random_state=100 + f).split(
                tr, np.digitize(y[tr].sum(axis=1), [1, 5, 10])
            )
            for k, (itr, iev) in enumerate(splits):
                inner[f, tr[iev]] = fit(
                    gabor,
                    x,
                    y,
                    tr[itr],
                    tr[iev],
                    sd + k + 1,
                    True,
                    fits / (prefix + f"_inner{k}.npz"),
                )
        assert np.array_equal(np.isfinite(inner), fold[None] != np.arange(5)[:, None])
        assert np.isfinite(direct).all() and np.isfinite(out).all()
        np.savez_compressed(
            args.work / "preds" / f"{cohort}_gabor.npz",
            s_oof=out,
            direct_oof=direct,
            s_inner=inner,
        )
        score(args, cohort)


def score(args, cohort, model_key="gabor", model_name=MODEL):
    import score_routes

    score_routes.score(
        args.work, cohort, model_key, score_routes.load_archive(args.repo)
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "base", "cache", "work", "source"):
        ap.add_argument("--" + name, required=True, type=Path)
    args = ap.parse_args()
    os.umask(0o077)
    for name in ("preds", "results", "report"):
        (args.work / name).mkdir(exist_ok=True, parents=True)
    if not (args.work / "inputs").exists():
        (args.work / "inputs").symlink_to(
            (args.base / "inputs").resolve(), target_is_directory=True
        )
    run(args)
