"""Transfer a frozen, independently trained DALF encoder to both PHQ routes."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from model import build_model
from sklearn.model_selection import StratifiedKFold
from torch import nn


def encode(run, key, rows):
    sha = json.loads((run / "source_training.json").read_text())["checkpoint_sha256"]
    weights = run / "modma_dalf_epoch50.pt"
    assert hashlib.sha256(weights.read_bytes()).hexdigest() == sha
    directory = run / "features" / sha / key
    directory.mkdir(exist_ok=True, parents=True)
    model = build_model(run / "upstream").cuda()
    model.load_state_dict(
        torch.load(weights, map_location="cpu", weights_only=True), strict=True
    )
    model.ResNet.fc = nn.Identity()
    model.eval()
    count = 0
    for start in range(0, len(rows), 8):
        batch = rows[start : start + 8]
        waves, lengths, ids = [], [], []
        for i, row in enumerate(batch, start):
            output = directory / f"row_{i:04}.npy"
            if output.exists():
                continue
            with np.load(
                run / "cache" / key / f"row_{i:04}.npz", allow_pickle=False
            ) as data:
                x, t = data["x"], data["lengths"]
                assert data["subject_id"].item() == str(row["subject_id"])
                assert x.shape == (len(t), 96000) and np.isfinite(x).all()
                assert len(t) > 0 and np.all((t > 0) & (t <= 96000))
                assert np.all(t[:-1] == 96000)
            waves.append(x)
            lengths.append(t)
            ids.append(i)
        if waves:
            windows = np.concatenate(waves)
            del waves
            features = []
            with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
                for pos in range(0, len(windows), 16):
                    pred = model(
                        torch.from_numpy(windows[pos : pos + 16]).cuda().float()
                    ).float()
                    features.append(pred.cpu().numpy())
            features = np.concatenate(features)
            assert features.shape == (len(windows), 128) and np.isfinite(features).all()
            j = 0
            for i, t in zip(ids, lengths):
                avg = np.average(features[j : j + len(t)], axis=0, weights=t)
                tmp = directory / f"row_{i:04}.tmp.npy"
                np.save(tmp, avg.astype(np.float32))
                tmp.replace(directory / f"row_{i:04}.npy")
                j += len(t)
            assert j == len(features)
            count += j
        if start % 160 == 0:
            print(
                key,
                "encoded",
                min(start + 8, len(rows)),
                "/",
                len(rows),
                "new windows",
                count,
                flush=True,
            )
    print(key, "new windows processed", count, flush=True)
    return directory


def fit_head(features, target, train, evaluate, seed):
    # Regression parameters and both standardizations are learned only on 'train'.
    center = features[train].mean(0)
    scale = features[train].std(0).clamp_min(1e-4)
    x = (features[train] - center) / scale
    y = target[train]
    mean = y.mean(0)
    std = y.std(0, unbiased=False).clamp_min(1e-5)
    y = (y - mean) / std
    torch.manual_seed(seed)
    head = nn.Linear(128, y.shape[1])
    opt = torch.optim.Adam(
        head.parameters(), lr=0.0005, betas=(0.9, 0.99), weight_decay=0.001
    )
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=10, gamma=0.9)
    rng = torch.Generator().manual_seed(seed)
    for _ in range(50):
        for ids in torch.randperm(len(train), generator=rng).split(32):
            opt.zero_grad(set_to_none=True)
            nn.functional.mse_loss(head(x[ids]), y[ids]).backward()
            opt.step()
        scheduler.step()
    with torch.inference_mode():
        return (head((features[evaluate] - center) / scale) * std + mean).numpy()


def evaluate(run, repo, paired, key):
    import score_routes

    tag = {"edaic": "E-DAIC", "sentic": "SENTIC"}[key]
    people = json.loads((repo / "outputs/cache/development.json").read_text())
    rows = [
        r
        for s in ("train", "val")
        for r in people
        if r["corpus"] == tag and r["split"] == s
    ]
    with np.load(paired / "inputs" / f"{key}.npz") as inp:
        y = inp["y"].astype("float32")
        fold = inp["fold"]
    assert np.array_equal(y, [r["items"] for r in rows])
    feature_dir = encode(run, key, rows)
    x = torch.from_numpy(
        np.stack([np.load(feature_dir / f"row_{i:04}.npy") for i in range(len(y))])
    )
    assert x.shape == (len(y), 128) and x.isfinite().all() and x.std(0).max() > 0.001
    target = torch.from_numpy(y)
    total = target.mean(1, keepdim=True)
    n, j = y.shape
    direct = np.full((n, j), np.nan)
    outer = np.full(n, np.nan)
    inner = np.full((5, n), np.nan)
    for k in range(5):
        tr, ev = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        direct[ev] = fit_head(x, target, tr, ev, 100 + k)
        outer[ev] = j * fit_head(x, total, tr, ev, 100 + k).ravel()
        split = StratifiedKFold(3, shuffle=True, random_state=100 + k)
        for h, (train, test) in enumerate(
            split.split(tr, np.digitize(y[tr].sum(1), [1, 5, 10]))
        ):
            inner[k, tr[test]] = (
                j * fit_head(x, total, tr[train], tr[test], 330 + 10 * k + h).ravel()
            )
        print(key, "fit outer fold", k + 1, flush=True)
    assert np.isfinite(direct).all() and np.isfinite(outer).all()
    assert np.array_equal(np.isfinite(inner), fold[None, :] != np.arange(5)[:, None])
    name = paired / "preds" / f"{key}_dalf.npz"
    tmp = name.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, s_oof=outer, direct_oof=direct, s_inner=inner)
    tmp.replace(name)
    score_routes.score(paired, key, "dalf", score_routes.load_archive(repo))
    info = {"cohort": tag, "n": n, "items": j, "embedding_dimensions": x.shape[1]}
    with np.load(paired / "results" / f"{key}_dalf_errors.npz") as err:
        info["rmse_direct"] = float(np.sqrt(err["direct"].mean()))
        info["rmse_total_only"] = float(np.sqrt(err["total_only"].mean()))
        info["delta"] = info["rmse_direct"] - info["rmse_total_only"]
        info["fold_deltas"] = [
            float(
                np.sqrt(err["direct"][fold == k].mean())
                - np.sqrt(err["total_only"][fold == k].mean())
            )
            for k in range(5)
        ]
    (run / f"{key}_metrics.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(2)
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["run", "repo", "paired"]:
        p.add_argument(name, type=Path)
    p.add_argument("cohort", choices=["edaic", "sentic"])
    args = p.parse_args()
    evaluate(args.run, args.repo, args.paired, args.cohort)
