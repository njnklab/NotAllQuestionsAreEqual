"""Apply frozen, MODMA-trained AMAST to the two SENSE development cohorts."""

import argparse
import gc
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold


def embedding(model, source, out):
    files = sorted(source.glob("row_*.npy"))
    assert len(files) == (213 if source.name == "edaic" else 4134)
    out.mkdir(exist_ok=True, parents=True)
    for i, p in enumerate(files):
        assert p.name == f"row_{i:04}.npy"
        dest = out / p.name
        if dest.exists():
            continue
        data = np.load(p, mmap_mode="r")
        sum_emb = np.zeros(768, dtype=np.float64)
        for k in range(0, len(data), 8):
            x = torch.tensor(data[k : k + 8], dtype=torch.float32, device="cuda")
            with torch.inference_mode():
                z = model((x + 4.27) / 9.14).float().cpu().numpy()
            assert z.shape == (len(x), 768) and np.isfinite(z).all()
            sum_emb += z.sum(0, dtype=np.float64)
        tmp = dest.with_suffix(".partial.npy")
        np.save(tmp, (sum_emb / len(data)).astype(np.float32))
        os.replace(tmp, dest)
        if (i + 1) % 100 == 0 or i + 1 == len(files):
            print(
                source.name, i + 1, "/", len(files), "participants encoded", flush=True
            )


def fit_head(x, y, tr, ev, seed):
    # Keep both regression routes independent. The scaler and optimizer only see tr.
    p = x.shape[1]
    d = y.shape[1]
    train_x = torch.from_numpy(x[tr])
    eval_x = torch.from_numpy(x[ev])
    target = torch.from_numpy(y[tr].astype(np.float32))
    center = target.mean(0)
    scale = target.std(0, unbiased=False).clamp(min=1e-6)
    target = (target - center) / scale
    torch.manual_seed(seed)
    model = torch.nn.Linear(p, d)
    opt = torch.optim.Adam(
        model.parameters(), lr=1e-4, weight_decay=5e-7, betas=(0.95, 0.999)
    )
    sched = torch.optim.lr_scheduler.MultiStepLR(
        opt, milestones=list(range(5, 26)), gamma=0.85
    )
    rng = torch.Generator().manual_seed(seed)
    for epoch in range(25):
        for batch in torch.randperm(len(tr), generator=rng).split(48):
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(train_x[batch]), target[batch])
            loss.backward()
            opt.step()
        sched.step()
    with torch.inference_mode():
        return (model(eval_x) * scale + center).numpy()


def evaluate(cohort, work, data, sense, score_dir):
    sys.path.insert(0, str(score_dir))
    import score_routes

    with np.load(work / "inputs" / f"{cohort}.npz") as inp:
        y, fold = inp["y"], inp["fold"]
    x = np.stack([np.load(data / f"row_{i:04}.npy") for i in range(len(y))])
    assert x.shape == (len(y), 768) and np.isfinite(x).all()
    direct = np.full(y.shape, np.nan)
    total = np.full(len(y), np.nan)
    inner = np.full((5, len(y)), np.nan)
    s = y.sum(1, keepdims=True)
    torch.set_num_threads(2)
    for f in range(5):
        tr, ev = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        seed = 7001 + f
        direct[ev] = fit_head(x, y, tr, ev, seed)
        total[ev] = fit_head(x, s, tr, ev, seed).ravel()
        cv = StratifiedKFold(3, shuffle=True, random_state=100 + f)
        for j, (aa, bb) in enumerate(cv.split(tr, np.digitize(s[tr, 0], [1, 5, 10]))):
            inner[f, tr[bb]] = fit_head(x, s, tr[aa], tr[bb], 8001 + 3 * f + j).ravel()
        assert np.isfinite(inner[f, tr]).all() and np.isnan(inner[f, ev]).all()
        print(cohort, "completed outer and inner fits", f + 1, flush=True)
    assert np.isfinite(direct).all() and np.isfinite(total).all()
    np.savez_compressed(
        work / "preds" / f"{cohort}_amast.npz",
        direct_oof=direct,
        s_oof=total,
        s_inner=inner,
    )
    mod = score_routes.load_archive(sense)
    score_routes.score(work, cohort, "amast", mod)
    with np.load(work / "results" / f"{cohort}_amast_errors.npz") as err:
        stats = {k: float(np.sqrt(err[k].mean())) for k in ["total_only", "direct"]}
        assert all(
            err[k].shape == (len(y),) and np.isfinite(err[k]).all() for k in stats
        )
    print(cohort, json.dumps(stats), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["cache", "checkpoint", "work", "scorer", "sense"]:
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--cohort", choices=["edaic", "sentic"], required=True)
    args = p.parse_args()
    os.umask(0o077)
    from models.amast_models import DiffASTModel

    model = DiffASTModel(
        label_dim=2, input_tdim=512, audioset_pretrain=False, imagenet_pretrain=False
    )
    model.load_state_dict(
        torch.load(args.checkpoint, weights_only=True, map_location="cpu"), strict=True
    )
    # Preserve the MODMA-trained classifier LayerNorm. Only its last linear map changes.
    model.mlp_head[1] = torch.nn.Identity()
    model.eval().cuda()
    out = args.cache / (args.cohort + "_features")
    embedding(model, args.cache / args.cohort, out)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    evaluate(args.cohort, args.work, out, args.sense, args.scorer)
