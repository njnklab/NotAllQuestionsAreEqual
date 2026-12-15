"""Train the HuBERT-ER–GRU adapter on cached participant speech windows."""

import argparse
import ast
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from torch import nn


def people(root, cohort):
    records = json.loads((root / "outputs/cache/development.json").read_text())
    tag = {"edaic": "E-DAIC", "sentic": "SENTIC"}[cohort]
    return [
        r
        for split in ("train", "val")
        for r in records
        if r["split"] == split and r["corpus"] == tag
    ]


def source_symbol(path, names, env):
    nodes = [
        n
        for n in ast.parse(path.read_text(encoding="utf-8-sig")).body
        if getattr(n, "name", None) in names
    ]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(nodes, type_ignores=[]), str(path), "exec"), env)
    return [env[name] for name in names]


def build_template(source):
    (cls,) = source_symbol(
        source / "gomez/modeling.py", ["GRUModel"], {"torch": torch, "nn": nn}
    )
    return lambda out, _: cls(768, 64, out, 1, False)


def segments(root, source, method, key, records):
    blocks, owners = [], []
    (make_windows,) = source_symbol(
        source / "gomez/context_windows.py", ["create_context_windows"], {"np": np}
    )
    w, hop = (20, 10) if key == "edaic" else (5, 2)
    n_short = 0
    for i, r in enumerate(records):
        with np.load(
            root / "outputs/cache" / f"{method}_{key}" / f"row_{i:04}.npz"
        ) as f:
            assert f["subject_id"].item() == str(r["subject_id"])
            x = f["x"]
        if method == "gomez":
            if len(x) < w:
                n_short += 1
                x = np.pad(x, ((0, w - len(x)), (0, 0)), mode="edge")
            x = make_windows(x, w, hop)
        blocks.append(x)
        owners.extend([i] * len(x))
    print("Participants with fewer than the context window:", n_short, flush=True)
    return torch.from_numpy(np.concatenate(blocks)), np.asarray(owners)


def fit_predict(build, method, x, owner, y, tr, ev, direct, seed, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build(y.shape[1] if direct else 1, len(tr)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.0001)
    model.train()
    epochs, bs = (30, 128)
    labels = y if direct else y.mean(axis=1, keepdims=True)
    labels = torch.from_numpy(labels.astype("float32")).to(device)
    tr_ix = np.flatnonzero(np.isin(owner, tr))
    counts = np.bincount(owner, minlength=len(y))
    int(np.ceil(len(tr_ix) / bs))
    for epoch in range(epochs):
        order = rng.permutation(tr_ix)
        for step, start in enumerate(range(0, len(order), bs)):
            batch = order[start : start + bs]
            if len(batch) == 1:
                batch = np.append(batch, order[0])
            rows = owner[batch]
            inputs = x[batch].to(device)
            w = torch.tensor(1 / counts[rows], dtype=torch.float32, device=device)
            output = model(inputs)
            err = (output - labels[rows]).square().mean(dim=1)
            loss = (w * err).sum() / w.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    model.eval()
    ev_ix = np.flatnonzero(np.isin(owner, ev))
    output = []
    with torch.inference_mode():
        for subset in np.array_split(ev_ix, max(1, int(np.ceil(len(ev_ix) / 128)))):
            res = model(x[subset].to(device))
            output.append(res.cpu().numpy())
    all_pred = np.concatenate(output)
    return np.stack([all_pred[owner[ev_ix] == i].mean(axis=0) for i in ev])


def main(a):
    import score_routes as scorer

    records = people(a.root, a.key)
    with np.load(a.work / "inputs" / f"{a.key}.npz") as f:
        y, fold = f["y"].astype(float), f["fold"]
    assert np.array_equal(y, [r["items"] for r in records])
    x, owner = segments(a.root, a.source, a.method, a.key, records)
    build = build_template(a.source)
    n, j = y.shape
    out = a.work / "fits" / (a.method + "_" + a.key)
    out.mkdir(parents=True, exist_ok=True)
    s, d, inner = np.full(n, np.nan), np.full((n, j), np.nan), np.full((5, n), np.nan)
    for k in range(5):
        tr, ev = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        save = out / f"fold_{k}.npz"
        if not save.is_file():

            def fit(train, test, is_direct, seed):
                return fit_predict(
                    build, a.method, x, owner, y, train, test, is_direct, seed, a.device
                )

            direct = fit(tr, ev, True, 100 + k)
            scalar = fit(tr, ev, False, 100 + k).ravel() * j
            sub = np.full(n, np.nan)
            strat = np.digitize(y[tr].sum(1), [1, 5, 10])
            cv = StratifiedKFold(3, shuffle=True, random_state=100 + k)
            for h, (itr, iev) in enumerate(cv.split(tr, strat)):
                sub[tr[iev]] = (
                    fit(tr[itr], tr[iev], False, 330 + 10 * k + h).ravel() * j
                )
            temp = save.with_suffix(".tmp.npz")
            np.savez(temp, d=direct, s=scalar, inner=sub)
            temp.replace(save)
        with np.load(save) as f:
            s[ev], d[ev], inner[k] = f["s"], f["d"], f["inner"]
        print(a.method, a.key, "completed fold", k + 1, flush=True)
    assert np.isfinite(s).all() and np.isfinite(d).all()
    assert np.array_equal(np.isfinite(inner), np.arange(5)[:, None] != fold[None])
    np.savez_compressed(
        a.work / "preds" / f"{a.key}_{a.method}.npz",
        s_oof=s,
        direct_oof=d,
        s_inner=inner,
    )
    scorer.score(a.work, a.key, a.method, scorer.load_archive(a.root))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["root", "source", "work"]:
        p.add_argument(name, type=Path)
    p.add_argument("method", choices=["gomez"])
    p.add_argument("key", choices=["edaic", "sentic"])
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    torch.set_num_threads(2)
    main(a)
