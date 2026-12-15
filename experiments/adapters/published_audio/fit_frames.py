"""Participant-held-out paired transfer of the StaRPENet acoustic backbone."""

import argparse
import importlib
import sys
from pathlib import Path
from time import monotonic
from types import MethodType

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.nn import functional as F


def patched_transformer(self, src):
    # The release calls nn.TransformerEncoder on its own RTransformerEncoderLayer.
    # Current PyTorch introspects self_attn from stock layers; directly apply
    # the same cloned custom layers, preserving all relative attention operations.
    h = self.maxpool(src[:, 0]).permute(2, 0, 1)
    h = self.pos_encoder(h)
    for layer in self.transformer_encoder.layers:
        h = layer(h)
    return h.mean(dim=0)


def build(root, name, outputs):
    if name == "star":
        sys.path.insert(0, str(root / "author/star"))
        Audio = importlib.import_module("model").Audio
        net = Audio(
            dict(
                num_classes=outputs,
                dropout=0.2,
                input_dim=40,
                heads=4,
                feedforward_dim=256,
                transformer_layers=2,
            )
        )
        net.transformerout.forward = MethodType(patched_transformer, net.transformerout)
        return nn.Sequential(net, nn.Sigmoid())
    raise ValueError("Expected star")


def get_x(X, indices, crop, device, name):
    batch = X[indices.cpu(), crop].to(device=device, dtype=torch.float32)
    return batch[:, None] if name == "star" else batch


def fit(root, X, Y, train, test, name, seed, epochs, device):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    outputs = Y.shape[1]
    model = build(root, name, outputs).to(device)
    size = 24
    opt = torch.optim.Adam(model.parameters(), lr=0.00141)
    target = torch.as_tensor(Y, dtype=torch.float32, device=device)
    for epoch in range(epochs):
        model.train()
        order = torch.as_tensor(rng.permutation(train))
        for batch in order.split(size):
            crop = rng.integers(0, 3, size=len(batch))
            xb = get_x(X, batch, crop, device, name)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=name == "star"):
                pred = 3 * model(xb)
            loss = F.mse_loss(pred.float(), target[batch.to(device)])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()
    preds = []
    with torch.inference_mode():
        for batch in torch.as_tensor(test).split(size):
            windows = []
            for crop in range(3):
                xb = get_x(X, batch, crop, device, name)
                with torch.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=name == "star"
                ):
                    windows.append(3 * model(xb).float())
            preds.append(torch.stack(windows).mean(0).cpu().numpy())
    result = np.concatenate(preds)
    assert np.isfinite(result).all()
    return result


def run(args):
    root, paired, cohort, name = args.root, args.paired, args.cohort, args.model
    ids = np.load(root / f"{cohort}_index.npy")
    with np.load(paired / f"inputs/{cohort}.npz") as d:
        y, fold = d["y"], d["fold"]
    n, j = y.shape
    store = root / f"fits_{name}_{cohort}"
    store.mkdir(exist_ok=True)
    features = []
    for i in ids:
        with np.load(root / cohort / f"{i}.npz") as entry:
            features.append(entry[name])
    X = torch.as_tensor(np.stack(features))
    del features
    assert len(X) == n
    s = y.sum(1)
    scalar = s[:, None] / j
    se = np.full(n, np.nan)
    direct = np.full((n, j), np.nan)
    inner = np.full((5, n), np.nan)
    for f in range(5):
        tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        jobs = [("direct", tr, te, y), ("scalar", tr, te, scalar)]
        strata = np.digitize(s[tr], [1, 5, 10])
        cv = StratifiedKFold(3, shuffle=True, random_state=100 + f)
        jobs.extend(
            (f"inner_{k}", tr[a], tr[b], scalar)
            for k, (a, b) in enumerate(cv.split(tr, strata))
        )
        for tag, train, test, target in jobs:
            path = store / f"epoch{args.epochs}_f{f}_{tag}.npz"
            if not path.exists():
                start = monotonic()
                p = fit(
                    root,
                    X,
                    target,
                    train,
                    test,
                    name,
                    42 + f,
                    args.epochs,
                    torch.device("cuda"),
                )
                tmp = path.with_suffix(".tmp.npz")
                np.savez_compressed(tmp, p=p, indices=test)
                tmp.replace(path)
                print(
                    name,
                    cohort,
                    "fold",
                    f + 1,
                    tag,
                    "seconds",
                    round(monotonic() - start, 2),
                    flush=True,
                )
            with np.load(path) as d:
                assert np.array_equal(d["indices"], test)
                p = d["p"]
                if tag == "scalar":
                    se[test] = p.ravel() * j
                elif tag == "direct":
                    direct[test] = p
                else:
                    inner[f, test] = p.ravel() * j
    assert np.isfinite(se).all() and np.isfinite(direct).all()
    assert np.array_equal(np.isfinite(inner), fold[None, :] != np.arange(5)[:, None])
    np.savez_compressed(
        paired / f"preds/{cohort}_{name}.npz",
        s_oof=se,
        direct_oof=direct,
        s_inner=inner,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("paired", type=Path)
    p.add_argument("cohort", choices=["edaic", "sentic"])
    p.add_argument("model", choices=["star"])
    p.add_argument("--epochs", type=int, default=15)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.19)
    run(args)
