"""Fold-local WAM weights trained with the authors' four stand-alone classifiers."""

import hashlib

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch import nn


def standardize_hsf(raw, train):
    # Position/count, pitch and cepstral statistics have different native units.
    data = raw[train].astype(np.float64)
    sd = data.std(0)
    sd[sd < 1e-6] = 1
    scaled = (raw - data.mean(0)) / sd
    assert np.isfinite(scaled).all()
    return torch.tensor(scaled.clip(-12, 12), dtype=torch.float32, device="cuda")


def metrics(y, pred):
    return [
        accuracy_score(y, pred),
        precision_score(y, pred, zero_division=0),
        recall_score(y, pred, zero_division=0),
        f1_score(y, pred, average="macro", zero_division=0),
        f1_score(y, pred, average="weighted", zero_division=0),
    ]


def branch_predictions(branch, views, palette, hsf, labels, train, val, seed):
    from CustomModel_IMGT import CustomModel as ImageClassifier
    from CustomModel_NMT import CustomModel as NumericClassifier

    torch.manual_seed(seed)
    model = (
        ImageClassifier(4) if branch < 3 else NumericClassifier(4, hsf.shape[1])
    ).cuda()
    if branch == 3:
        model.activation1 = nn.Sigmoid()
        model.activation2 = nn.Sigmoid()
    y = torch.as_tensor(labels, dtype=torch.float32, device="cuda")
    pos = float(labels[train].sum())
    assert 0 < pos < len(train) and len(set(labels[val])) == 2
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor((len(train) - pos) / pos, device="cuda")
    )
    opt = torch.optim.SGD(model.parameters(), lr=0.001)
    gen = torch.Generator().manual_seed(seed)

    def forward(ix):
        x = (
            hsf[ix]
            if branch == 3
            else palette[branch][views[ix, branch].long()]
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(x).float().ravel()

    best = float("inf")
    for epoch in range(12):
        model.train()
        order = train[torch.randperm(len(train), generator=gen).numpy()]
        for ix in np.array_split(order, int(np.ceil(len(train) / 32))):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(forward(ix), y[ix])
            loss.backward()
            opt.step()
        model.eval()
        with torch.inference_mode():
            scores = torch.cat(
                [forward(ix) for ix in np.array_split(val, int(np.ceil(len(val) / 32)))]
            )
            validation = loss_fn(scores, y[val]).item()
            if validation < best:
                best = validation
                best_epoch = epoch
                outputs = scores.cpu().numpy()
        if epoch - best_epoch >= 3:
            break
    assert np.isfinite(outputs).all()
    return outputs


def weights(source, views, palette, hsf, labels, train, val, seed, path):
    if path.exists():
        with np.load(path) as saved:
            assert np.array_equal(saved["train"], train) and np.array_equal(
                saved["val"], val
            )
            return saved["weights"]
    expected = {
        "IMGT": "c77f74bcb216a060165e64fc885a4b2495cfb5b6013aa0f35a3a8d100ff734e1",
        "NMT": "76055e9590dd3367ad5cc4446a7448622402599b86753314573306ea031e4cb1",
    }
    for suffix, digest in expected.items():
        assert (
            hashlib.sha256(
                (source / "utils" / f"CustomModel_{suffix}.py").read_bytes()
            ).hexdigest()
            == digest
        )
    logits = np.stack(
        [
            branch_predictions(j, views, palette, hsf, labels, train, val, seed)
            for j in range(4)
        ]
    )
    performances = np.array([metrics(labels[val], z > 0) for z in logits])
    scores = performances @ np.array([0.5, 0.1, 0.1, 0.1, 0.1])
    w = scores / scores.sum()
    assert np.all(w > 0) and np.isclose(w.sum(), 1)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp, train=train, val=val, metrics=performances, weights=w, logits=logits
    )
    tmp.replace(path)
    print(path.stem, w.round(5).tolist(), flush=True)
    return w
