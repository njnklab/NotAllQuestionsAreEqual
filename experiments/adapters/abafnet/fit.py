"""Refit the authors' DDT FusionModel independently in each cohort and scoring path."""

import argparse
import hashlib
import os
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch import nn

HASHES = {
    "FusionModel": "fd8c5be0fb297682c56256df817bf30f2dfe9cd7fa35fae45698acbd99b780a6",
    "ImageModel": "7cbad35d69d4f29c1782b25456e04de19b24322a79611337aa3538aae050f57c",
    "NumModel": "01dad86b565cef598c5029415218a9f751ac0abf0edcca2f6e60215009aa2395",
    "MyAttention": "d49d522ad3668fd6ecb2fd71d0b765806a6f057693dc9c2bf675dde58dc351b3",
}


def load_author(source):
    for name, checksum in HASHES.items():
        assert (
            hashlib.sha256((source / "utils" / f"{name}.py").read_bytes()).hexdigest()
            == checksum
        )
    sys.path.insert(0, str(source / "utils"))
    from FusionModel import FusionModel
    from ImageModel import ImageModel
    from NumModel import NumModel

    return FusionModel, ImageModel, NumModel


def rgb_images(idx, view, pal):
    x = view[idx]
    # N,H,W,C contiguous corresponds to channels_last after permuting to N,C,H,W.
    return [pal[j][x[:, j].long()].permute(0, 3, 1, 2) for j in range(3)]


def run_one(
    author, views, palettes, y, tr, ev, seed, scalar, out, hsf_raw=None, source=None
):
    if out.exists():
        with np.load(out) as d:
            assert np.array_equal(d["ev"], ev) and np.array_equal(d["tr"], tr)
            return d["pred"]
    binary = (y.sum(1) >= 10).astype(np.int64)
    train, val = train_test_split(
        tr,
        test_size=0.18,
        random_state=seed,
        stratify=binary[tr] if hsf_raw is not None else None,
    )
    if hsf_raw is not None:
        from wam import standardize_hsf, weights

        hsf = standardize_hsf(hsf_raw, train)
        # Identical outer training set in both routes gives one shared WAM.
        name = out.stem.rsplit("_", 1)[1]
        wam_path = out.with_name(
            out.stem.rsplit("_", 1)[0]
            + "_wam_"
            + ("outer" if name in ("total", "direct") else name)
            + ".npz"
        )
        w = weights(source, views, palettes, hsf, binary, train, val, seed, wam_path)
    yhat = y.mean(axis=1, keepdims=True) if scalar else y
    truth = torch.as_tensor(yhat, dtype=torch.float, device="cuda")
    torch.manual_seed(seed)
    Fusion, Image, Num = author
    model = Fusion(Image(nn.ReLU()), Num(6552), num_heads=8)
    assert (
        model.weight_img1,
        model.weight_img2,
        model.weight_img3,
        model.weight_num,
    ) == (0.1, 0.4, 0.5, 0)
    if hsf_raw is not None:
        model.weight_img1, model.weight_img2, model.weight_img3, model.weight_num = map(
            float, w
        )
    model.dense_3 = nn.Linear(64, yhat.shape[1])
    with torch.no_grad():
        model.dense_3.bias.copy_(torch.as_tensor(yhat[train].mean(0)))
    model.img_model.to(memory_format=torch.channels_last)
    model.cuda()
    opt = torch.optim.SGD(model.parameters(), lr=0.001)
    order = torch.Generator().manual_seed(seed + 1)
    torch.manual_seed(seed + 2)
    # The DDT release multiplies its entire numeric stream by zero.
    zeros = torch.zeros(32, 6552, device="cuda")

    def forward(idx):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = hsf[idx] if hsf_raw is not None else zeros[: len(idx)]
            return model(*rgb_images(idx, views, palettes), x).float()

    @torch.inference_mode()
    def predict(idx):
        model.eval()
        return torch.cat(
            [
                forward(b)
                for b in np.array_split(idx, max(1, int(np.ceil(len(idx) / 32))))
            ]
        )

    best = float("inf")
    epochs = 20
    patience = 5
    for epoch in range(epochs):
        model.train()
        batches = train[torch.randperm(len(train), generator=order).numpy()]
        for idx in np.array_split(batches, int(np.ceil(len(train) / 32))):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(forward(idx), truth[idx])
            loss.backward()
            opt.step()
        val_prediction = predict(val)
        val_loss = nn.functional.mse_loss(val_prediction, truth[val]).item()
        if val_loss < best:
            best = val_loss
            best_epoch = epoch
            best_state = {
                key: tensor.detach().cpu().clone()
                for key, tensor in model.state_dict().items()
            }
        if (epoch + 1) % 5 == 0:
            print(out.stem, epoch + 1, "valid", round(val_loss, 6), flush=True)
        if epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    best_pred = predict(ev).cpu().numpy()
    assert np.isfinite(best_pred).all()
    tmp = out.with_suffix(".part.npz")
    np.savez_compressed(
        tmp,
        tr=tr,
        ev=ev,
        train=train,
        val=val,
        pred=best_pred,
        epochs=epoch + 1,
        best_epoch=best_epoch + 1,
        best_valid=best,
    )
    os.replace(tmp, out)
    print("completed", out.stem, epoch + 1, best_epoch + 1, flush=True)
    return best_pred


def main(a):
    os.umask(0o077)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("high")
    author = load_author(a.source)
    u = np.linspace(0, 1, 256)[:, None]
    blue = np.array([31, 119, 180]) / 255
    palette = torch.as_tensor(
        np.stack(
            (
                1 - u + u * blue,
                mpl.colormaps["magma"](u[:, 0])[:, :3],
                mpl.colormaps["magma"](u[:, 0])[:, :3],
            )
        ),
        device="cuda",
        dtype=torch.float32,
    )
    import score_routes

    suite = score_routes.load_archive(a.project)
    for key, n in [("edaic", 213), ("sentic", 4134)]:
        files = [a.cache / key / f"row_{i:04}.npy" for i in range(n)]
        numeric_files = (
            [a.cache / (key + "_hsf") / f"row_{i:04}.npy" for i in range(n)]
            if a.full
            else []
        )
        if not all(f.is_file() for f in files + numeric_files):
            raise FileNotFoundError("Prepare all local feature files first")
        hsf = np.stack([np.load(f) for f in numeric_files]) if a.full else None
        if a.full:
            assert (
                hsf.shape == (n, 6552)
                and np.isfinite(hsf).all()
                and np.ptp(hsf, axis=0).max() > 0
            )
        views = torch.from_numpy(np.stack([np.load(f) for f in files])).to("cuda")
        with np.load(a.paired / "inputs" / f"{key}.npz") as d:
            y, fold = d["y"], d["fold"]
        J = y.shape[1]
        total = np.full(n, np.nan)
        direct = np.full(y.shape, np.nan)
        inner = np.full((5, n), np.nan)
        folder = a.run / ("fits_four" if a.full else "fits")
        folder.mkdir(exist_ok=True, parents=True)
        for f in range(5):
            tr = np.flatnonzero(fold != f)
            ev = np.flatnonzero(fold == f)

            def fit(tr, ev, scalar, name):
                return run_one(
                    author,
                    views,
                    palette,
                    y,
                    tr,
                    ev,
                    42 + f,
                    scalar,
                    folder / f"{key}_f{f}_{name}.npz",
                    hsf,
                    a.source,
                )

            total[ev] = J * fit(tr, ev, True, "total").ravel()
            direct[ev] = fit(tr, ev, False, "direct")
            cv = StratifiedKFold(3, shuffle=True, random_state=100 + f)
            for h, (aa, bb) in enumerate(
                cv.split(tr, np.digitize(y[tr].sum(1), [1, 5, 10]))
            ):
                inner[f, tr[bb]] = (
                    J * fit(tr[aa], tr[bb], True, "inner" + str(h)).ravel()
                )
        model_key = "abafnet_full" if a.full else "abafnet"
        dest = a.paired / "preds" / f"{key}_{model_key}.npz"
        tmp = dest.with_suffix(".part.npz")
        np.savez_compressed(tmp, direct_oof=direct, s_oof=total, s_inner=inner)
        os.replace(tmp, dest)
        score_routes.score(a.paired, key, model_key, suite)
        views = None
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "cache", "run", "project", "paired"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument(
        "--full", action="store_true", help="All four inputs and within-training WAM"
    )
    main(parser.parse_args())
