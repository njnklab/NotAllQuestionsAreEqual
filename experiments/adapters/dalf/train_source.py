"""Fit the released two-class DALF network to independent MODMA speech."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from model import build_model
from torch.nn import functional as F


def train(run):
    os.umask(0o077)
    torch.manual_seed(1)
    torch.set_num_threads(2)
    source = run / "cache/modma"
    manifest = json.loads((source / "manifest.json").read_text())
    speakers = {}
    for row in manifest:
        speakers.setdefault(row["speaker"], []).append((row["row"], row["label"]))
    n = len(speakers)
    rng = np.random.default_rng(1)
    playlists = []
    for clips in speakers.values():
        assert len({c[1] for c in clips}) == 1
        playlists.append([clips[k] for k in rng.permutation(len(clips))])
    positives = sum(c[0][1] for c in playlists)
    assert 0 < positives < n
    balance = torch.tensor(
        [n / (2 * (n - positives)), n / (2 * positives)], device="cuda"
    )
    model = build_model(run / "upstream").cuda()
    opt = torch.optim.Adam(
        model.parameters(), lr=0.0005, betas=(0.9, 0.99), weight_decay=0.001
    )
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=10, gamma=0.9)
    save = run / "source_latest.pt"
    start = 0
    if save.exists():
        state = torch.load(save, map_location="cpu")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start = state["epoch"]
    model.train()
    for epoch in range(start, 50):
        random = np.random.default_rng(20261211 + epoch)
        clips = [seq[(2 * epoch + i) % len(seq)] for seq in playlists for i in range(2)]
        random.shuffle(clips)
        correct, loss_sum = 0, 0.0
        for first in range(0, len(clips), 32):
            group = clips[first : first + 32]
            opt.zero_grad(set_to_none=True)
            for pos in range(0, len(group), 8):
                current = group[pos : pos + 8]
                x = np.zeros((len(current), 96000), dtype=np.float32)
                for j, (rid, _) in enumerate(current):
                    raw = np.load(source / f"row_{rid:04}.npy", mmap_mode="r")
                    begin = random.integers(max(1, len(raw) - 96000 + 1))
                    crop = raw[begin : begin + 96000]
                    x[j, : len(crop)] = crop
                labels = torch.tensor([r[1] for r in current], device="cuda")
                with torch.autocast("cuda", torch.bfloat16):
                    logits = model(torch.from_numpy(x).cuda())
                    loss = F.cross_entropy(
                        logits.float(), labels, weight=balance, reduction="sum"
                    )
                if not torch.isfinite(loss):
                    raise ValueError(
                        f"Nonfinite loss, epoch {epoch}, batch {first}/{pos}"
                    )
                loss.backward()
                correct += (logits.argmax(1) == labels).sum().item()
                loss_sum += loss.item()
            if any(
                not torch.isfinite(v.grad).all()
                for v in model.parameters()
                if v.grad is not None
            ):
                raise ValueError("Nonfinite gradient")
            opt.step()
            scheduler.step()
        print(
            f"Epoch {epoch + 1}: {len(clips)} windows, training loss {loss_sum / len(clips):.4f}, accuracy {correct / len(clips):.4f}",
            flush=True,
        )
        tmp = save.with_suffix(".tmp.pt")
        torch.save(
            {
                "epoch": epoch + 1,
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "scheduler": scheduler.state_dict(),
            },
            tmp,
        )
        tmp.replace(save)
    final = run / "modma_dalf_epoch50.pt"
    tmp = final.with_suffix(".tmp.pt")
    torch.save(model.state_dict(), tmp)
    tmp.replace(final)
    counts = {
        "source": "MODMA",
        "source_participants": len(playlists),
        "mdd_participants": positives,
        "recordings": len(manifest),
        "epochs": 50,
        "training_windows": 50 * 2 * len(playlists),
        "source_commit": "c9aa4b69c25bd580ea7cc49c6a343d2997997563",
        "checkpoint_sha256": hashlib.sha256(final.read_bytes()).hexdigest(),
    }
    (run / "source_training.json").write_text(json.dumps(counts, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    train(p.parse_args().run)
