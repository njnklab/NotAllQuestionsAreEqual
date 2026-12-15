"""Train the released AMAST binary model on independent MODMA recordings."""

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torchaudio
from models.amast_models import DiffASTModel
from torch.utils.data import DataLoader, Dataset


class Windows(Dataset):
    def __init__(self, root):
        self.data, self.index = {}, []
        self.freq_mask = torchaudio.transforms.FrequencyMasking(24)
        self.time_mask = torchaudio.transforms.TimeMasking(96)
        for r in json.loads((root / "manifest.json").read_text()):
            row = r["row"]
            data = np.load(root / f"row_{row:04}.npy")
            assert len(data) == r["windows"] and data.shape[1:] == (512, 128)
            # The source preprocessing uses only complete 5-second windows.
            if len(data) == 1 and not np.any(data[0, 497, :]):
                continue
            self.data[row] = data
            self.index.extend([(row, i, r["label"]) for i in range(len(data))])

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        row, k, label = self.index[i]
        raw = torch.tensor(self.data[row][k], dtype=torch.float32)
        raw = self.time_mask(self.freq_mask(raw.T[None]))[0].T
        return (raw + 4.27) / 9.14, label


def train(args):
    os.umask(0o077)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(20261210)
    torch.cuda.manual_seed_all(20261210)
    random.seed(20261210)
    np.random.seed(20261210)
    torch.set_num_threads(1)
    model = DiffASTModel(label_dim=2, input_tdim=512, audioset_pretrain=True).cuda()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=1e-4, weight_decay=5e-7, betas=(0.95, 0.999)
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=list(range(5, 1000)), gamma=0.85
    )
    scaler = torch.amp.GradScaler("cuda")
    dataset = Windows(args.data)
    print("Full source windows", len(dataset), "effective batch size 48", flush=True)
    state = args.out / "training.pt"
    first = 0
    if state.exists():
        saved = torch.load(state, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        first = saved["epoch"]
        del saved
    assert 48 % args.microbatch == 0
    for epoch in range(first, 25):
        gen = torch.Generator().manual_seed(7919 + epoch)
        loader = DataLoader(
            dataset,
            batch_size=args.microbatch,
            shuffle=True,
            num_workers=args.workers,
            pin_memory=True,
            generator=gen,
        )
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_total = 0.0
        accum = 0
        for i, (x, y) in enumerate(loader):
            x = x.cuda(non_blocking=True)
            y = y.cuda(non_blocking=True)
            pred = model(x)
            # The official training loop calls forward without its optional
            # extra specaug flag. Dataloader frequency/time masks are active.
            loss = torch.nn.functional.cross_entropy(pred.float(), y, reduction="sum")
            loss_total += float(loss.detach())
            scaler.scale(loss / 48).backward()
            accum += len(y)
            if accum == 48 or i + 1 == len(loader):
                if accum < 48:
                    for p in model.parameters():
                        if p.grad is not None:
                            p.grad.mul_(48 / accum)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                accum = 0
            if (i + 1) % 500 == 0:
                print(
                    "epoch",
                    epoch + 1,
                    "microbatches",
                    i + 1,
                    "/",
                    len(loader),
                    flush=True,
                )
        scheduler.step()
        temp = args.out / "training.partial.pt"
        torch.save(
            dict(
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),
                scaler=scaler.state_dict(),
                epoch=epoch + 1,
            ),
            temp,
        )
        os.replace(temp, state)
        print(
            "completed epoch",
            epoch + 1,
            "source CE",
            loss_total / len(dataset),
            flush=True,
        )
    torch.save(model.cpu().state_dict(), args.out / "modma_amast_epoch25.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--microbatch", type=int, default=4)
    p.add_argument("--workers", type=int, default=2)
    train(p.parse_args())
