"""Cross-check each development questionnaire, then require exactly one source row."""

from collections import defaultdict
import csv, json, os
from pathlib import Path
import numpy as np


def single_row_mask(y):
    root = Path(os.environ["SENSE_ROOT"])
    with open(root / "data/SENTIC/raw_info.csv", encoding="utf-8-sig", newline="") as f:
        src = defaultdict(list)
        for row in csv.DictReader(f):
            src[row["id"]].append([int(row[f"PHQ{j}"]) for j in range(1, 10)])
    data = json.loads((root / "outputs/cache/development.json").read_text())
    keys = [
        r["subject_id"].split(":")[-1]
        for split in ["train", "val"]
        for r in data
        if r["corpus"] == "SENTIC" and r["split"] == split
    ]
    assert len(keys) == len(set(keys)) == len(y)
    for key, items in zip(keys, y):
        assert 1 <= len(src[key]) <= 2 and all(
            np.array_equal(row, items) for row in src[key]
        )
    mask = np.array([len(src[k]) == 1 for k in keys])
    assert mask.sum() == 3663
    return mask
