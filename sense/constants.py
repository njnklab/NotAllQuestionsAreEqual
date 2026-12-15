from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("SENSE_ROOT", ".")).expanduser().resolve()
CACHE_DIR = ROOT / "outputs" / "cache"
RESULTS_DIR = ROOT / "outputs" / "results"
PRETRAINED_DIR = ROOT / "outputs" / "pretrained"
DATA_DIR = ROOT / "data"

CORPORA = ("E-DAIC", "SENTIC")
SEEDS = (11, 23, 37, 53, 71)

ITEM_NAMES = {
    "E-DAIC": (
        "Anhedonia",
        "Mood",
        "Sleep",
        "Fatigue",
        "Appetite",
        "Failure",
        "Concentr.",
        "Psychomot.",
    ),
    "SENTIC": (
        "Anhedonia",
        "Mood",
        "Sleep",
        "Fatigue",
        "Appetite",
        "Failure",
        "Concentr.",
        "Psychomot.",
        "Suicidal",
    ),
}

N_ITEMS = {k: len(v) for k, v in ITEM_NAMES.items()}
DEFAULT_ENCODERS = {
    "E-DAIC": "emotion2vec",
    "SENTIC": "wavlm",
}

N_LAYERS = 13
INPUT_DIM = 768
