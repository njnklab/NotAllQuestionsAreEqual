"""SENTIC questionnaire linkage audit. Python 3.10+, standard library.

Use on the approved data host only, from a separate working directory.
python3 sentic_audit.py /path/to/SENSE
Writes a single aggregate JSON in the working directory. No subject-level output.
"""

import argparse
import csv
import json
import statistics
import wave
from collections import Counter, defaultdict
from pathlib import Path


def qstats(values):
    q1, q2, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return {name: round(v, 6) for name, v in zip(["q1", "median", "q3"], (q1, q2, q3))}


def run(root):
    audio = root / "data/SENTIC/audio"
    paths = {p.stem: p for p in audio.glob("*.wav")}
    records = defaultdict(list)
    sexes = defaultdict(set)
    with (root / "data/SENTIC/raw_info.csv").open(
        newline="", encoding="utf-8-sig"
    ) as source:
        for row in csv.DictReader(source):
            k = row["id"]
            y = tuple(int(row[f"PHQ{i}"]) for i in range(1, 10))
            assert all(0 <= x <= 3 for x in y)
            records[k].append(y)
            sexes[k].add(row["gender"])
    linked = records.keys() & paths.keys()
    conflict = {k for k in linked if len(set(records[k])) > 1}
    eligible = linked - conflict
    assert len(linked) == 5427 and len(eligible) == 4594 and len(conflict) == 833
    assert all(len(sexes[k]) == 1 for k in linked)
    sex = {k: next(iter(sexes[k])) for k in linked}
    assert all(x in {"female", "male", ""} for x in sex.values())
    dev = set()
    split = Counter()
    manifest = json.loads(
        (root / "outputs/cache/inputs/subject_manifest.json").read_text()
    )
    unique = set()
    for record in manifest:
        if record["corpus"] != "SENTIC":
            continue
        k = record["subject_id"].split(":")[-1]
        assert k in eligible and k not in unique
        unique.add(k)
        split[record["split"]] += 1
        if record["split"] in {"train", "val"}:
            assert tuple(record["items"]) == records[k][0]
            assert record["total"] == sum(records[k][0])
            assert record["source_record_id"] == k
            dev.add(k)
    assert unique == eligible
    assert len(dev) == 4134 and sum(len(records[k]) > 1 for k in dev) == 471
    assert max(len(records[k]) for k in linked) == 2
    durations = {}
    sample_rates = Counter()
    for k in linked:
        with wave.open(str(paths[k]), "rb") as wav:
            durations[k] = wav.getnframes() / wav.getframerate()
            sample_rates[wav.getframerate()] += 1

    def group(keys):
        counts = Counter(sex[k] for k in keys)
        return {
            "n": len(keys),
            "female": counts["female"],
            "male": counts["male"],
            "unknown": counts[""],
            "repeated": sum(len(records[k]) > 1 for k in keys),
            "duration_seconds": qstats([durations[k] for k in keys]),
        }

    lows = {k: min(map(sum, records[k])) for k in linked}
    highs = {k: max(map(sum, records[k])) for k in linked}
    spans = [highs[k] - lows[k] for k in conflict]
    item_disagreement = [sum(x != y for x, y in zip(*records[k])) for k in conflict]
    thresholds = {}
    for t in [1, 5, 10]:
        n_cross = sum(lows[k] < t <= highs[k] for k in conflict)
        low = sum(lows[k] >= t for k in linked)
        high = sum(highs[k] >= t for k in linked)
        assert high - low == n_cross
        thresholds[str(t)] = {
            "cross": n_cross,
            "pct_of_conflicts": round(100 * n_cross / len(conflict), 3),
            "n_consistent_ge": sum(lows[k] >= t for k in eligible),
            "n_conflict_both_ge": sum(lows[k] >= t for k in conflict),
            "n_conflict_either_ge": sum(highs[k] >= t for k in conflict),
            "n_linked_min_ge": low,
            "n_linked_max_ge": high,
        }
    return {
        "wav_files": len(paths),
        "questionnaire_rows": sum(map(len, records.values())),
        "questionnaire_ids": len(records),
        "linked_ids": len(linked),
        "unlinked_questionnaire_ids": len(records) - len(linked),
        "unlinked_audio": len(paths) - len(linked),
        "linked_sample_rate_hz": sample_rates,
        "linked_records_per_id": Counter(len(records[k]) for k in linked),
        "consistent": group(eligible),
        "conflicting": group(conflict),
        "manifest_split_counts": split,
        "development": group(dev),
        "same_total_different_items": spans.count(0),
        "different_total": len(conflict) - spans.count(0),
        "gap_in_total_points": {"max": max(spans), **qstats(spans)},
        "number_of_differing_items": qstats(item_disagreement),
        "thresholds": thresholds,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    summary = run(args.root)
    Path("sentic_audit.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
