# Direct predictions for the shrinkage analysis

Run [the paired benchmark](../../README.md#paired-routes-and-item-scores) first.
Then run `direct_inner.py` once per method and cohort from the environment
described in the [robustness guide](../README.md). For example,

```sh
for cohort in edaic sentic
do
  python "$R/routes/direct_inner.py" --root "$SENSE_ROOT" "$cohort" ridge
done
```

The script imports the training heads in this checkout. Use Python 3.11 or
later and the same local dependencies, hardware and trusted upstream checkouts
as in the paired experiments. The additional inputs below use the same row
order and feature caches. Replace `ridge` with the appropriate method key.

| Method key | Argument for prepared inputs | Additional argument |
| --- | --- | --- |
| `ridge` | Reads the paired input matrix | None |
| `yu_2025` | `--cache` directory with segment arrays for this cohort | `--source` Emotionally Rich upstream directory |
| `gabor` | `--cache` directory containing the 110-feature vectors | `--source` Gaborformer checkout |
| `amast` | `--cache` cohort-specific directory ending in `_features` with 768-channel embeddings | None |
| `star` | `--cache` root used by the frame adapter, including `author/star` | `--epochs` defaults to 15 |
| `cfrafn` | `--cache` directory containing the `features` folder | `--source` CFRAFN checkout |
| `pdream` | `--cache` directory containing the two cohort window folders | Development manifest under `--root` |
| `gomez` | Reads cached segments and the development manifest under `--root` | `--source` directory containing `gomez` |
| `abafnet_full` | `--cache` directory with image views and high-level functionals | `--source` ABAFnet checkout and `--wam-dir` original scalar `fits_four` directory |
| `dalf` | `--cache` cohort-specific directory of 128-channel features under the checkpoint digest | None |

The original five outer folds remain fixed. Within each outer training fold,
the script stratifies on total score using cut points 1, 5 and 10, then
uses three folds with seed 100 plus the outer index. Denote zero-based
outer and inner indices by f and h. Training seeds are 1101 + 10f + h
for Gaborformer and CFRAFN, 8001 + 3f + h for AMAST, 330 + 10f + h for
HuBERT-ER–GRU and DALF, and 42 + f for StaRPENet, p-DREAM and ABAFnet.
Ridge and the linear ELM use deterministic heads. ABAFnet reuses the scalar
fold's modality weights and checks its training and validation indices.

Each call saves the restricted `direct_inner` array to
`$SENSE_ROOT/outputs/paired/inner/<cohort>_<key>.npz`. Existing archives
are preserved. The script leaves the original predictions and errors untouched.
Once all 20 archives exist, run `route_checks.py` as in the robustness guide.
Keep these arrays private. Platform and upstream version differences can
change fitted values, particularly with GPU training.
