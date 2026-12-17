# Robustness analyses

These scripts extend the [speech experiments](../README.md). They use the public
`scripts/` and `sense/` modules from the same checkout. Simulations run without
study data. The empirical analyses need authorised inputs.

## Setup

Start at the repository root in a Python 3.11 environment on Linux. Set
`SENSE_ROOT` to an absolute directory outside the checkout. A new working
directory keeps generated files separate from source files and previous runs.

```sh
python -m pip install -e . numba soundfile
export PROJECT="$PWD"
export R="$PROJECT/experiments/robustness"
export PYTHONPATH="$PROJECT:$PROJECT/scripts:$R/scalar${PYTHONPATH:+:$PYTHONPATH}"
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
umask 077
export WORK="$(mktemp -d "${SENSE_ROOT:?Set SENSE_ROOT}/robustness.XXXXXXXX")"
export SENSE_ACCEL_DIR="$WORK"
export SENSE_TIME_CACHE="$WORK/time-cache"
cd "$WORK"
```

Use the [development-cache schema](../../README.md#prepare-the-full-workflow)
with one row per participant, training rows before validation rows. Keep historical
test rows out of the development data. Preserve row order across features,
outcomes and folds. The original outer folds use stratified splitting with
seed 42. Several replays check the study cohort sizes. Adjust those checks and
retune all parameters for a new sample. Avoid Python's `-O` flag because
the scripts use assertions to verify inputs.

Keep the working directory private. The time cache includes restricted arrays.
No study data, trained weights or participant-level fold lists are included.
Use the selection step below to create a local table of training-fold choices.

## Conditional independence and feature dimension

The first command runs the 40-replicate conditional independence control in
Supplementary Table S21. The synthetic representation uses only the observed
sum and fresh noise. Setting the additional item effect to zero in a shared
latent-severity simulation leaves a different data-generating process.

```sh
python "$R/sim/strict_null.py"
python "$R/sim/sensitivity.py" --workers 5
python "$R/sim/summarise.py"
python "$R/sim/verify_ranking.py" --workers 5
```

The sensitivity analysis pairs each 64-feature simulation with the same
participants and 704 independent noise features. Three two-item effects
and the strict control each use 100 replicates, two sample sizes and two
feature widths. The calibrated gains refer to the 64-feature generator.
The first 20 signal seeds and 40 control seeds overlap the earlier analyses.
The summary reports detection and recovery separately. Recovery counts cover
all signal runs, including runs with no detection. The last command audits
300 large-sample rankings using the unaccelerated solver.

For a quick check, run the following command from the same working directory.

```sh
python "$R/sim/sensitivity.py" --workers 1 --cases strict signal --runs 1 --samples 181 --out quick.csv
```

For the accelerated Linux implementation, compile the library below and
add `--fast` to the full sensitivity command before starting a new run.
The script checks losses and gradients against PyTorch. It resumes an
existing CSV by setting and seed, so use a fresh directory for comparisons.

```sh
g++ -std=c++17 -O3 -march=native -fPIC -shared "$R/sim/polynomial.cpp" -o "$SENSE_ACCEL_DIR/libpoly.so"
```

## Speech-derived scalar, omission of speech and total interactions

```sh
python "$R/scalar/scalar_selection.py" --device cpu --out selection.csv
python "$R/scalar/scalar.py" --workers 4 --selection selection.csv --out scalar
python "$R/interaction/interaction.py" --workers 3 --selection selection.csv --out interaction
```

All three commands accept `--matrix-dir` pointing to `E-DAIC.npz` and
`SENTIC.npz` with the [pooled matrix schema](../../README.md#analyse-a-local-feature-matrix).
The selection step also supports `--device cuda`. Both analyses default to `selection.csv` in the working directory.
Small numerical differences between runs may change close decisions.

The scalar is an unclipped ridge prediction from speech. Four-fold
cross-fitting within each training set prevents a participant's own
outcome from entering its scalar prediction. The full model retains
the scalar when the speech vector enters. In a separate comparison,
the exact speech-free forecast wins ties against the best finite speech
penalty on the inner scores. The `off` column flags these folds. The
optional model's gain is exactly zero in each such fold.

By default the optional comparison refits the original two forecasts on
CPU. To use private archived scores as in the study, pass `--replay DIR`
to `scalar.py`. Each `<cohort>_private_oof.npz` needs `items` (N × J),
`outer_fold` (N, numbered 0–4) and `joint` (2 × N, total-only and augmented
log scores). The scalar contrasts always use new double-precision fits.

The interaction script compares constant speech slopes with slopes that
vary linearly with the observed total. Speech and the observed total are
standardised within eligible training rows. The product terms and the
main speech terms share a penalty, tuned in four inner folds separately
for each model. Both scripts write fold and pooled aggregates.

## Time pooling and timing controls

Use the full development cache. Provide frame timestamps in seconds, a
`metadata.duration_seconds` field, and a list `audio_paths` containing one
local WAV path per record for the duration check. Use participant-labelled
interview intervals. The code retains the original outer assignments before
restricting interviews to participants with timing annotations. It projects
training windows onto 32 whitened components, then compares mean, shared
attention and item-specific attention pooling with timing controls.

```sh
python "$R/temporal/temporal_prepare.py" E-DAIC
python "$R/temporal/temporal_prepare.py" SENTIC
for cohort in E-DAIC SENTIC
do
  python "$R/temporal/temporal_fit.py" "$cohort"
  python "$R/temporal/temporal_fit.py" "$cohort" --rescale
done
python "$R/temporal/temporal_check.py"
```

For the original SENTIC sample only, add `--archived-sentic` during preparation
to reuse the five training-fold choices of prior size, smoothing and total
penalty. Each pooling rule selects its penalty separately in four inner
folds. The rescaled fit checks numerical conditioning with the same
objective, grid, data and iteration limit. The fold statistic `attention_kl`
measures divergence from uniform time weights, averaged over people and
queries. Positive gain favours the first method.

For the accelerated SENTIC training path used in the study, run these
commands before the fitting loop. The gradient check uses synthetic data.

```sh
g++ -std=c++17 -O3 -march=native -fPIC -shared "$R/temporal/temporal_loss.cpp" -o "$SENSE_ACCEL_DIR/libtemporal.so"
python "$R/temporal/verify_kernel.py"
export SENSE_TIME_FAST=1
```

The parallel commands use Linux fork semantics. Use `--workers 1` for
serial execution where fork conflicts with PyTorch.

## Direct shrinkage and positive-score comparisons

Supplementary Tables S16 and S17 use all ten methods in the
[paired route workflow](../README.md#paired-routes-and-item-scores).
The script reads `inputs/`, `preds/` and `results/` under
`$SENSE_ROOT/outputs/paired/`. It also requires an extra training archive
`inner/<cohort>_<key>.npz` for each method and cohort, using the benchmark
keys and the lower-case names `edaic` and `sentic`.

Use the [direct forecast generator](routes/DIRECT_INNER.md) for each method.
The original adapters save inner total forecasts only. To prepare the
additional archive, refit the direct head on each inner training split
using the same preprocessing, training rules and indices as for `s_inner`.
Store unclipped held-out item estimates as `direct_inner` with shape
(5, N, J). Each outer-fold slice has NaNs on that outer test fold and
one inner held-out prediction per training person. The three inner
folds stratify by total using cut points 1, 5 and 10 and seed 100 plus
the zero-based outer-fold index.

```sh
python "$R/routes/route_checks.py" --root "$SENSE_ROOT"
```

A single shrinkage coefficient minimises squared error across items
and training people before clipping. The target is the outer training
item mean. Positive-only evaluation holds the predictions fixed and
changes the reference population. The analysis verifies fold assignments
and held-out exclusions, then uses 10,000 paired participant resamples.
Optional `--check-dir` checks archived aggregate tables named `full_S1.csv`,
`nonzero_S2.csv`, `mean_reference.csv` and `folds.csv`.

## SENTIC linkage audit

Supplementary Table S18 compares all linked identifiers with consistent
and conflicting questionnaire records. A conflict means that an identifier
has more than one distinct nine-item response vector. Identical repeats
are retained once. The script reads WAV headers and does not decode speech.

```sh
python "$R/conflict/sentic_audit.py" "$SENSE_ROOT"
```

The private source directory must have `data/SENTIC/audio/<id>.wav`,
`data/SENTIC/raw_info.csv` with columns `id`, `gender` and `PHQ1` through
`PHQ9`, and `outputs/cache/inputs/subject_manifest.json`. This last JSON
list covers all consistently linked records, including historical test
entries. Each row has `corpus`, `subject_id` ending in a colon and the
record key, and `split`. Training and validation entries also have
`source_record_id`, `items` and `total`. The study-specific assertions
verify counts, metadata consistency and development labels. The output
`sentic_audit.json` contains aggregate counts, quartiles and threshold
crossings. It cannot determine which conflicting response is correct.

## Two-part calibration

Supplementary Table S22 fits separate ridge models for a positive total
and its magnitude given a positive total. Both predictions are generated
for every outer test participant. The original total model is also refit
on the same folds.

```sh
python "$R/hurdle/run_hurdle.py"
```

With no arguments the script rebuilds profile predictions from the full
development cache. It can instead refit from `--matrix-dir DIR` using the
same pooled schema as the scalar analysis. To replay saved forecasts, use
`--oof DIR` containing `<cohort>.npz` with `X`, `items`, `outer_fold` and
`joint` as above. Optional `--check FILE` verifies the original calibration
against an earlier `original_calibration.csv`. Outputs are aggregate
calibration, penalty and joint-score tables.

## Repeated partitions and single-record subset

The following commands use the private development cache. Seeds 43 to 52
generate ten new outer partitions. Seed 42 checks the original partition.
Each five-fold run rebuilds priors, tunes penalties and refits the models.
The original order of participants and the stratification rule in
`scripts/profile_fit.py` determine all assignments. The single-row analysis
also needs the private SENTIC questionnaire file described above.

```sh
python "$R/partitions/refit.py" E-DAIC
g++ -O3 -march=native -std=c++17 -shared -fPIC "$R/partitions/loss9.cpp" -o "$R/partitions/libstable.so"
python "$R/partitions/refit.py" SENTIC --fast
python "$R/partitions/refit.py" SENTIC --fast --single
python "$R/partitions/replay.py"
python "$R/partitions/decompose_repeats.py" E-DAIC
python "$R/partitions/decompose_repeats.py" SENTIC
```

Without `--fast`, omit compilation and use the original PyTorch computation.
The C++ kernel checks likelihood and gradient agreement before use and
only applies during inner tuning. The outer fits and evaluation use PyTorch
in either mode. Small numerical differences can change close tuning decisions.
To run partitions in parallel, pass distinct integers to `--seeds` in separate
processes. The replay command uses the five single-row files from seed 42.
The files give fold means and eligible counts. Pool each log score with
weights proportional to these counts. Summarise the ten new partitions
separately from the original partition. The two total-score commands use
both the original calibrator and the two-part calibration for every seed.

## Disjoint same-score pairs

First run the scalar selection above for both cohorts in the original
development order. Keep the resulting `selection.csv` in the working directory.

```sh
(unset OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS
 python "$R/paired/pairing.py")
```

This replays the fitted profiles, constructs disjoint maximum-cardinality
pairs within outer folds and observed totals, and repeats the pairing with
seeds 73000 through 73999. Only different response patterns may be paired.
The candidate pool stays fixed across pairings. The substitution comparison
uses a common pool of recipients and donors under both matching rules.
The optional `--verify` flag checks original results against private archives
in `$SENSE_ROOT/outputs/fan_item_replay/default_env/`, following the scalar
replay schema above.


For a strict comparison with the study archive, use the original fold
choices in the working file `selection.csv`. The authors used Python 3.12,
PyTorch 2.8.0 with CUDA 12.8, NumPy 2.2.6, SciPy 1.16.1 and scikit-learn
1.7.2 for replay. The pairing command above restores the original thread
defaults (24 PyTorch CPU threads on the study machine). Limiting all
libraries to one thread shifted individual fitted log scores slightly in
the interview sample. The repeated partition analysis uses one thread.
