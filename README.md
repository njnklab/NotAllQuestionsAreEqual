# What speech reveals about depressive symptoms beyond the total score

Two people can report the same depression score while describing very different symptoms. Can a recording help distinguish their answers when we already know the total?

This repository contains the speech analysis code for **Not All Questions Are Equal**. It compares direct prediction of questionnaire items with reconstruction from a predicted total. It then tests whether speech improves predictions of the complete response profile at a fixed, observed total. The two comparisons answer different questions.

> **Project website:** [https://njnklab.github.io/NotAllQuestionsAreEqual/](https://njnklab.github.io/NotAllQuestionsAreEqual/)

## Project website

The Astro site in `src/` presents the research question, prediction routes, findings and a narrated project video. It uses scroll-driven CSS transforms, keyboard-operable route tabs and a native video player.

```sh
npm ci
npm run dev
```

Run `npm run build` to create the production site in `dist/`. The workflow in `.github/workflows/deploy.yml` deploys it to GitHub Pages when `main` is updated. The supplied film and its poster are in `public/video/`; the manuscript is in `public/pdfs/`, with high-resolution result figures in `public/figures/`.

## Run without study data

Use Python 3.11 in a fresh environment. From the repository root, run the following commands.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test]' pandas
python -m pytest -q
python scripts/simulation_power.py --smoke
python experiments/smoke.py
```

These checks generate temporary inputs locally. They cover the fixed-sum probabilities, paired predictions, conditional comparisons, acoustic neighbourhoods and a simulation of item recovery. They do not require a recording or a model download.

## Find an analysis

| Research question | Entry points |
| --- | --- |
| Does predicting a total first reduce item error? | [Paired routes](experiments/routes), [ten training adapters and inputs](experiments/README.md#benchmark-adapters), [training-fold means](scripts/route_reference.py) |
| Does speech help at a known total? | [Conditional analysis](scripts/conditional.py), [score decomposition](scripts/decompose.py), [exact-sum probabilities](sense/models/exact_sum_dp.py) |
| Do the original speaker and questionnaire need to stay paired? | [Within-score and unrestricted exchanges](experiments/exchange) |
| Are the same acoustic features informative in both cohorts? | [Descriptor screening and neighbourhood analysis](experiments/descriptor) |
| Does the association persist after accounting for recorded sex? | [Conditional adjustment](scripts/profile_calibration.py), [cross-cohort alignment](experiments/specificity) |
| Can an analysis detect a signal and identify the affected items? | [Power simulation](scripts/simulation_power.py), [item recovery](experiments/simulation/recover.py) |

## Analyse a local feature matrix

Only use data you are authorised to analyse. Keep the private workspace outside the code checkout. The matrix interface takes a local NumPy archive with one row per participant and the same row order in all arrays.

| Array | Expected contents |
| --- | --- |
| `X` | Finite, pooled speech features, shape `(N, D)`. The study used emotion2vec for E-DAIC and WavLM for SENTIC. |
| `y` | Complete integer item responses from 0 to 3 in questionnaire order. Use eight columns for E-DAIC and nine for SENTIC. |
| `speaker_labelled` | Optional binary vector for the timing sensitivity analysis. |
| `sex` | Required with `--sex-audit`. The study encoded male as 0 and female as 1, with 2 for unavailable labels at boundary totals. |

```sh
export SENSE_ROOT=/path/to/private-workspace
umask 077
python scripts/conditional.py --cohort E-DAIC \
  --matrix "$SENSE_ROOT/interview_features.npz" \
  --output "$SENSE_ROOT/results/interviews"
```

For nine items, use `--cohort SENTIC` and a separate output directory. The code uses nested participant folds. Keep held-out test records outside the development matrix. The main comparison scores complete profiles with non-boundary totals. A positive log-score difference favours adding speech to the observed total. The output `final_unified_core.json` contains aggregate summaries. The optional audit can also read aligned arrays named `emotion2vec`, `WavLM` and `eGeMAPS`.

## Prepare the full workflow

For both cohorts, the scripts can instead read prepared caches under `SENSE_ROOT`. Use a private workspace and run `python scripts/conditional.py --sex-audit` from the repository root before the paired route analyses. The default result directory is `$SENSE_ROOT/outputs/results`.

- `outputs/cache/development.json` contains one record per person with a unique local `subject_id`, `corpus`, `split`, `items` and `total`. The audit reads `metadata.gender`. The order is training rows followed by validation rows, using the split values `train` and `val`.
- `outputs/cache/features/<encoder>/full/<key>.npz` holds a `features` array ordered by time, layer and channel. Replace colons in the local key with underscores. Use `emotion2vec` and `wavlm` for the primary encoders and `wavlm_edaic` and `emotion2vec_sentic` for the additional encoders.
- Interview features also use `timestamps` in seconds, with start and end columns. Timing annotations under `data/E-DAIC/<record>_P/` use the optional `source_record_id` or the local key suffix. The filter uses time and speaker fields only and retains the full sequence if too few frames match.
- `outputs/cache/egemaps_edaic.npz` and `outputs/cache/egemaps_sentic.npz` use `features`, `sids` and `feat_names`. Store names and local keys as NumPy Unicode arrays.

See the [experiment guide](experiments/README.md) for commands, external methods and required feature formats. Some adapters require upstream research code, separately licensed resources and a CUDA device. The benchmark adapts these methods to the same two prediction routes and participant splits.

## Data boundaries

This is a code-only release. It contains no recordings, questionnaire responses, participant identifiers, extracted features, fitted weights or participant-level outputs. Feature extraction and access to the study cohorts are separate from this repository. Run the adapters only with trusted local code and inputs. Keep all intermediate files private, including fold predictions and reconstructed profiles.
