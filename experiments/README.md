# Speech experiments

The scripts compare two routes to questionnaire item scores, then ask whether speech adds item-level information at a known total. The project supplies training adapters for all ten methods in the benchmark. Each adapter works with locally prepared inputs. The study compared adaptations under shared participant folds. Performance on the original authors' tasks would answer a different question.

See the [robustness analyses](robustness/README.md) for repeated refits, matched calibration, temporal attention, linkage checks, paired assignments and simulation controls.

## Setup

Use a POSIX shell. Install the package at the repository root. The command below tests both questionnaire widths using temporary synthetic arrays. It exercises ridge training, nested calibration, paired scoring, descriptor neighbours, conditional correlations and sparse item recovery. It does not train the external architectures.

```sh
python -m pip install -e .
python -m pip install pandas
python experiments/smoke.py
```

For the study analyses, use a separate private working directory and run these commands from the repository root first. Set `SENSE_ROOT` to that directory. Keep all feature caches, fold predictions, participant-level errors, generated outputs and model checkpoints private. Use only trusted local code and checkpoints. Several adapters import code from an upstream checkout. The additional packages in `experiments/requirements.txt` cover optional operations. External architectures have their own dependency requirements. Use Python 3.11 or later for adapters that validate checksums with `hashlib.file_digest`. Some training scripts require CUDA. The parallel descriptor permutations use Linux fork semantics.

```sh
export PROJECT="$PWD"
export PYTHONPATH="$PROJECT:$PROJECT/scripts:$PROJECT/experiments/routes${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
umask 077
cd "${SENSE_ROOT:?Set SENSE_ROOT to a private working directory}"
export SENSE_ROOT="$PWD"
E="$PROJECT/experiments"
W="outputs/paired"
```

## Paired routes and item scores

Use the core development-cache schema. All row-wise caches follow the manifest order within each cohort, training rows first and validation rows second. Both arms use the same five outer folds. A second split within each training fold supplies the held-out scalar predictions used for calibration.

```sh
python "$PROJECT/scripts/conditional.py" --sex-audit
for cohort in edaic sentic
do
  python "$E/routes/prepare_inputs.py" pooled "$cohort"
  python "$E/routes/prepare_inputs.py" prior "$cohort"
  python "$E/routes/fit_linear.py" "$W" "$cohort" ridge
  python "$E/routes/score_routes.py" "$W" "$cohort" ridge
done
python "$E/routes/assemble.py" "$W" "$W/summary" ridge
```

The core conditional analysis also computes whole-profile and item log scores at observed totals. The benchmark uses predicted totals. Each benchmark fit writes `direct_oof` with shape `[n, items]`, `s_oof` with shape `[n]` and `s_inner` with shape `[5, n]` to `preds/{cohort}_{key}.npz` under the paired directory. The last array has missing values on the outer evaluation fold. The scorer clips item predictions to the response range and stores the mean squared error across items for each row. The aggregate difference is pooled direct RMSE minus pooled via-total RMSE. Positive differences favour the via-total route.

### Benchmark adapters

Paths below are relative to this directory. Use the paired directory for the `work`, `paired` and `base` arguments, and the private working directory for `project`, `repo`, `sense` or data-root arguments. Set the AMAST scorer argument to `$E/routes`. Supply independent local source checkouts where the adapter requests them. The repository contains no upstream code, pretrained models or study feature caches. Adapter-specific features must be computed under the relevant data and model licences. Several adapters check the study cohort sizes or upstream file hashes. Start with fresh run directories when changing inputs.

| Key | Method and entry point | Training and required inputs |
| --- | --- | --- |
| `ridge` | Ridge · `routes/fit_linear.py` | Both regressors fit from pooled emotion2vec features. |
| `yu_2025` | Emotionally Rich · `adapters/emotionally_rich/fit.py` | Both ELM fits use external segment selection and ELM modules. The local cache supplies embedding, affect and timing arrays named `E`, `A` and `times`. |
| `gabor` | Gaborformer · `adapters/gaborformer/fit.py` | Trains both routes from 110 selected features per participant. Requires upstream Gaborformer and Conformer code and its feature list. |
| `amast` | AMAST · `adapters/amast/transfer.py` | Fits two heads after frozen spectrogram encoding. `train_modma.py` trains the source model using separately licensed MODMA spectrogram windows. Supply the external AMAST modules and initial weights. |
| `star` | StaRPENet · `adapters/published_audio/fit_frames.py` | Trains both outputs from indexed acoustic frame crops and the external audio model. Use the model argument `star`. |
| `cfrafn` | CFRAFN · `adapters/cfrafn/fit.py` | Trains fusion models with upstream model code, feature ordering and importance weights. The local cache supplies `ege` and `vgg` arrays. |
| `pdream` | p-DREAM · `adapters/pdream/fit_pdream.py` | Trains participant-weighted linear outputs on externally generated 768-dimensional prompted-speech windows. |
| `gomez` | HuBERT-ER–GRU · `adapters/hubert_gru/fit.py` | Trains the upstream GRU and context windows on cached 768-dimensional HuBERT-ER features. Use the method argument `gomez`. |
| `abafnet_full` | ABAFnet · `adapters/abafnet/fit.py` | Use `--full` for four inputs and fold-local weighting. Supply upstream fusion and classifier modules, image views and high-level functionals. |
| `dalf` | DALF · `adapters/dalf/transfer.py` | Fits both heads on a frozen encoder using local waveform windows. `train_source.py` trains the source encoder using separately licensed MODMA inputs and an external DALF checkout. |

After running the selected adapters, score both cohorts with `routes/score_routes.py` as above, substituting each key for `ridge`. Run the aggregate comparison only for keys completed in both cohorts.

```sh
python "$E/routes/assemble.py" "$W" "$W/summary" yu_2025 gabor amast star cfrafn pdream gomez abafnet_full ridge dalf
```

## Profile exchange, feature transfer and specificity

Use eGeMAPSv02 functionals in the same 88-column order across cohorts. The cache files `outputs/cache/egemaps_{cohort}.npz` require `features`, `sids` and `feat_names`. Both string arrays must be ordinary Unicode arrays. Match `sids` exactly to local manifest keys. The exchange analysis holds predictions fixed while permuting whole questionnaires within folds, either within exact totals or across totals.

```sh
python "$E/exchange/fit_acoustic.py"
python "$E/exchange/fit_extra.py"
python "$E/exchange/estimate.py"
for cohort in E-DAIC SENTIC
do
  python "$E/descriptor/prepare.py" "$cohort" cv
  python "$E/descriptor/prepare.py" "$cohort" egemaps
done
python "$E/descriptor/paired.py"
python "$E/descriptor/neighbourhood.py"
python "$E/specificity/fixed_score.py" > outputs/results/fixed_score.json
python "$E/specificity/contrasts.py" > outputs/results/contrasts.json
python "$E/specificity/alignment.py" > outputs/results/alignment.json
python "$E/specificity/harmonized.py" > outputs/results/harmonized.json
```

The optional speaker-masking check requires locally authorised audio and participant timing annotations. Run `fit_acoustic.py matched` and `fit_acoustic.py masked`, then `estimate.py --masked`. Feature transfer evaluates both discovery directions. Neighbour turnover quantifies changes in acoustic geometry. The specificity analyses assess item alignment with and without adjustment for recorded sex and repeat the comparison using eight common items.

## Detectability and item recovery

The simulation is independent of the speech datasets. The first command generates the power grid. The second replays the nonzero sparse settings using the original simulation seeds and ranks the two largest fitted item effects. Detection and correct recovery are separate outcomes.

```sh
python "$PROJECT/scripts/simulation_power.py"
python "$E/simulation/recover.py" --workers 2
```
