# GPU Speed Predictor

**Question:** can we predict how fast a GPU runs a large language model (tokens per second per GPU) if the model has never seen that GPU?

**Status:** Stages 1 to 4 of 7 done. T4 predictions are locked in and waiting for the real benchmark.

## Rebuild it

```bash
pip install -r requirements.txt
python build.py                  # download, clean, check, and write data/clean_results.csv
python explore.py                # answer five questions, score the baselines, draw the charts
python train.py                  # ridge, forest, boosting (several minutes)
python neural_net.py             # PyTorch network (several minutes)
python ranges.py                 # 90% and 80% prediction ranges
python report.py                 # scoreboard and chart
python predict_t4.py             # T4 predictions
python verify_against_logs.py    # optional: compare 120 rows with the raw MLPerf logs
```

`build.py` stops with an error if any of its 10 checks fails.

## What's here

| Path | What it is |
|---|---|
| `sql/01_load.sql` | Loads the three MLPerf files unchanged |
| `sql/02_clean.sql` | All the cleaning. Every row keeps a status, so nothing vanishes silently |
| `sql/03_checks.sql` | The 10 checks |
| `sql/04_baselines.sql` | Three simple predictions, each blind to the GPU it predicts |
| `explore/`, `explore.py`, `charts/` | Stage 2: five SQL questions and three charts |
| `features.py`, `train.py`, `neural_net.py`, `ranges.py`, `report.py` | Stages 3 and 4 |
| `predict_t4.py`, `data/t4_predictions.csv` | T4 predictions, committed before benchmarking |
| `data/clean_results.csv` | The clean table: one row per real benchmark run |
| `data/gpu_specs.csv` | Specs for 24 GPUs, with a source URL for every value |
| `data/gpu_aliases.csv`, `data/model_specs.csv` | Standard GPU names; model sizes with sources |
| `data/label_fixes.csv` | Four precision labels shown to be wrong, with evidence |
| `notebooks/` | Kaggle: what a T4 can run; then memory bandwidth and the real benchmarks |

## From raw to clean

| Rows | Count |
|---|---:|
| All results, MLPerf Inference v5.0, v5.1 and v6.0 | 19,422 |
| Measured in tokens/s | 1,334 |
| Near-duplicates of another row | −408 |
| Run on a CPU, no GPU | −36 |
| More than one GPU type in the system | −12 |
| **Clean rows** (23 GPU types, 10 models) | **878** |

## Results on GPUs the model has never seen

Each GPU is held out completely, and settings are tuned only on the other GPUs. Scored on the same 867 rows.

| Method | Median error | Median GPU's error | Median error, random split |
|---|---:|---:|---:|
| Typical speed for that model | 42.1% | 55.0% | |
| Formula, one constant per model | 17.1% | 20.6% | |
| Ridge | 24.9% | 25.2% | 17.3% |
| Neural network (PyTorch) | 20.1% | 20.5% | |
| Gradient boosting | 14.7% | **18.6%** | 4.7% |
| Random forest | **13.6%** | 23.9% | **2.5%** |

![Model comparison](charts/4_model_comparison.png)

- **Random splitting hides a 5.4x accuracy gap** (2.5% against 13.6%), because most rows have a near-copy in the training set.
- **The forest's lead over the formula is not certain.** It wins by 3.5 points, but the 90% interval, found by redrawing the GPUs, is -2.2 to 7.8.
- **Prediction ranges:** the 90% range covers 99.2% of rows (93.1% averaged over GPUs) but is wide, typically x or / 4.6. The 80% range is x or / 1.7 and covers 85.6% of rows (82.7% over GPUs).

## Baselines to beat

Error is the median of |predicted / actual - 1| on GPUs the baseline has not seen, over the 867 rows all three can score.

| Baseline | Median error |
|---|---:|
| Typical speed of other GPUs on the same model and scenario | 42.1% |
| Formula from memory bandwidth and FP16 compute, one constant per scenario | 76.3% |
| Same formula, one constant per model and scenario | **17.1%** |

The third was added after seeing that the second misses by a steady factor per model. Different vendors running the same GPU and setup typically differ by about 0.8%, which is the noise floor.

![Baseline error by GPU](charts/3_baseline_error_by_gpu.png)

## Decisions that matter

- **GPU count** is cards per node × nodes × GPUs per card. Intel's "Dual" B60 holds two GPUs, and two AMD clusters had partly empty nodes.
- **The real model** comes from `UsedModel`, not `Model`: some entries run an 8B model filed under a 70B benchmark.
- **Near-duplicates** are the same run filed once per accuracy tier. The strictest tier is kept.
- **FP16 speeds are without sparsity.** NVIDIA usually prints the sparse figure, which is twice as high. `fp16_basis` says how each number was obtained.
- **Model size** in `weights_gb` counts weights only, so it is a lower bound on memory needed.

## Known problems

- **The one RTX 4090 row is an extreme outlier.** It ran an 8B model at 44.7 tokens/s per GPU using reference code. The best baseline predicts about 30 times that.
- **Server and Interactive speeds are not measured maximums.** The submitter picks a request rate and must meet a latency limit at that rate. In 467 of the 476 rows, the finished rate is within 5% of the requested one. Two vendors report exactly 1,246.79 tokens/s because both chose 1.9 queries/s.
- **Most rows have a near-twin.** 714 of 878 have another system with the same GPU, model, scenario and precision within 5%. A random train/test split would mostly test on copies.
- **Eight v5.1 rows are left out over a wrong unit.** They are labelled `Queries/s`, but all eight logs show tokens/s. See the view `mislabelled_rows`.
- **Three of 1,298 published GPU results disagree with their own log.** Two are off by 0.7% (5.0-0060) and one by 25% (5.0-0080). The published value is kept.
- **Ten rows have an unknown model size or precision.** Three GPU specs are blank because I found no comparable published figure.
- **Some GPUs have very few rows:** RTX 4090 has one; Arc Pro B50 and Jetson Thor have two each.

## Credit

Benchmark data: [MLPerf Inference](https://mlcommons.org/benchmarks/inference-datacenter/) results by MLCommons and its submitters, Apache License 2.0. This is an independent project, not an MLCommons result.
