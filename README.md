# hourly-hydrology

PyTorch implementation of regional rainfall-runoff models on German catchments from CAMELS-DE-1h (Dolich et al., 2026). The codebase starts with daily regional LSTM baselines and moves to hourly multi-timescale forecasting and spatial generalization on ungauged basins.

This repository is part of my MSc thesis in Flood Risk Management at IHE Delft, developed in collaboration with ECMWF.

## Models and loss functions

Four recurrent architectures are implemented under `src/hourly_hydrology/models/`:

- `HydrologyLSTM` (`lstm.py`): single-layer LSTM with static catchment attributes concatenated at each time step (Kratzert et al., 2018), or dynamic inputs only for ablation runs.
- `HydrologyEALSTM` (`ealstm.py`): Entity-Aware LSTM where static attributes compute a fixed input gate per catchment, while meteorological forcings drive the dynamic gates (Kratzert et al., 2019).
- `HydrologyMFLSTM` (`mflstm.py`): Multi-Frequency LSTM that compresses a full year (8,760 hours) into 313 steps (24 weekly, 193 daily, and 96 hourly), projects each timescale with its own linear embedding layer, and runs a single LSTM over the combined sequence (Acuña Espinoza et al., 2025).
- `HydrologyMTSLSTM` (`mtslstm.py`): Multi-Timescale LSTM with a daily branch (351 days) that transfers its hidden and cell states through linear layers into an hourly branch (336 hours), following Gauch et al. (2021). An optional dual-head mode also predicts daily discharge and adds a cross-timescale consistency penalty between the daily output and the 24-hour mean of hourly predictions.

All models are trained with the basin-normalized `NSE*` loss (Kratzert et al., 2019), using `eps = 0.1` mm/d for daily runs and `eps = 0.005` mm/h for hourly runs. Masked MSE is included for comparison. Normalization statistics (global z-scores for dynamic and static features, and per-basin discharge standard deviation) are computed strictly on the training split and saved to disk before validation or testing.

## Experiments and results

All metrics below are reported as **median (IQR)** across catchments on the held-out test period.

### Block 1: Daily baselines (100 catchments, test 2014-2018)

Trained on 2001-2010 and validated on 2011-2013 using 365-day input sequences (`hidden_size=128`, `dropout=0.4`).

| Run | Model | Static attrs | Loss | NSE | KGE | FHV (%) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| E1 | LSTM | Yes | NSE* | 0.731 (0.192) | 0.755 (0.180) | -7.64 (18.57) |
| E1b | EA-LSTM | Input gate | NSE* | 0.650 (0.292) | 0.634 (0.191) | -4.91 (29.01) |
| E2 | LSTM | No | NSE* | 0.504 (0.269) | 0.501 (0.296) | -33.96 (37.88) |
| E3 | LSTM | Yes | MSE | 0.757 (0.193) | 0.753 (0.143) | -6.02 (22.13) |

### Block 2: Hourly vs. daily on 35 catchments (test 2014-2018)

Subset of 35 small and medium catchments (50-500 km^2) with complete hourly records. Short hourly lookbacks (7 and 14 days) lose seasonal water-balance memory; compressing a full year with MF-LSTM or MTS-LSTM recovers most of the gap.

| Run | Model | Lookback | Resolution | NSE | KGE | FHV (%) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| E4 (168h) | LSTM | 168 h (7 d) | Hourly | 0.383 (0.335) | 0.575 (0.163) | 1.13 (18.42) |
| E4 (336h) | LSTM | 336 h (14 d) | Hourly | 0.534 (0.290) | 0.653 (0.214) | -6.08 (18.50) |
| E6a | MF-LSTM | 1 yr (313 steps) | Hourly | 0.688 (0.157) | 0.728 (0.168) | -1.17 (19.88) |
| E6b | MTS-LSTM | 1 yr (351d + 336h) | Hourly | 0.645 (0.162) | 0.750 (0.128) | -3.37 (19.28) |
| E5 | LSTM | 365 d | Daily | 0.746 (0.173) | 0.751 (0.104) | -9.11 (16.05) |

### Block 3: Spatial split on 50 catchments (test 2019-2024)

Fifty catchments split into 40 training catchments (2001-2015 train, 2016-2018 val) and 10 unseen catchments for prediction in ungauged basins (PUB). Scaler statistics are computed only on the 40 training catchments during 2001-2015.

| Run | Model | Group | NSE | KGE | FHV (%) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| E7a | MF-LSTM | 40 seen | 0.760 (0.117) | 0.768 (0.098) | -6.56 (20.03) |
| E7a | MF-LSTM | 10 unseen | 0.646 (1.698) | 0.471 (0.671) | 8.08 (65.00) |
| E7b | MTS-LSTM | 40 seen | 0.759 (0.120) | 0.757 (0.129) | -10.63 (21.34) |
| E7b | MTS-LSTM | 10 unseen | 0.609 (2.401) | 0.584 (0.910) | 7.01 (83.29) |
| E7c | MTS-LSTM (dual head + consistency) | 40 seen | 0.773 (0.121) | 0.765 (0.148) | -8.86 (16.64) |
| E7c | MTS-LSTM (dual head + consistency) | 10 unseen | 0.584 (1.566) | 0.413 (0.420) | 5.58 (71.69) |

Full diagnostic plots (CDF curves, EA-LSTM input-gate PCA, hydrographs, and per-stratum breakdowns) are in `notebooks/results.ipynb`, and the detailed experimental protocol is in `EXPERIMENTS.md`.

## Repository layout

```text
.
├── configs/                 # YAML configs for E1 through E7c
├── notebooks/
│   ├── colab_runner.ipynb   # Thin launcher for GPU training on Google Colab
│   └── results.ipynb        # Evaluation tables and diagnostic plots
├── scripts/
│   ├── 01_explore_and_sample.py     # Stratified catchment sampling
│   ├── 02_preprocess_and_scale.py   # Daily aggregation (100 basins, 2001-2018)
│   ├── 03_preprocess_hourly.py      # Hourly prep (35 basins, 2001-2018)
│   ├── 04_preprocess_spatial_50.py  # Hourly prep (50 basins, 2001-2024, 40/10 split)
│   ├── smoke_test.py                # Fast CPU sanity check (2 basins, 2 epochs)
│   ├── run_experiment.py            # Main training entry point from YAML config
│   └── eval_spatial_50.py           # GPU evaluation for E7a/E7b/E7c (seen vs. unseen)
├── src/hourly_hydrology/
│   ├── data/                # HydroDataset and MultiFreqDataset (MF / MTS)
│   ├── models/              # lstm.py, ealstm.py, mflstm.py, mtslstm.py
│   ├── losses.py            # NSE* loss, masked MSE, cross-timescale consistency
│   ├── metrics.py           # NSE, KGE (r, alpha, beta), FHV, FLV, peak timing error
│   ├── train.py             # Training loop, gradient clipping, early stopping, resume
│   ├── evaluation.py        # Per-basin inference and summary tables
│   └── plots.py             # CDF, scatter, PCA, and hydrograph plotting helpers
└── tests/                   # Unit tests for datasets, losses, metrics, and models
```

## Setup and usage

The project uses Python 3.11+ and [uv](https://docs.astral.sh/uv/) for dependency management. By default, `pyproject.toml` installs CPU-only PyTorch for local development and testing; full trainings are run on GPU (for example on Google Colab).

```bash
uv sync
```

### 1. Prepare CAMELS-DE-1h data

Place the extracted CAMELS-DE-1h dataset under `data/raw/CAMELS-DE-1h/` (and optionally the archive at `data/raw/CAMELS-DE-1h.zip`), then run the preprocessing steps for the block you need:

```bash
uv run python scripts/01_explore_and_sample.py
uv run python scripts/02_preprocess_and_scale.py
uv run python scripts/03_preprocess_hourly.py
uv run python scripts/04_preprocess_spatial_50.py
```

### 2. Run tests and smoke check

```bash
uv run python -m pytest -v
uv run python scripts/smoke_test.py
```

### 3. Train and evaluate

Any experiment can be launched from its YAML config. Training automatically resumes from `last_checkpoint.pt` if present (pass `--no-resume` to start from epoch 1).

```bash
uv run python scripts/run_experiment.py --config configs/e1_lstm_daily.yaml
uv run python scripts/run_experiment.py --config configs/e7c_mtslstm_consistent_spatial50.yaml
```

For the 50-basin spatial split evaluation:

```bash
uv run python scripts/eval_spatial_50.py --outputs-root outputs
```

## References

- Kratzert, F., Klotz, D., Brenner, C., Schulz, K., & Herrnegger, M. (2018). Rainfall-runoff modelling using Long Short-Term Memory (LSTM) networks. *Hydrology and Earth System Sciences*, 22(11), 6005-6022.
- Kratzert, F., Klotz, D., Shalev, G., Klambauer, G., Hochreiter, S., & Nearing, G. (2019). Towards learning universal, regional, and local hydrological behaviors via machine learning. *Hydrology and Earth System Sciences*, 23(12), 5089-5110.
- Gauch, M., Kratzert, F., Klotz, D., Nearing, G., Lin, J., & Hochreiter, S. (2021). Rainfall-runoff prediction at multiple timescales with a single Long Short-Term Memory network. *Hydrology and Earth System Sciences*, 25(4), 2045-2062.
- Acuña Espinoza, E., Loritz, R., Álvarez Chaves, M., Bäuerle, N., & Ehret, U. (2025). Everything everywhere all at once: A single-cell LSTM network unifying multi-frequency, missing data, and discharge assimilation for robust operational flood forecasting. *Hydrology and Earth System Sciences*.
- Dolich, A., et al. (2026). CAMELS-DE-1h: hourly hydro-meteorological time series and catchment attributes for Germany. *Earth System Science Data*.
