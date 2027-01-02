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

### Block 4: Nested-safe PUB-642 with AIFS-compatible forcings (test 2019-2024)

All 642 fast-responding catchments (`50-500 km^2`, >=90% data completeness, >=95% area inside Germany) trained with the 7 basin-averaged forcings matching ECMWF AIFS surface variables (`tp`, `2t`, `ssrd`, `sp`, `2d`/RH, `10u`/`10v`, `tcc`; excluding 1 km radar `precipitation_stdev`). Catchment polygons from `CAMELS_DE_1h_catchments.gpkg` are grouped by connected components (>=5% area overlap -> 452 independent components) so no nested pair crosses train and test splits: 530 `Seen-Temporal` basins (2001-2015 train, 2016-2018 val), 68 `PUB-Nearby` basins in the same hydroclimatic regions (0% polygon overlap), and 44 `PUB-Regime` basins held out as a complete Northern Lowlands block (`elev_mean < 200 m`, median sand 62.5%).

| Run | Model (params, L4 s/ep) | Group | NSE | KGE | r | alpha | beta | FHV (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| E8a | MF-LSTM (77k, 448s) | Seen (530) | 0.747 (0.190) | 0.725 (0.194) | 0.894 (0.060) | 0.96 (0.27) | 1.12 (0.26) | -0.7 (27.5) |
| E8a | MF-LSTM (77k, 448s) | PUB-Nearby (68) | 0.549 (0.407) | 0.470 (0.403) | 0.878 (0.101) | 0.94 (0.67) | 1.18 (0.51) | -2.3 (58.1) |
| E8a | MF-LSTM (77k, 448s) | PUB-Regime (44) | -1.024 (8.152) | -0.314 (2.216) | 0.793 (0.126) | 1.90 (1.86) | 1.78 (1.72) | 60.1 (145.8) |
| E8d | MF-LSTM matched (186.5k, 467s) | Seen (530) | 0.747 (0.236) | 0.717 (0.215) | 0.900 (0.055) | 1.02 (0.27) | 1.16 (0.26) | 4.0 (26.0) |
| E8d | MF-LSTM matched (186.5k, 467s) | PUB-Nearby (68) | 0.561 (0.535) | 0.487 (0.451) | 0.869 (0.095) | 0.95 (0.56) | 1.16 (0.58) | -3.5 (56.3) |
| E8d | MF-LSTM matched (186.5k, 467s) | PUB-Regime (44) | -24.733 (43.318) | -3.609 (4.680) | 0.823 (0.137) | 4.45 (3.70) | 3.50 (4.94) | 279.3 (267.2) |
| E8b | MTS-LSTM (186k, 704s) | Seen (530) | 0.762 (0.210) | 0.731 (0.190) | 0.900 (0.056) | 0.96 (0.26) | 1.13 (0.26) | 0.2 (26.8) |
| E8b | MTS-LSTM (186k, 704s) | PUB-Nearby (68) | 0.635 (0.473) | 0.508 (0.407) | 0.874 (0.093) | 0.93 (0.45) | 1.14 (0.50) | -5.2 (48.0) |
| E8b | MTS-LSTM (186k, 704s) | PUB-Regime (44) | -7.348 (15.788) | -1.879 (2.408) | 0.810 (0.120) | 2.80 (2.50) | 2.06 (2.27) | 120.1 (170.8) |
| E8c | MTS-LSTM + Cons. (186k, 773s) | Seen (530) | 0.762 (0.195) | 0.747 (0.209) | 0.905 (0.054) | 0.98 (0.23) | 1.15 (0.24) | 2.1 (22.8) |
| E8c | MTS-LSTM + Cons. (186k, 773s) | PUB-Nearby (68) | 0.610 (0.487) | 0.558 (0.427) | 0.886 (0.075) | 0.98 (0.48) | 1.17 (0.49) | -1.3 (41.2) |
| E8c | MTS-LSTM + Cons. (186k, 773s) | PUB-Regime (44) | -4.265 (10.906) | -0.635 (2.368) | 0.681 (0.228) | 2.04 (2.53) | 1.82 (2.42) | 88.0 (228.3) |

At matched parameter count (186k), MTS-LSTM remains ahead of MF-LSTM (`E8d`) across all three spatial groups, showing an architectural advantage. Under regime shift (`PUB-Regime`), temporal correlation stays high (`r = 0.79-0.82`), and keeping parameter count smaller (`E8a`, 77k) rather than architecture alone limits volume (`beta`) and amplitude (`alpha`) overestimation on flat sandy soils.

Full diagnostic plots (CDF curves, KGE decomposition, Germany maps, EA-LSTM input-gate PCA, and flood hydrographs) are in `notebooks/results.ipynb`, `notebooks/pub642_analysis.ipynb` (Spanish), and `notebooks/pub642_analysis_en.ipynb` (English). The detailed experimental protocol is in `EXPERIMENTS.md`.

## Repository layout

```text
.
├── configs/                 # YAML configs for E1 through E8c
├── notebooks/
│   ├── colab_runner.ipynb         # Thin launcher for Blocks 1-3 on Google Colab
│   ├── colab_pub642_runner.ipynb  # Colab L4 launcher for Block 4 (PUB-642)
│   ├── results.ipynb              # Evaluation tables and plots (Blocks 1-3)
│   ├── pub642_analysis.ipynb      # Step-by-step PUB-642 analysis (Spanish)
│   └── pub642_analysis_en.ipynb   # Step-by-step PUB-642 analysis (English)
├── scripts/
│   ├── 01_explore_and_sample.py     # Stratified catchment sampling
│   ├── 02_preprocess_and_scale.py   # Daily aggregation (100 basins, 2001-2018)
│   ├── 03_preprocess_hourly.py      # Hourly prep (35 basins, 2001-2018)
│   ├── 04_preprocess_spatial_50.py  # Hourly prep (50 basins, 2001-2024, 40/10 split)
│   ├── 05_preprocess_pub_642.py     # Nested-safe PUB-642 prep (7 AIFS forcings, .npz)
│   ├── smoke_test.py                # Fast CPU sanity check (2 basins, 2 epochs)
│   ├── run_experiment.py            # Main training entry point from YAML config
│   ├── eval_spatial_50.py           # GPU evaluation for E7a/E7b/E7c (seen vs. unseen)
│   ├── eval_pub_642.py              # GPU evaluation for E8a/E8b/E8c (3 PUB groups)
│   └── plot_pub642_map.py           # Germany polygon map for PUB-642 spatial split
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
uv run python scripts/05_preprocess_pub_642.py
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
uv run python scripts/run_experiment.py --config configs/e8a_mflstm_pub642.yaml
```

For spatial split evaluation:

```bash
uv run python scripts/eval_spatial_50.py --outputs-root outputs
uv run python scripts/eval_pub_642.py --outputs-root outputs
```

## Project timeline

| Date | Milestone |
| :--- | :--- |
| 2026-11-29 | Initial repository setup and experimental protocol (`EXPERIMENTS.md`). |
| 2026-12-09 | Block 1 complete: daily regional baselines (`E1`–`E3`) with `LSTM`, `EA-LSTM`, and `NSE*` vs. `MSE` loss on 100 basins. |
| 2026-12-10 | Block 2 hourly pipeline (`E4` 168 h / 336 h and `E5` daily on 35 fast-responding catchments). |
| 2026-12-11 | Implemented `MF-LSTM` (`E6a`) and `MTS-LSTM` (`E6b`) for 1-year hourly memory, plus evaluation and diagnostic plots (`results.ipynb`). |
| 2026-12-14 | Added dual-head `MTS-LSTM` with cross-timescale consistency loss (`E7c`) and 50-basin spatial split (`E7a`–`E7c`, 40 seen / 10 unseen, 2001–2024). |
| 2026-12-26 | Scaled to `PUB-642` (`E8a`–`E8c`): 642 catchments (`50–500 km^2`), 7 AIFS-compatible forcings, geometric nested-catchment control (452 connected components, 0% overlap), and L4 Colab runner. |
| 2026-12-27 | Completed `E8a`, `E8b`, and `E8c` training and test evaluation (2019–2024) on `Seen (530)`, `PUB-Nearby (68)`, and `PUB-Regime` Northern Lowlands (`44`). |
| 2026-12-28 | Added bilingual step-by-step analysis notebooks (`pub642_analysis.ipynb`, `pub642_analysis_en.ipynb`) and Germany polygon map script (`plot_pub642_map.py`). |
| 2027-01-02 | Trained and evaluated parameter-matched `MF-LSTM` (`E8d`, `hidden_size=205`, 186.5k params) to separate architecture vs. capacity effects across all 642 basins. |

## References

- Kratzert, F., Klotz, D., Brenner, C., Schulz, K., & Herrnegger, M. (2018). Rainfall-runoff modelling using Long Short-Term Memory (LSTM) networks. *Hydrology and Earth System Sciences*, 22(11), 6005-6022.
- Kratzert, F., Klotz, D., Shalev, G., Klambauer, G., Hochreiter, S., & Nearing, G. (2019). Towards learning universal, regional, and local hydrological behaviors via machine learning. *Hydrology and Earth System Sciences*, 23(12), 5089-5110.
- Gauch, M., Kratzert, F., Klotz, D., Nearing, G., Lin, J., & Hochreiter, S. (2021). Rainfall-runoff prediction at multiple timescales with a single Long Short-Term Memory network. *Hydrology and Earth System Sciences*, 25(4), 2045-2062.
- Acuña Espinoza, E., Loritz, R., Álvarez Chaves, M., Bäuerle, N., & Ehret, U. (2025). Everything everywhere all at once: A single-cell LSTM network unifying multi-frequency, missing data, and discharge assimilation for robust operational flood forecasting. *Hydrology and Earth System Sciences*.
- Dolich, A., et al. (2026). CAMELS-DE-1h: hourly hydro-meteorological time series and catchment attributes for Germany. *Earth System Science Data*.
- Lang, S., et al. (2024). AIFS — ECMWF's data-driven forecasting system. *arXiv preprint arXiv:2406.01465*.
