"""Evaluación sobre el periodo Test y diagnósticos visuales (EXPERIMENTS.md).

Este módulo concentra toda la lógica reutilizable para que `scripts/evaluate.py`
y `notebooks/results.ipynb` solo importen funciones limpias:
1. Carga de configuración YAML + checkpoint `best_model.pt`.
2. Inferencia sobre el split `test` (2014-2018) reconstruyendo series (fecha, y_obs, y_sim) por cuenca.
3. Cálculo de métricas por cuenca (NSE, KGE, r, alpha, beta, FHV, FLV, delta_t_peak)
   y tabla resumen con mediana e IQR.
4. Extracción del vector de compuerta estática `i` de `E1b` (EA-LSTM) para PCA 2D.
5. Re-muestreo de predicciones horarias (`E4`) a paso diario para comparar contra `E5`.
"""

import json
from pathlib import Path
import pickle
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import yaml

from hourly_hydrology.data.dataset import HydroDataset
from hourly_hydrology.data.multifreq_dataset import MultiFreqDataset
from hourly_hydrology.metrics import delta_t_peak, fhv, flv, kge, nse
from hourly_hydrology.models.ealstm import HydrologyEALSTM
from hourly_hydrology.models.lstm import HydrologyLSTM
from hourly_hydrology.models.mflstm import HydrologyMFLSTM
from hourly_hydrology.models.mtslstm import HydrologyMTSLSTM


def load_config(config_path: Path) -> dict:
    """Lee un archivo YAML de experimento y devuelve su diccionario."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_history(history_path: Path) -> dict[str, list[float]]:
    """Lee el archivo `history.json` guardado tras el entrenamiento."""
    with open(history_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_trained_model(
    cfg: dict,
    checkpoint_path: Path,
    device: torch.device | None = None,
) -> torch.nn.Module:
    """Instancia el modelo según `cfg`, carga `best_model.pt` y lo deja en modo `.eval()`."""
    if device is None:
        device = torch.device("cpu")

    model_type = cfg["model"]
    if model_type == "lstm":
        model: torch.nn.Module = HydrologyLSTM(
            dyn_dim=cfg["dyn_dim"],
            stat_dim=cfg["stat_dim"] if cfg["use_static"] else 0,
            hidden_size=cfg["hidden_size"],
            dropout=cfg["dropout"],
        )
    elif model_type == "ealstm":
        model = HydrologyEALSTM(
            dyn_dim=cfg["dyn_dim"],
            stat_dim=cfg["stat_dim"],
            hidden_size=cfg["hidden_size"],
            dropout=cfg["dropout"],
        )
    elif model_type == "mflstm":
        model = HydrologyMFLSTM(
            dyn_dim=cfg["dyn_dim"],
            stat_dim=cfg["stat_dim"],
            hidden_size=cfg["hidden_size"],
            embed_dim=cfg.get("embed_dim", 8),
            dropout=cfg["dropout"],
        )
    elif model_type == "mtslstm":
        model = HydrologyMTSLSTM(
            dyn_dim=cfg["dyn_dim"],
            stat_dim=cfg["stat_dim"],
            hidden_size=cfg["hidden_size"],
            dropout=cfg["dropout"],
            predict_daily=bool(cfg.get("predict_daily", False)),
        )
    else:
        raise ValueError(
            f"Tipo de modelo no soportado: '{model_type}'."
        )

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def predict_test_by_basin(
    model: torch.nn.Module,
    cfg: dict,
    device: torch.device | None = None,
    batch_size: int = 512,
    gauge_ids: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Ejecuta inferencia sobre el split `test` y agrupa resultados por `gauge_id`.

    Returns:
        Diccionario `{gauge_id: DataFrame}` con índice `date` y columnas `["y_obs", "y_sim"]`.
    """
    if device is None:
        device = torch.device("cpu")

    data_cfg = cfg["data"]
    ds_mode = cfg.get("dataset_mode")
    if ds_mode in ("mf", "mts"):
        test_ds: HydroDataset | MultiFreqDataset = MultiFreqDataset(
            hourly_dir=Path(data_cfg["daily_dir"]),
            static_path=Path(data_cfg["static_path"]),
            stats_path=Path(data_cfg["stats_path"]),
            split="test",
            mode=ds_mode,
            gauge_ids=gauge_ids,
        )
    else:
        test_ds = HydroDataset(
            daily_dir=Path(data_cfg["daily_dir"]),
            static_path=Path(data_cfg["static_path"]),
            stats_path=Path(data_cfg["stats_path"]),
            split="test",
            seq_len=cfg["seq_len"],
            gauge_ids=gauge_ids,
        )

    loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2 if device.type == "cuda" else 0,
        pin_memory=(device.type == "cuda"),
    )

    obs_chunks: list[np.ndarray] = []
    sim_chunks: list[np.ndarray] = []
    for x_dyn, x_stat, y, _ in loader:
        x_dyn = x_dyn.to(device)  # [B, L, D_dyn]
        if cfg["use_static"]:
            out = model(x_dyn, x_stat.to(device))
        else:
            out = model(x_dyn, None)
        y_hat = out[0] if isinstance(out, tuple) else out  # [B] (caudal horario)
        obs_chunks.append(y.numpy())
        sim_chunks.append(y_hat.cpu().numpy())

    all_obs = np.concatenate(obs_chunks)
    all_sim = np.concatenate(sim_chunks)

    basin_records: dict[str, list[tuple[pd.Timestamp, float, float]]] = {}
    for idx in range(len(test_ds)):
        gid, date = test_ds.get_sample_info(idx)
        basin_records.setdefault(gid, []).append(
            (date, float(all_obs[idx]), float(all_sim[idx]))
        )

    basin_dfs: dict[str, pd.DataFrame] = {}
    for gid, records in basin_records.items():
        df = pd.DataFrame(records, columns=["date", "y_obs", "y_sim"])
        basin_dfs[gid] = df.set_index("date").sort_index()
    return basin_dfs


def compute_basin_metrics(
    predictions: dict[str, pd.DataFrame],
    include_peak_timing: bool = False,
) -> pd.DataFrame:
    """Calcula métricas hidrológicas por cuenca sobre el periodo Test."""
    rows: list[dict[str, float | str]] = []
    for gid, df in predictions.items():
        obs = df["y_obs"].to_numpy()
        sim = df["y_sim"].to_numpy()

        kge_res = kge(obs, sim)
        row: dict[str, float | str] = {
            "gauge_id": gid,
            "nse": nse(obs, sim),
            "kge": kge_res["kge"],
            "r": kge_res["r"],
            "alpha": kge_res["alpha"],
            "beta": kge_res["beta"],
            "fhv": fhv(obs, sim),
            "flv": flv(obs, sim),
        }
        if include_peak_timing:
            row["delta_t_peak"] = delta_t_peak(obs, sim)
        rows.append(row)

    return pd.DataFrame(rows).set_index("gauge_id").sort_index()


def summarize_metrics(metrics_df: pd.DataFrame) -> pd.DataFrame:
    """Resume una tabla por cuenca en mediana, Q25, Q75 e IQR (EXPERIMENTS.md)."""
    q25 = metrics_df.quantile(0.25)
    q75 = metrics_df.quantile(0.75)
    return pd.DataFrame(
        {
            "median": metrics_df.median(),
            "q25": q25,
            "q75": q75,
            "iqr": q75 - q25,
        }
    )


def build_comparison_table(
    metrics_by_exp: dict[str, pd.DataFrame],
    cols: list[str] | None = None,
) -> pd.DataFrame:
    """Arma una tabla comparativa con 'mediana (IQR)' para todos los experimentos."""
    if cols is None:
        cols = ["nse", "kge", "r", "alpha", "beta", "fhv", "flv"]

    rows: dict[str, dict[str, str]] = {}
    for exp_name, df in metrics_by_exp.items():
        summary = summarize_metrics(df)
        row: dict[str, str] = {}
        for col in cols:
            if col in summary.index:
                med = summary.loc[col, "median"]
                iqr = summary.loc[col, "iqr"]
                row[col] = f"{med:.3f} ({iqr:.3f})"
        rows[exp_name] = row
    return pd.DataFrame.from_dict(rows, orient="index")


@torch.no_grad()
def extract_ealstm_input_gates(
    model: HydrologyEALSTM,
    cfg: dict,
    device: torch.device | None = None,
) -> pd.DataFrame:
    """Extrae el vector de compuerta estática `i` ([128]) para cada cuenca de E1b."""
    if device is None:
        device = torch.device("cpu")

    data_cfg = cfg["data"]
    with open(Path(data_cfg["stats_path"]), "r", encoding="utf-8") as f:
        stats = json.load(f)

    static_cols = stats["static_cols"]
    stat_mean = np.array([stats["stat_mean"][c] for c in static_cols], dtype=np.float32)
    stat_std = np.array([stats["stat_std"][c] for c in static_cols], dtype=np.float32)

    df_static = pd.read_csv(Path(data_cfg["static_path"]), index_col="gauge_id")
    x_stat = (df_static[static_cols].to_numpy(dtype=np.float32) - stat_mean) / stat_std
    x_stat_t = torch.from_numpy(x_stat).to(device)  # [N_basins, D_stat]

    i_gates = model.get_input_gate(x_stat_t).cpu().numpy()  # [N_basins, H]
    cols = [f"i_{j:03d}" for j in range(i_gates.shape[1])]
    return pd.DataFrame(i_gates, index=df_static.index, columns=cols)


def resample_hourly_predictions_to_daily(
    hourly_preds: dict[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """Agrega predicciones horarias (`mm/h`) a diario (`mm/d`) con `min_count=24` para E5."""
    return {
        gid: df.resample("D").sum(min_count=24)
        for gid, df in hourly_preds.items()
    }


def summarize_by_basin_group(
    metrics_by_exp: dict[str, pd.DataFrame],
    basin_meta: pd.DataFrame,
    group_col: str = "stratum",
    metric: str = "nse",
) -> pd.DataFrame:
    """Calcula la mediana de `metric` agrupada por tipo de cuenca (ej. `stratum` o clase de área)."""
    cols: dict[str, pd.Series] = {}
    for exp_name, df in metrics_by_exp.items():
        common = df.index.intersection(basin_meta.index)
        joined = df.loc[common, [metric]].join(basin_meta.loc[common, [group_col]])
        cols[exp_name] = joined.groupby(group_col, observed=True)[metric].median()

    counts = basin_meta[group_col].value_counts()
    out = pd.DataFrame(cols)
    out.insert(0, "n_basins", counts.reindex(out.index))
    return out.sort_index()


def save_eval_cache(payload: dict[str, Any], path: Path) -> None:
    """Guarda en disco (pickle) las predicciones y métricas de test para evitar re-ejecutar inferencia."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_eval_cache(path: Path) -> dict[str, Any]:
    """Carga el diccionario de predicciones y métricas previamente guardado con `save_eval_cache`."""
    with open(path, "rb") as f:
        return pickle.load(f)
