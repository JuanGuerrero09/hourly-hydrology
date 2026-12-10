"""Gráficas de diagnóstico para los experimentos del Bloque 1 y Bloque 2 (EXPERIMENTS.md).

Incluye:
1. Curvas de entrenamiento (`train_loss` y `val_loss`).
2. Curvas CDF de NSE comparando experimentos (`E1`, `E1b`, `E2`, `E3`, etc.).
3. Scatter de ΔNSE (E1 - E3) vs. caudal medio o área de cuenca.
4. Proyección PCA 2D de la compuerta estática `i` de E1b (EA-LSTM).
5. Hidrogramas de eventos extremos en cuencas rápidas comparando E4 horario vs. E5 diario.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


def plot_training_histories(
    histories: dict[str, dict[str, list[float]]],
    figsize: tuple[float, float] = (10, 4.5),
) -> plt.Figure:
    """Grafica curvas de train_loss y val_loss por época para varios experimentos."""
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=False)
    for name, hist in histories.items():
        epochs = np.arange(1, len(hist["train_loss"]) + 1)
        axes[0].plot(epochs, hist["train_loss"], marker="o", markersize=3, label=name)
        axes[1].plot(epochs, hist["val_loss"], marker="o", markersize=3, label=name)

    axes[0].set_title("Pérdida de entrenamiento (train_loss)")
    axes[1].set_title("Pérdida de validación (val_loss)")
    for ax in axes:
        ax.set_xlabel("Época")
        ax.set_ylabel("Loss")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_nse_cdf(
    metrics_by_exp: dict[str, pd.DataFrame],
    xlim: tuple[float, float] = (-0.2, 1.0),
    title: str = "CDF de NSE en Test",
    ax: plt.Axes | None = None,
) -> plt.Figure:
    """Diagnóstico 1: Curvas de distribución acumulada (CDF) de NSE por cuenca."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
    else:
        fig = ax.figure

    for name, df in metrics_by_exp.items():
        vals = np.sort(df["nse"].dropna().to_numpy())
        cdf = np.arange(1, len(vals) + 1) / len(vals)
        med = float(np.median(vals))
        line, = ax.plot(vals, cdf, linewidth=2.0, label=f"{name} (med={med:.3f})")
        ax.axvline(med, color=line.get_color(), linestyle="--", alpha=0.45, linewidth=1.0)

    ax.set_xlim(*xlim)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("NSE en periodo Test (2014–2018)")
    ax.set_ylabel("Fracción acumulada de cuencas")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    return fig


def plot_delta_nse_scatter(
    metrics_e1: pd.DataFrame,
    metrics_e3: pd.DataFrame,
    basin_meta: pd.DataFrame,
    x_col: str = "q_mean",
    log_x: bool = False,
    ax: plt.Axes | None = None,
) -> plt.Figure:
    """Diagnóstico 2: Scatter de ΔNSE (E1 - E3) frente a caudal medio o área de cuenca."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
    else:
        fig = ax.figure

    common = metrics_e1.index.intersection(metrics_e3.index).intersection(basin_meta.index)
    delta = metrics_e1.loc[common, "nse"] - metrics_e3.loc[common, "nse"]
    x = basin_meta.loc[common, x_col]

    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.scatter(x, delta, alpha=0.75, edgecolors="white", linewidth=0.4, s=45)
    if log_x:
        ax.set_xscale("log")

    win_pct = 100.0 * float((delta > 0).mean())
    ax.set_xlabel(x_col)
    ax.set_ylabel("ΔNSE (E1 [NSE*] − E3 [MSE])")
    ax.set_title(f"Ganancia de NSE* sobre MSE (E1 gana en {win_pct:.1f}% de cuencas)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_ealstm_gate_pca(
    gates_df: pd.DataFrame,
    basin_meta: pd.DataFrame,
    color_col: str = "elev_mean",
    ax: plt.Axes | None = None,
) -> plt.Figure:
    """Diagnóstico 3: Proyección PCA 2D de la compuerta estática `i` de E1b (EA-LSTM)."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(7.2, 5.2))
    else:
        fig = ax.figure

    common = gates_df.index.intersection(basin_meta.index)
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(gates_df.loc[common].to_numpy())
    var_exp = pca.explained_variance_ratio_ * 100.0

    sc = ax.scatter(
        coords[:, 0],
        coords[:, 1],
        c=basin_meta.loc[common, color_col],
        cmap="viridis",
        s=55,
        alpha=0.85,
        edgecolors="white",
        linewidth=0.4,
    )
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label(color_col)
    ax.set_xlabel(f"PC1 ({var_exp[0]:.1f}% varianza)")
    ax.set_ylabel(f"PC2 ({var_exp[1]:.1f}% varianza)")
    ax.set_title(f"Compuerta estática i de EA-LSTM (E1b) coloreada por {color_col}")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_extreme_hydrographs(
    hourly_preds: dict[str, pd.DataFrame],
    daily_preds: dict[str, pd.DataFrame],
    basin_ids: list[str],
    window_days: int = 5,
    hourly_label: str = "E4 horario (L=336h)",
    daily_label: str = "E5 diario (mm/d ÷ 24)",
) -> plt.Figure:
    """Diagnóstico 4: Hidrogramas del evento máximo en Test (horario vs. diario).

    Escala el caudal diario (mm/d) dividiendo por 24 para superponerlo en mm/h
    y visualizar cómo la agregación diaria suaviza los picos horarios.
    """
    n = len(basin_ids)
    fig, axes = plt.subplots(n, 1, figsize=(10.5, 3.2 * n), sharex=False)
    if n == 1:
        axes = [axes]

    half = pd.Timedelta(days=window_days / 2)
    for ax, gid in zip(axes, basin_ids):
        df_h = hourly_preds[gid]
        peak_time = df_h["y_obs"].idxmax()
        t0, t1 = peak_time - half, peak_time + half
        sub_h = df_h.loc[t0:t1]

        ax.plot(sub_h.index, sub_h["y_obs"], color="black", linewidth=1.8, label="Observado (1h)")
        ax.plot(sub_h.index, sub_h["y_sim"], color="#1f77b4", linewidth=1.5, label=hourly_label)

        if gid in daily_preds:
            sub_d = daily_preds[gid].loc[t0.floor("D") : t1.ceil("D")]
            ax.step(
                sub_d.index + pd.Timedelta(hours=12),
                sub_d["y_sim"] / 24.0,
                where="mid",
                color="#d62728",
                linestyle="--",
                linewidth=1.5,
                label=daily_label,
            )

        ax.set_title(f"Cuenca {gid} — Evento máximo alrededor de {peak_time.strftime('%Y-%m-%d %H:%M')}")
        ax.set_ylabel("Caudal específico (mm/h)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    return fig
