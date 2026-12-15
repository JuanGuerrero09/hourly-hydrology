"""Generate high-contrast grayscale/B&W diagrams, cover, and display equations for Kindle EPUB."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_epub_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

BASE_DIR = Path("/home/juanguerrero09/hourly-hydrology/docs/epub_builder")
DIAG_DIR = BASE_DIR / "assets" / "diagrams"
EQ_DIR = BASE_DIR / "assets" / "equations"
DIAG_DIR.mkdir(parents=True, exist_ok=True)
EQ_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#111111",
    "axes.linewidth": 1.1,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
})


def box(ax, x, y, w, h, text, fc="#F2F2F2", ec="#111111", lw=1.3, fontsize=9.5,
        bold=False, radius=0.02, text_color="#111111", ls="-", zorder=3):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.008,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder
    )
    ax.add_patch(p)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", fontsize=fontsize,
        fontweight="bold" if bold else "normal", color=text_color,
        linespacing=1.22, zorder=zorder + 1
    )
    return p


def arrow(ax, x1, y1, x2, y2, lw=1.3, ls="-", rad=0.0, color="#111111"):
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=6,head_width=3.5",
        linewidth=lw, linestyle=ls, color=color,
        connectionstyle=f"arc3,rad={rad}"
    )
    ax.add_patch(a)
    return a


def setup_canvas(figsize=(9, 4.8), xlim=(0, 1), ylim=(0, 1)):
    fig, ax = plt.subplots(figsize=figsize, dpi=220)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    return fig, ax


def save_fig(fig, path: Path, pad=0.08):
    fig.savefig(path, dpi=220, bbox_inches="tight", pad_inches=pad, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 1. COVER IMAGE (Kindle portrait 1200x1800)
# ---------------------------------------------------------------------------
def make_cover():
    fig, ax = plt.subplots(figsize=(6, 9), dpi=200)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Dark header band
    ax.add_patch(patches.Rectangle((0, 0.56), 1, 0.44, facecolor="#111111", edgecolor="none"))
    ax.add_patch(patches.Rectangle((0.06, 0.53), 0.88, 0.006, facecolor="#111111", edgecolor="none"))

    ax.text(0.08, 0.91, "GUÍA TEÓRICA Y PRÁCTICA COMPLETA", color="#CCCCCC",
            fontsize=10.5, fontweight="bold", ha="left")
    ax.text(0.08, 0.78, "Deep Learning para\nHidrología Horaria y\nDownscaling de\nPrecipitación",
            color="white", fontsize=23, fontweight="bold", ha="left", va="center", linespacing=1.18)
    ax.text(0.08, 0.60, "De las fundaciones (CNN, U-Net, LSTM, GNN, CRPS)\na Kratzert (2018), CAMELS-DE-1h (2026) y modelos acoplados",
            color="#DDDDDD", fontsize=9.8, ha="left", va="center", linespacing=1.35)

    # Stylized hydrograph + rainfall hyetograph illustration in middle band
    x = np.linspace(0.08, 0.92, 240)
    # Rainfall bars (inverted from top of plot area y=0.49)
    rng = np.random.default_rng(42)
    bar_x = np.linspace(0.10, 0.90, 32)
    rain = np.exp(-((bar_x - 0.34) / 0.06) ** 2) * 0.11 + np.exp(-((bar_x - 0.68) / 0.08) ** 2) * 0.14
    rain += rng.uniform(0, 0.012, size=bar_x.shape) * (rain > 0.01)
    for bx, r in zip(bar_x, rain):
        ax.add_patch(patches.Rectangle((bx - 0.009, 0.49 - r), 0.018, r,
                                       facecolor="#555555", edgecolor="#111111", lw=0.5))

    # Ensemble hydrograph trajectories + observed bold curve
    base_q = 0.21 + 0.12 * np.exp(-((x - 0.40) / 0.075) ** 2) + 0.17 * np.exp(-((x - 0.75) / 0.095) ** 2)
    for m in range(7):
        shift = (m - 3) * 0.008
        scale = 1.0 + (m - 3) * 0.05
        qm = 0.21 + (base_q - 0.21) * scale + 0.006 * np.sin(25 * x + m)
        ax.plot(np.clip(x + shift, 0.08, 0.92), qm, color="#999999", lw=0.9, alpha=0.85)
    ax.plot(x, base_q, color="#111111", lw=2.2)
    ax.plot([0.08, 0.92], [0.19, 0.19], color="#111111", lw=1.0)
    ax.text(0.08, 0.50, "Precipitación downscaled (1 h, 4 km)", fontsize=8, color="#333333")
    ax.text(0.08, 0.165, "Ensamble de caudal horario Q(t)  |  CAMELS-DE-1h + precipscaler", fontsize=8, color="#333333")

    # Footer metadata
    ax.add_patch(patches.Rectangle((0.06, 0.13), 0.88, 0.003, facecolor="#333333", edgecolor="none"))
    ax.text(0.08, 0.085, "Repositorios: hourly-hydrology  |  precipscaler  |  emma_downscaler",
            fontsize=7.6, color="#222222", fontweight="bold")
    ax.text(0.08, 0.050, "Síntesis técnica y marco de tesis MSc (IHE Delft / ECMWF)  •  Edición Kindle",
            fontsize=7.6, color="#444444")

    fig.savefig(DIAG_DIR / "cover.png", dpi=200, bbox_inches="tight", pad_inches=0.0, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. ARCHITECTURE & CONCEPTUAL DIAGRAMS (16 figures)
# ---------------------------------------------------------------------------
def make_diagrams():
    # D01: Tensor conventions [B, L, D] vs [B, M, C, T, H, W]
    fig, ax = setup_canvas((9, 4.2))
    ax.text(0.5, 0.95, "Convenciones de tensores en hidrología y downscaling", ha="center",
            fontsize=11.5, fontweight="bold")
    box(ax, 0.03, 0.52, 0.44, 0.34,
        "Hidrología regional (series de cuenca)\n\n"
        "X_dyn:  [B, L, D_dyn]   (ej. 256, 365, 4)\n"
        "X_stat: [B, D_stat]     (ej. 256, 12)\n"
        "Y:      [B]             (caudal en t = L)",
        fc="#F5F5F5", fontsize=9)
    box(ax, 0.53, 0.52, 0.44, 0.34,
        "Downscaling probabilístico (campos 3D)\n\n"
        "X:      [B, C_in, T, H, W]\n"
        "Z:      [B, M, C_z, T, H, W]\n"
        "Y_hat:  [B, M, T, H, W] (ej. 2, 4, 6, 224, 176)",
        fc="#EFEFEF", fontsize=9)
    box(ax, 0.08, 0.10, 0.84, 0.28,
        "Puente físico (agregación conservativa por polígono de cuenca)\n"
        "Campo horario downscaled [M, T, H, W]  -->  Promedio ponderado por área en cada cuenca b  -->  [M, T, D_dyn]\n"
        "Regla de cero fuga de datos: medias, desviaciones estándar y s_b se calculan solo en el split train.",
        fc="#FFFFFF", lw=1.4, fontsize=8.8)
    arrow(ax, 0.75, 0.52, 0.65, 0.39)
    arrow(ax, 0.35, 0.39, 0.25, 0.52)
    save_fig(fig, DIAG_DIR / "d01_tensors_bridge.png")

    # D02: U-Net + (2+1)D TimeMix & Bilinear Upsampling
    fig, ax = setup_canvas((9.2, 5.0))
    ax.text(0.5, 0.96, "Arquitectura U-Net con bloques (2+1)D y skip connections", ha="center",
            fontsize=11.5, fontweight="bold")
    # Encoder
    box(ax, 0.04, 0.74, 0.20, 0.13, "Encoder 1 (C=32)\n224 x 176\nConv2d + TimeMix", fc="#F2F2F2", fontsize=8.2)
    box(ax, 0.12, 0.52, 0.20, 0.13, "Encoder 2 (C=64)\n112 x 88\nConv2d + TimeMix", fc="#E8E8E8", fontsize=8.2)
    box(ax, 0.20, 0.30, 0.20, 0.13, "Encoder 3 (C=128)\n56 x 44\nConv2d + TimeMix", fc="#DCDCDC", fontsize=8.2)
    # Bottleneck
    box(ax, 0.36, 0.08, 0.28, 0.14, "Bottleneck (C=256)\n28 x 22\nFiLM(z, lead time, fase)", fc="#222222",
        text_color="white", bold=True, fontsize=8.4)
    # Decoder
    box(ax, 0.60, 0.30, 0.20, 0.13, "Decoder 3 (C=128)\nBilinear Up + Conv\n+ TimeMix", fc="#DCDCDC", fontsize=8.2)
    box(ax, 0.68, 0.52, 0.20, 0.13, "Decoder 2 (C=64)\nBilinear Up + Conv\n+ TimeMix", fc="#E8E8E8", fontsize=8.2)
    box(ax, 0.76, 0.74, 0.20, 0.13, "Decoder 1 (C=32)\nBilinear Up + Conv\nHead ReLU / expm1", fc="#F2F2F2", fontsize=8.2)

    arrow(ax, 0.14, 0.74, 0.19, 0.66)
    arrow(ax, 0.22, 0.52, 0.27, 0.44)
    arrow(ax, 0.30, 0.30, 0.42, 0.23)
    arrow(ax, 0.58, 0.23, 0.70, 0.30)
    arrow(ax, 0.73, 0.44, 0.78, 0.52)
    arrow(ax, 0.81, 0.66, 0.86, 0.74)

    # Skip connections
    arrow(ax, 0.24, 0.805, 0.755, 0.805, ls="--", lw=1.1)
    arrow(ax, 0.32, 0.585, 0.675, 0.585, ls="--", lw=1.1)
    arrow(ax, 0.40, 0.365, 0.595, 0.365, ls="--", lw=1.1)
    ax.text(0.50, 0.825, "Skip connections (detalles orográficos y bordes locales)", ha="center", fontsize=8.2)
    ax.text(0.50, 0.605, "Concatenación de canales", ha="center", fontsize=7.8)
    ax.text(0.11, 0.68, "AvgPool2d", fontsize=7.5, ha="right")
    ax.text(0.89, 0.68, "Bilinear\n(sin checkerboard)", fontsize=7.5, ha="left")
    save_fig(fig, DIAG_DIR / "d02_unet_2plus1d.png")

    # D03: LSTM Cell Anatomy + Hydrological Analogy
    fig, ax = setup_canvas((9.2, 5.2))
    ax.text(0.5, 0.96, "Anatomía de la celda LSTM y analogía con un reservorio hidrológico",
            ha="center", fontsize=11.5, fontweight="bold")
    # Cell state highway
    ax.plot([0.05, 0.95], [0.78, 0.78], color="#111111", lw=2.4, zorder=1)
    ax.text(0.04, 0.86, "c_{t-1} (memoria:\nsuelo / nieve / acuífero)", fontsize=8.0, ha="left")
    ax.text(0.95, 0.85, "c_t (nuevo almacenamiento)", fontsize=8.2, ha="right", fontweight="bold")

    # Operations on cell state
    box(ax, 0.26, 0.73, 0.06, 0.10, "x", fc="white", bold=True, fontsize=11, radius=0.04)
    box(ax, 0.52, 0.73, 0.06, 0.10, "+", fc="white", bold=True, fontsize=11, radius=0.04)

    # Gates
    box(ax, 0.21, 0.38, 0.15, 0.14, "Forget gate f_t\nsigmoid\n(drenaje / ET)", fc="#EAEAEA", fontsize=8.0)
    box(ax, 0.39, 0.38, 0.15, 0.14, "Input gate i_t\nsigmoid\n(infiltración)", fc="#EAEAEA", fontsize=8.0)
    box(ax, 0.56, 0.38, 0.15, 0.14, "Candidato g_t\ntanh\n(aporte nuevo)", fc="#F7F7F7", fontsize=8.0)
    box(ax, 0.74, 0.38, 0.15, 0.14, "Output gate o_t\nsigmoid\n(liberación a Q)", fc="#EAEAEA", fontsize=8.0)

    # Multiply i_t * g_t
    box(ax, 0.52, 0.58, 0.06, 0.08, "x", fc="white", bold=True, fontsize=10, radius=0.03)
    # tanh(c_t) * o_t
    box(ax, 0.86, 0.60, 0.09, 0.08, "tanh", fc="#FFFFFF", fontsize=8.5)
    box(ax, 0.86, 0.22, 0.06, 0.09, "x", fc="white", bold=True, fontsize=10, radius=0.03)

    # Inputs bottom
    box(ax, 0.06, 0.10, 0.28, 0.13, "Entrada [x_t, h_{t-1}]\nForzamiento + atributos + estado", fc="#222222",
        text_color="white", fontsize=8.2)
    box(ax, 0.76, 0.06, 0.20, 0.10, "h_t -> Caudal Q_t", fc="#222222", text_color="white", bold=True, fontsize=8.5)

    # Arrows
    arrow(ax, 0.29, 0.53, 0.29, 0.72)
    arrow(ax, 0.465, 0.53, 0.52, 0.61)
    arrow(ax, 0.635, 0.53, 0.58, 0.61)
    arrow(ax, 0.55, 0.66, 0.55, 0.72)
    arrow(ax, 0.905, 0.78, 0.905, 0.69)
    arrow(ax, 0.905, 0.59, 0.905, 0.32)
    arrow(ax, 0.815, 0.38, 0.86, 0.29)
    arrow(ax, 0.89, 0.22, 0.89, 0.17)
    for gx in [0.285, 0.465, 0.635, 0.815]:
        arrow(ax, 0.20, 0.24, gx, 0.37, lw=1.0)
    save_fig(fig, DIAG_DIR / "d03_lstm_cell.png")

    # D04: EA-LSTM vs Standard Regional LSTM
    fig, ax = setup_canvas((9.2, 4.6))
    ax.text(0.5, 0.95, "LSTM regional estándar vs Entity-Aware LSTM (Kratzert et al., 2019)",
            ha="center", fontsize=11.5, fontweight="bold")
    # Left: Standard LSTM
    ax.add_patch(patches.Rectangle((0.02, 0.08), 0.45, 0.80, facecolor="#FAFAFA", edgecolor="#444444", lw=1.1))
    ax.text(0.245, 0.83, "LSTM Regional Estándar (E1)", ha="center", fontweight="bold", fontsize=9.8)
    box(ax, 0.06, 0.62, 0.16, 0.13, "x_dyn(t)\n[B, L, 4]", fc="#EFEFEF", fontsize=8.3)
    box(ax, 0.26, 0.62, 0.17, 0.13, "x_stat repetido\n[B, L, 12]", fc="#DFDFDF", fontsize=8.3)
    box(ax, 0.08, 0.38, 0.33, 0.13, "Concatenar [B, L, 16]\nEntra a las 4 compuertas (i, f, g, o)", fc="#FFFFFF", fontsize=8.3)
    box(ax, 0.12, 0.14, 0.25, 0.14, "LSTM(128) -> Dropout\n-> Linear -> Q_hat", fc="#222222", text_color="white", fontsize=8.3)
    arrow(ax, 0.14, 0.62, 0.19, 0.52)
    arrow(ax, 0.34, 0.62, 0.29, 0.52)
    arrow(ax, 0.245, 0.38, 0.245, 0.29)

    # Right: EA-LSTM
    ax.add_patch(patches.Rectangle((0.53, 0.08), 0.45, 0.80, facecolor="#FAFAFA", edgecolor="#111111", lw=1.3))
    ax.text(0.755, 0.83, "Entity-Aware LSTM / EA-LSTM (E1b)", ha="center", fontweight="bold", fontsize=9.8)
    box(ax, 0.56, 0.62, 0.17, 0.13, "x_stat (una vez)\n[B, 12]", fc="#DFDFDF", fontsize=8.3)
    box(ax, 0.77, 0.62, 0.17, 0.13, "x_dyn(t)\n[B, L, 4]", fc="#EFEFEF", fontsize=8.3)
    box(ax, 0.56, 0.38, 0.18, 0.14, "Compuerta fija i\nsigmoid(W_i x_s + b)\n(interpretable)", fc="#222222", text_color="white", fontsize=7.8)
    box(ax, 0.77, 0.38, 0.18, 0.14, "Compuertas f, g, o\nsolo dependen de\nx_dyn(t) y h_{t-1}", fc="#FFFFFF", fontsize=7.8)
    box(ax, 0.60, 0.14, 0.31, 0.14, "c_t = f_t*c_{t-1} + i*g_t\nh_t = o_t*tanh(c_t) -> Q_hat", fc="#EAEAEA", fontsize=8.2)
    arrow(ax, 0.645, 0.62, 0.645, 0.53)
    arrow(ax, 0.855, 0.62, 0.855, 0.53)
    arrow(ax, 0.65, 0.38, 0.71, 0.29)
    arrow(ax, 0.85, 0.38, 0.79, 0.29)
    save_fig(fig, DIAG_DIR / "d04_ealstm_vs_lstm.png")

    # D05: FiLM Conditioning & Noise Injection
    fig, ax = setup_canvas((9.0, 4.0))
    ax.text(0.5, 0.94, "Modulación FiLM para inyección de ruido latente y lead time", ha="center",
            fontsize=11.2, fontweight="bold")
    box(ax, 0.04, 0.58, 0.22, 0.22, "Feature map h\n[B*M, C, T, H, W]", fc="#F0F0F0", fontsize=8.8)
    box(ax, 0.31, 0.58, 0.16, 0.22, "GroupNorm(h)", fc="#FFFFFF", fontsize=8.8)
    box(ax, 0.55, 0.58, 0.16, 0.22, "(1 + gamma) * h_n\n+ beta", fc="#222222", text_color="white", bold=True, fontsize=8.6)
    box(ax, 0.77, 0.58, 0.19, 0.22, "SiLU + Conv(2+1)D\n+ Skip residual", fc="#EAEAEA", fontsize=8.6)

    box(ax, 0.04, 0.12, 0.28, 0.24, "Vector de contexto e:\n• Ruido latente z ~ N(0, I)\n• Embedding sinusoidal de tau\n• Fase temporal k/6", fc="#F7F7F7", fontsize=8.2)
    box(ax, 0.38, 0.12, 0.28, 0.24, "MLP FiLM (zero-init):\nGenera escala gamma(e)\ny desplazamiento beta(e)", fc="#E3E3E3", fontsize=8.3)

    arrow(ax, 0.26, 0.69, 0.31, 0.69)
    arrow(ax, 0.47, 0.69, 0.55, 0.69)
    arrow(ax, 0.71, 0.69, 0.77, 0.69)
    arrow(ax, 0.32, 0.24, 0.38, 0.24)
    arrow(ax, 0.58, 0.36, 0.63, 0.57)
    save_fig(fig, DIAG_DIR / "d05_film_conditioning.png")

    # D06: River Network GNN (Message Passing)
    fig, ax = setup_canvas((9.0, 4.4))
    ax.text(0.5, 0.94, "Red fluvial como Grafo Dirigido (GNN) para tránsito de avenidas", ha="center",
            fontsize=11.2, fontweight="bold")
    # Nodes (upstream -> confluence -> outlet)
    nodes = [
        (0.14, 0.70, "Subcuenca 1\n(Cabecera alta)"),
        (0.14, 0.28, "Subcuenca 2\n(Afluente)"),
        (0.46, 0.50, "Confluencia 3\n(Estación intermedia)"),
        (0.80, 0.50, "Salida 4\n(Cuenca principal)")
    ]
    for x, y, lbl in nodes:
        box(ax, x - 0.10, y - 0.10, 0.20, 0.20, lbl, fc="#F0F0F0", fontsize=8.3, radius=0.03)
    arrow(ax, 0.245, 0.66, 0.355, 0.54, lw=1.8)
    arrow(ax, 0.245, 0.34, 0.355, 0.46, lw=1.8)
    arrow(ax, 0.565, 0.50, 0.695, 0.50, lw=2.2)

    ax.text(0.30, 0.67, "m_{1->3}\n(longitud, pendiente)", fontsize=7.6, ha="center")
    ax.text(0.30, 0.31, "m_{2->3}\n(tiempo de tránsito)", fontsize=7.6, ha="center")
    ax.text(0.63, 0.56, "m_{3->4}\nonda de crecida", fontsize=7.8, ha="center", fontweight="bold")

    box(ax, 0.08, 0.03, 0.84, 0.13,
        "Cada nodo v actualiza su estado temporal (LSTM/GRU) combinando su forzamiento local x_v(t),\n"
        "sus atributos estáticos s_v y los mensajes agregados de los nodos aguas arriba u in N_in(v).",
        fc="#FFFFFF", fontsize=8.3)
    save_fig(fig, DIAG_DIR / "d06_river_gnn.png")

    # D07: Generative Families & Double Penalty
    fig, ax = setup_canvas((9.2, 4.6))
    ax.text(0.5, 0.95, "El problema de la doble penalización (MSE) y familias generativas", ha="center",
            fontsize=11.3, fontweight="bold")
    # Mini plot 1: true vs shifted vs MSE mean
    ax_in = fig.add_axes([0.06, 0.42, 0.40, 0.42])
    xx = np.linspace(0, 10, 200)
    real_a = 18 * np.exp(-((xx - 3.5) / 0.65) ** 2)
    real_b = 18 * np.exp(-((xx - 6.5) / 0.65) ** 2)
    mse_mean = 0.5 * real_a + 0.5 * real_b
    ax_in.plot(xx, real_a, "k-", lw=1.8, label="Tormenta real (A)")
    ax_in.plot(xx, real_b, "k--", lw=1.3, label="Escenario posible (B)")
    ax_in.plot(xx, mse_mean, color="#666666", lw=2.2, label="Media MSE (borrosa)")
    ax_in.set_ylabel("mm/h", fontsize=8)
    ax_in.set_xlabel("Espacio (km)", fontsize=8)
    ax_in.set_title("Promedio MSE destruye el pico", fontsize=8.8, fontweight="bold")
    ax_in.legend(fontsize=7.2, frameon=True)
    ax_in.tick_params(labelsize=7.5)

    # Right table-like boxes comparing 4 families
    box(ax, 0.52, 0.72, 0.45, 0.15, "1. U-Net Determinista (MSE/MAE)\n1 paso | Estable | Borrosa en P95/P99", fc="#F5F5F5", fontsize=8.0)
    box(ax, 0.52, 0.52, 0.45, 0.15, "2. cGAN (spateGAN)\n20 pasos | Nítida | Inestable, mode collapse", fc="#EAEAEA", fontsize=8.0)
    box(ax, 0.52, 0.32, 0.45, 0.15, "3. Difusión (CorrDiff / STVD)\n400-1000 pasos | Textura fina | Muy costosa", fc="#DFDFDF", fontsize=8.0)
    box(ax, 0.52, 0.12, 0.45, 0.15, "4. 1-Paso + Proper Scoring (afCRPS)\n20 pasos | Estable y calibrada | Ideal Colab", fc="#222222", text_color="white", bold=True, fontsize=8.0)
    ax.text(0.26, 0.18, "Si la tormenta real ocurre en A\ny el modelo la predice en B,\nMSE penaliza dos veces:\nfalso positivo en B + fallo en A.\nLa solución óptima para MSE\nes suavizar y bajar el pico a la mitad.",
            ha="center", va="center", fontsize=8.0, bbox=dict(boxstyle="round,pad=0.4", fc="#FAFAFA", ec="#555555"))
    save_fig(fig, DIAG_DIR / "d07_double_penalty_generative.png")

    # D08: Timeline 2018-2026
    fig, ax = setup_canvas((9.4, 4.6))
    ax.text(0.5, 0.95, "Evolución de la hidrología con Deep Learning (2018 a 2026)", ha="center",
            fontsize=11.5, fontweight="bold")
    ax.plot([0.04, 0.96], [0.50, 0.50], color="#111111", lw=2.2)
    milestones = [
        (0.08, 1, "2018\nKratzert\nLSTM regional\nCAMELS-US"),
        (0.20, -1, "2019\nEA-LSTM,\nNSE* y PUB\n(sin estación)"),
        (0.33, 1, "2021\nGauch\nMF-LSTM y\nMTS-LSTM"),
        (0.46, -1, "2022-23\nFrame (extremos)\nCaravan global"),
        (0.60, 1, "2024\nNeuralHydrology\nAIFS-CRPS\n(ECMWF)"),
        (0.75, -1, "2025-26\nAcuña Espinoza\n(Single-cell +\nasimilación Q)"),
        (0.90, 1, "2026\nAIFL (ECMWF)\nCAMELS-DE-1h\nHourGlass"),
    ]
    for x, side, txt in milestones:
        ax.plot(x, 0.50, "ko", ms=6)
        y_end = 0.64 if side > 0 else 0.36
        ax.plot([x, x], [0.50, y_end], color="#333333", lw=1.1)
        by = 0.65 if side > 0 else 0.10
        box(ax, x - 0.075, by, 0.15, 0.24, txt, fc="#F3F3F3" if side > 0 else "#E8E8E8", fontsize=7.6)
    save_fig(fig, DIAG_DIR / "d08_timeline_2018_2026.png")

    # D09: MF-LSTM vs MTS-LSTM
    fig, ax = setup_canvas((9.2, 5.2))
    ax.text(0.5, 0.96, "Arquitecturas multi-escala en hourly-hydrology: MF-LSTM (E6a) vs MTS-LSTM (E6b/E7c)",
            ha="center", fontsize=11.0, fontweight="bold")
    # Top: MF-LSTM
    ax.add_patch(patches.Rectangle((0.02, 0.54), 0.96, 0.36, facecolor="#FAFAFA", edgecolor="#333333", lw=1.1))
    ax.text(0.04, 0.86, "MF-LSTM (E6a / E7a) — 1 año comprimido en L = 313 pasos", fontweight="bold", fontsize=9.2)
    box(ax, 0.04, 0.60, 0.17, 0.20, "24 semanas\n(4,032 h)\nLinear(4->8)", fc="#E4E4E4", fontsize=8.0)
    box(ax, 0.24, 0.60, 0.17, 0.20, "193 días\n(4,632 h)\nLinear(4->8)", fc="#EEEEEE", fontsize=8.0)
    box(ax, 0.44, 0.60, 0.17, 0.20, "96 horas\n(96 h crudas)\nLinear(4->8)", fc="#F8F8F8", fontsize=8.0)
    box(ax, 0.65, 0.60, 0.16, 0.20, "Concat + x_stat\n[B, 313, 20]\nLSTM única (128)", fc="#222222", text_color="white", fontsize=7.9)
    box(ax, 0.84, 0.63, 0.12, 0.14, "Q_h(t)\n[B]", fc="#FFFFFF", bold=True, fontsize=8.5)
    arrow(ax, 0.21, 0.70, 0.24, 0.70)
    arrow(ax, 0.41, 0.70, 0.44, 0.70)
    arrow(ax, 0.61, 0.70, 0.65, 0.70)
    arrow(ax, 0.81, 0.70, 0.84, 0.70)

    # Bottom: MTS-LSTM
    ax.add_patch(patches.Rectangle((0.02, 0.06), 0.96, 0.43, facecolor="#FAFAFA", edgecolor="#111111", lw=1.2))
    ax.text(0.04, 0.45, "MTS-LSTM (E6b / E7b / E7c) — Transferencia de estado diario -> horario (351 d + 336 h)",
            fontweight="bold", fontsize=9.2)
    box(ax, 0.04, 0.21, 0.21, 0.18, "Rama diaria\n351 días + x_stat\nLSTM_d (128)", fc="#E4E4E4", fontsize=8.0)
    box(ax, 0.29, 0.21, 0.17, 0.18, "Transferencia lineal\nh_0 = W_h h_d + b\nc_0 = W_c c_d + b", fc="#FFFFFF", fontsize=7.7)
    box(ax, 0.50, 0.21, 0.21, 0.18, "Rama horaria\n336 horas (14 d)\nLSTM_h init (h_0, c_0)", fc="#222222", text_color="white", fontsize=7.9)
    box(ax, 0.76, 0.27, 0.20, 0.14, "Q_h (y últimas 24 h)\nL_h (NSE*)", fc="#F2F2F2", bold=True, fontsize=8.0)
    box(ax, 0.76, 0.09, 0.20, 0.13, "E7c: Q_d día 365\n+ 0.5 L_d + 0.1 L_cons", fc="#DFDFDF", fontsize=7.8)
    arrow(ax, 0.25, 0.30, 0.29, 0.30)
    arrow(ax, 0.46, 0.30, 0.50, 0.30)
    arrow(ax, 0.71, 0.33, 0.76, 0.34)
    arrow(ax, 0.25, 0.23, 0.76, 0.14, ls="--", lw=1.1)
    arrow(ax, 0.86, 0.27, 0.86, 0.22, ls=":", lw=1.2)
    save_fig(fig, DIAG_DIR / "d09_mflstm_mtslstm.png")

    # D10: Real empirical results bar chart from eval_cache.pkl
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.3), dpi=220)
    # Left: Block 1 Daily (100 basins)
    labels1 = ["E1\nLSTM\nNSE*", "E1b\nEA-LSTM\nNSE*", "E2\nSin estát.\nNSE*", "E3\nLSTM\nMSE"]
    nse1 = [0.7309, 0.6499, 0.5037, 0.7568]
    kge1 = [0.7551, 0.6337, 0.5011, 0.7533]
    x1 = np.arange(len(labels1))
    w = 0.36
    b1 = ax1.bar(x1 - w/2, nse1, w, color="#222222", label="NSE mediano")
    b2 = ax1.bar(x1 + w/2, kge1, w, color="#A8A8A8", edgecolor="#111111", lw=0.8, label="KGE mediano")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(labels1, fontsize=8.0)
    ax1.set_ylim(0, 0.92)
    ax1.set_ylabel("Métrica mediana (test 2014–2018)", fontsize=8.5)
    ax1.set_title("Bloque 1: Diario (n = 100 cuencas)", fontsize=9.8, fontweight="bold")
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    ax1.legend(fontsize=7.8, loc="upper right")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.3)

    # Right: Block 2 Hourly native (35 basins)
    labels2 = ["E4\nL=168h\n(7 d)", "E4\nL=336h\n(14 d)", "E6a\nMF-LSTM\n(313)", "E6b\nMTS-LSTM\n(687)"]
    nse2 = [0.3833, 0.5336, 0.6877, 0.6452]
    kge2 = [0.5750, 0.6530, 0.7278, 0.7497]
    x2 = np.arange(len(labels2))
    b3 = ax2.bar(x2 - w/2, nse2, w, color="#222222", label="NSE horario")
    b4 = ax2.bar(x2 + w/2, kge2, w, color="#A8A8A8", edgecolor="#111111", lw=0.8, label="KGE horario")
    ax2.axhline(0.7456, color="#111111", ls="--", lw=1.1, label="Ref. diario E5 (0.75)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels2, fontsize=8.0)
    ax2.set_ylim(0, 0.92)
    ax2.set_title("Bloque 2: Horario nativo (n = 35 cuencas)", fontsize=9.8, fontweight="bold")
    ax2.grid(axis="y", linestyle=":", alpha=0.6)
    ax2.legend(fontsize=7.4, loc="upper left")
    for bar in list(b3) + list(b4):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.3)

    fig.tight_layout()
    save_fig(fig, DIAG_DIR / "d10_hourly_hydrology_results.png")

    # D11: Temporal Bridging & Hann Window Stitching
    fig, ax = setup_canvas((9.2, 4.4))
    ax.text(0.5, 0.95, "Temporal bridging (6 h -> 1 h) y empalme continuo con ventanas de Hann (12 h)",
            ha="center", fontsize=11.0, fontweight="bold")
    # Draw Hann windows inside embedded axes
    ax_h = fig.add_axes([0.08, 0.14, 0.84, 0.64])
    t = np.linspace(0, 24, 480)
    w1 = np.where((t >= 0) & (t <= 12), 0.5 * (1 - np.cos(2 * np.pi * t / 12)), 0)
    w2 = np.where((t >= 6) & (t <= 18), 0.5 * (1 - np.cos(2 * np.pi * (t - 6) / 12)), 0)
    w3 = np.where((t >= 12) & (t <= 24), 0.5 * (1 - np.cos(2 * np.pi * (t - 12) / 12)), 0)
    ax_h.plot(t, w1, "k-", lw=1.8, label="Ventana 1 [0, 12 h]")
    ax_h.plot(t, w2, "k--", lw=1.8, label="Ventana 2 [6, 18 h]")
    ax_h.plot(t, w3, color="#666666", lw=1.8, ls="-.", label="Ventana 3 [12, 24 h]")
    ax_h.plot(t[(t >= 6) & (t <= 18)], (w1 + w2 + w3)[(t >= 6) & (t <= 18)],
              color="#111111", lw=1.0, ls=":", label="Suma en solape = 1.0")
    for ep in [0, 6, 12, 18, 24]:
        ax_h.axvline(ep, color="#999999", lw=0.8, ls=":")
        ax_h.plot(ep, 1.03, "kv", ms=6, clip_on=False)
    ax_h.set_xlim(0, 24)
    ax_h.set_ylim(0, 1.15)
    ax_h.set_xticks([0, 6, 12, 18, 24])
    ax_h.set_xticklabels(["t0\n(0 h)", "t0+6 h\n(AIFS/ERA5)", "t0+12 h", "t0+18 h", "t0+24 h"], fontsize=8.5)
    ax_h.set_ylabel("Peso de mezcla w(t)", fontsize=8.8)
    ax_h.legend(loc="lower right", fontsize=8.0, ncol=2)
    ax_h.set_title("Los triángulos marcan estados gruesos cada 6 h; un único ruido continuo z(t) evita saltos en los bordes",
                   fontsize=8.4)
    save_fig(fig, DIAG_DIR / "d11_hann_bridging.png")

    # D12: Conservative Aggregation & Log1p Transform
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.0), dpi=220)
    # Left: log1p compression
    p = np.linspace(0, 60, 300)
    ax1.plot(p, p, "k--", lw=1.1, label="Identidad (sin transformar)")
    ax1.plot(p, np.log1p(p), "k-", lw=2.2, label=r"$\tilde{p} = \ln(1 + p / 1.0)$")
    ax1.set_xlim(0, 60)
    ax1.set_ylim(0, 10)
    ax1.set_xlabel("Precipitación física p (mm/h)", fontsize=8.5)
    ax1.set_ylabel("Escala transformada", fontsize=8.5)
    ax1.set_title("Compresión log1p (0 -> 0, comprime extremos)", fontsize=9.2, fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(fontsize=8.0)

    # Right: conservative 4x4 block pooling schematic
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis("off")
    ax2.set_title("Agregación conservativa 1 km -> 4 km", fontsize=9.2, fontweight="bold")
    # 4x4 grid on left
    vals = np.array([[0.0, 0.2, 1.4, 0.0],
                     [0.4, 3.2, 8.0, 1.2],
                     [0.0, 2.0, 5.6, 0.4],
                     [0.0, 0.0, 0.8, 0.0]])
    for i in range(4):
        for j in range(4):
            v = vals[i, j]
            shade = max(0.25, 1.0 - v / 10.0)
            rect = patches.Rectangle((0.05 + j * 0.10, 0.68 - i * 0.14), 0.10, 0.14,
                                     facecolor=(shade, shade, shade), edgecolor="#111111", lw=0.8)
            ax2.add_patch(rect)
            ax2.text(0.10 + j * 0.10, 0.75 - i * 0.14, f"{v:.1f}", ha="center", va="center",
                     fontsize=7.8, color="white" if shade < 0.5 else "#111111")
    arrow(ax2, 0.48, 0.54, 0.61, 0.54, lw=1.8)
    ax2.text(0.545, 0.60, "AvgPool2d(4)", ha="center", fontsize=8.0)
    mean_v = vals.mean()
    box(ax2, 0.63, 0.36, 0.30, 0.36, f"Píxel 4 km\n\n{mean_v:.2f} mm/h\n\nMasa total\nconservada", fc="#E8E8E8", bold=True, fontsize=8.8)
    ax2.text(0.50, 0.12, "Se descarta el bloque si <50% de los subpíxeles\nestán dentro de la máscara circular del radar.",
             ha="center", fontsize=8.0)
    fig.tight_layout()
    save_fig(fig, DIAG_DIR / "d12_log1p_conservative.png")

    # D13: MultiscaleTrajectoryCRPSLoss 5 terms
    fig, ax = setup_canvas((9.2, 4.4))
    ax.text(0.5, 0.94, "Función de pérdida compuesta: MultiscaleTrajectoryCRPSLoss (5 términos)",
            ha="center", fontsize=11.0, fontweight="bold")
    box(ax, 0.04, 0.40, 0.21, 0.24, "Ensamble predicho\nY_hat [B, M, T, H, W]\ny verdad Y + máscara", fc="#222222", text_color="white", fontsize=8.2)
    terms = [
        (0.35, 0.76, "1. Pixel físico (w = 1.0)\nafCRPS en mm/h"),
        (0.35, 0.60, "2. Espacio log1p (w = 0.25)\nafCRPS en ln(1 + p) -> lluvia débil/media"),
        (0.35, 0.44, "3. Multiescala espacial (w = 0.5)\nAvgPool s in {2, 4, 8} -> evita doble penalización"),
        (0.35, 0.28, "4. Acumulado 6 h (w = 0.5)\nSuma t=1..6 -> conservación de volumen"),
        (0.35, 0.12, "5. Diferencia horaria Delta_t (w = 0.25)\nY_t - Y_{t-1} -> suavidad y coherencia temporal"),
    ]
    for x, y, txt in terms:
        box(ax, x, y, 0.42, 0.12, txt, fc="#F2F2F2", fontsize=8.0)
        arrow(ax, 0.25, 0.52, x - 0.005, y + 0.06, lw=1.0)
        arrow(ax, x + 0.42, y + 0.06, 0.825, 0.52, lw=1.0)
    box(ax, 0.83, 0.40, 0.14, 0.24, "L_total\n(float32)\nMáscara\nNaN-safe", fc="#E0E0E0", bold=True, fontsize=8.4)
    save_fig(fig, DIAG_DIR / "d13_multiscale_crps_loss.png")

    # D14: Verification Diagnostics (Rank Histogram + RAPSD schematic)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.0), dpi=220)
    # Left: Rank histogram shapes
    ranks = np.arange(1, 10)
    flat = np.full_like(ranks, 11.1, dtype=float)
    ushape = np.array([22, 12, 8, 6, 5, 6, 8, 12, 21], dtype=float)
    ax1.bar(ranks - 0.18, flat, 0.36, color="#BFBFBF", edgecolor="#111111", lw=0.7, label="Calibrado (plano)")
    ax1.bar(ranks + 0.18, ushape, 0.36, color="#222222", label="Subdisperso (forma U)")
    ax1.set_xticks(ranks)
    ax1.set_xlabel("Rango de la observación dentro del ensamble", fontsize=8.3)
    ax1.set_ylabel("Frecuencia (%)", fontsize=8.3)
    ax1.set_title("Rank Histogram (Talagrand)", fontsize=9.3, fontweight="bold")
    ax1.legend(fontsize=7.8)
    ax1.grid(axis="y", ls=":", alpha=0.5)

    # Right: RAPSD schematic (log-log)
    k = np.logspace(-2.3, -0.4, 80)  # cycles / km
    p_radar = 1e-1 * (k ** -2.1)
    p_mse = p_radar * np.exp(-((k / 0.08) ** 2.2))
    p_checker = p_radar * (1.0 + 3.5 * np.exp(-((np.log10(k) + 0.55) / 0.14) ** 2))
    ax2.loglog(k, p_radar, "k-", lw=2.2, label="Radar real (RADOLAN)")
    ax2.loglog(k, p_mse, "k--", lw=1.6, label="U-Net MSE (caída en alta freq.)")
    ax2.loglog(k, p_checker, color="#666666", ls="-.", lw=1.6, label="ConvTranspose (pico espurio)")
    ax2.set_xlabel("Número de onda k (ciclos/km)", fontsize=8.3)
    ax2.set_ylabel("Potencia espectral (RAPSD)", fontsize=8.3)
    ax2.set_title("Diagnóstico espectral 2D (RAPSD)", fontsize=9.3, fontweight="bold")
    ax2.legend(fontsize=7.4, loc="lower left")
    ax2.grid(True, which="both", ls=":", alpha=0.4)
    fig.tight_layout()
    save_fig(fig, DIAG_DIR / "d14_verification_diagnostics.png")

    # D15: Multi-resolution NWP/AI forecast ecosystem (Thesis)
    fig, ax = setup_canvas((9.4, 4.5))
    ax.text(0.5, 0.95, "Ecosistema de pronósticos multi-resolución en la tesis (IHE Delft / ECMWF)",
            ha="center", fontsize=11.0, fontweight="bold")
    ax_m = fig.add_axes([0.08, 0.15, 0.86, 0.68])
    models = [
        ("ICON-D2\n(regional)", 1.0, 48, 2.2),
        ("ICON-EU\n(1h->78h, 3h->120h)", 1.8, 120, 6.5),
        ("ECMWF IFS ENS\n(3h->144h, 6h->360h)", 4.2, 360, 9.0),
        ("ECMWF AIFS\n(global IA)", 6.0, 360, 28.0),
        ("Aurora 1.5\n(fundacional)", 6.0, 240, 28.0),
    ]
    for name, dt, horizon, dx in models:
        ax_m.scatter(horizon, dt, s=max(70, dx * 14), facecolor="#CCCCCC", edgecolor="#111111", lw=1.5)
        offset_y = 0.45 if "Aurora" not in name else -0.75
        ax_m.text(horizon, dt + offset_y, name, ha="center", va="center", fontsize=8.0, fontweight="bold")
    ax_m.set_xlim(0, 410)
    ax_m.set_ylim(0, 7.6)
    ax_m.set_xlabel("Horizonte de pronóstico (horas)", fontsize=8.8)
    ax_m.set_ylabel("Paso temporal nativo (horas)", fontsize=8.8)
    ax_m.set_yticks([1, 3, 6])
    ax_m.grid(True, ls=":", alpha=0.6)
    ax_m.set_title("Tamaño del círculo proporcional al espaciado espacial (~2 km a ~28 km)", fontsize=8.4)
    save_fig(fig, DIAG_DIR / "d15_forecast_ecosystem.png")

    # D16: Coupled Thesis Approaches (Direct vs Modular vs GNN)
    fig, ax = setup_canvas((9.4, 5.2))
    ax.text(0.5, 0.96, "Cuatro approaches acoplados para hidrología horaria con pronósticos multi-resolución",
            ha="center", fontsize=11.0, fontweight="bold")
    rows = [
        (0.74, "Approach 1\nDirecto Multi-Res", "AIFS (6h) / IFS (3h)\n+ ICON (1h) + tau",
         "MF-LSTM / MTS-LSTM\ncon masking + fine-tune", "Q_h(t) directo\n(rápido, sin grilla)"),
        (0.52, "Approach 2\nModular Acoplado", "AIFS / ERA5 (6h, 0.25 deg)\n+ topografía HR",
         "precipscaler / HourGlass\n(4 km, 1h, M miembros) -> cuenca", "Ensamble Q_h^(m)(t)\n(incertidumbre completa)"),
        (0.30, "Approach 3\nGNN Fluvial", "Forzamiento directo\no downscaled por subcuenca",
         "Spatio-Temporal GNN\n(nodos=cuencas, aristas=ríos)", "Tránsito de crecida\ncoherente aguas abajo"),
        (0.08, "Approach 4\nBasin-1D / End-to-End", "Series agregadas 6h\n(1,611 cuencas CAMELS-DE)",
         "Downscaler ligero 1D\n(o diferenciable end-to-end)", "Compromiso costo /\nprecisión en picos"),
    ]
    for y, tag, inp, mid, out in rows:
        box(ax, 0.02, y, 0.18, 0.16, tag, fc="#222222", text_color="white", bold=True, fontsize=8.0)
        box(ax, 0.23, y, 0.23, 0.16, inp, fc="#F5F5F5", fontsize=7.9)
        box(ax, 0.50, y, 0.25, 0.16, mid, fc="#E5E5E5", fontsize=7.9)
        box(ax, 0.79, y, 0.19, 0.16, out, fc="#FFFFFF", fontsize=7.9)
        arrow(ax, 0.20, y + 0.08, 0.23, y + 0.08)
        arrow(ax, 0.46, y + 0.08, 0.50, y + 0.08)
        arrow(ax, 0.75, y + 0.08, 0.79, y + 0.08)
    save_fig(fig, DIAG_DIR / "d16_thesis_approaches.png")


# ---------------------------------------------------------------------------
# 3. DISPLAY EQUATION PNGs (High-contrast black-on-white via matplotlib mathtext)
# ---------------------------------------------------------------------------
EQUATIONS: dict[str, str] = {
    "eq01_zscore": r"$x_{\mathrm{norm}} = \frac{x - \mu_{\mathrm{train}}}{\sigma_{\mathrm{train}}}$",
    "eq02_adamw": r"$\theta_{t+1} = (1 - \eta \lambda)\theta_t - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$",
    "eq03_gradclip": r"$g \leftarrow g \cdot \min\!\left(1,\; \frac{c}{\|g\|_2}\right), \quad c = 1.0$",
    "eq04_conv2d": r"$(I * K)(i, j) = \sum_{u=-k}^{k} \sum_{v=-k}^{k} I(i+u,\, j+v)\, K(u, v)$",
    "eq05_timemix": r"$V_{\mathrm{out}} = V_{\mathrm{in}} + \mathrm{Conv3d}_{(3,1,1)}(V_{\mathrm{in}})$",
    "eq06_lstm_gates": (
        r"$f_t = \sigma(W_f [x_t, h_{t-1}] + b_f), \qquad i_t = \sigma(W_i [x_t, h_{t-1}] + b_i)$" "\n"
        r"$g_t = \tanh(W_g [x_t, h_{t-1}] + b_g), \qquad o_t = \sigma(W_o [x_t, h_{t-1}] + b_o)$"
    ),
    "eq07_lstm_state": r"$c_t = f_t \odot c_{t-1} + i_t \odot g_t, \qquad h_t = o_t \odot \tanh(c_t)$",
    "eq08_film": r"$\mathrm{FiLM}(h;\, e) = (1 + \gamma(e)) \odot \mathrm{GroupNorm}(h) + \beta(e)$",
    "eq09_attention": r"$\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{Q K^{\top}}{\sqrt{d_k}}\right) V$",
    "eq10_gnn_mp": r"$h_v^{(l+1)} = \phi\!\left(h_v^{(l)},\; \bigoplus_{u \in \mathcal{N}_{\mathrm{in}}(v)} \psi\!\left(h_u^{(l)},\, h_v^{(l)},\, e_{u \to v}\right)\right)$",
    "eq11_mse_mean": r"$f^*(X) = \arg\min_{f} \mathbb{E}\!\left[\|f(X) - Y\|_2^2\right] = \mathbb{E}[Y \mid X]$",
    "eq12_ealstm_gate": r"$i = \sigma(W_i x_s + b_i), \qquad c_t = f_t \odot c_{t-1} + i \odot g_t$",
    "eq13_nse_star": r"$\mathcal{L}_{\mathrm{NSE}^*} = \frac{1}{|V|} \sum_{k \in V} \frac{(\hat{y}_k - y_k)^2}{(s_{b(k)} + \epsilon)^2}$",
    "eq14_mts_transfer": r"$h_0^{(h)} = W_h h_T^{(d)} + b_h, \qquad c_0^{(h)} = W_c c_T^{(d)} + b_c$",
    "eq15_mts_loss": r"$\mathcal{L}_{\mathrm{MTS}} = \mathcal{L}_h + 0.5\,\mathcal{L}_d + 0.1\,\mathcal{L}_{\mathrm{cons}}$",
    "eq16_nse": r"$\mathrm{NSE} = 1 - \frac{\sum_{t=1}^{N} (\hat{y}_t - y_t)^2}{\sum_{t=1}^{N} (y_t - \bar{y})^2}$",
    "eq17_kge": r"$\mathrm{KGE} = 1 - \sqrt{(r - 1)^2 + (\alpha - 1)^2 + (\beta - 1)^2}, \quad \alpha = \frac{\sigma_{\hat{y}}}{\sigma_y},\; \beta = \frac{\mu_{\hat{y}}}{\mu_y}$",
    "eq18_fhv": r"$\mathrm{FHV} = 100 \cdot \frac{\sum_{i=1}^{H} \hat{y}_{(i)} - \sum_{i=1}^{H} y_{(i)}}{\sum_{i=1}^{H} y_{(i)}}$",
    "eq19_flv": r"$\mathrm{FLV} = -100 \cdot \frac{\sum_{l=1}^{L}\left[\log(\hat{y}_l + \epsilon) - \log(\hat{y}_{\min} + \epsilon)\right] - \sum_{l=1}^{L}\left[\log(y_l + \epsilon) - \log(y_{\min} + \epsilon)\right]}{\sum_{l=1}^{L}\left[\log(y_l + \epsilon) - \log(y_{\min} + \epsilon)\right]}$",
    "eq20_conservative": r"$\overline{P}_j = \frac{1}{A_j} \sum_i A_{ij}\, P_i$",
    "eq21_bridging": r"$p_\theta\!\left(Y_{t_0+1 : t_0+6} \;\mid\; X_{t_0},\, X_{t_0+6},\, P^{\mathrm{coarse}}_{t_0 \to t_0+6},\, S,\, \tau\right)$",
    "eq22_hann": r"$w(t) = \frac{1}{2}\left(1 - \cos\!\left(\frac{2\pi t}{L}\right)\right), \quad L = 12\;\mathrm{h}, \quad w(t) + w(t - 6) = 1$",
    "eq23_log1p": r"$\tilde{p} = \ln\!\left(1 + \frac{\max(p, 0)}{p_0}\right), \quad p_0 = 1.0\;\mathrm{mm/h}$",
    "eq24_rainnet_out": r"$z = \mathrm{clamp}\!\left(\ln(1 + P_{\mathrm{coarse}}) + 0.01 + \Delta_{\mathrm{net}},\; 0,\; \ln(501)\right), \quad \hat{P} = e^z - 1$",
    "eq25_crps_def": r"$\mathrm{CRPS}(F, y) = \int_{-\infty}^{\infty} \left(F(x) - \mathbf{1}_{x \geq y}\right)^2 dx = \mathbb{E}_F[|\hat{Y} - y|] - \frac{1}{2}\mathbb{E}_F[|\hat{Y} - \hat{Y}'|]$",
    "eq26_fcrps": r"$\mathrm{fCRPS} = \frac{1}{M}\sum_{m=1}^{M} |\hat{y}^{(m)} - y| - \frac{1}{2M(M-1)}\sum_{m=1}^{M}\sum_{k=1}^{M} |\hat{y}^{(m)} - \hat{y}^{(k)}|$",
    "eq27_afcrps": r"$\mathrm{afCRPS}_\alpha = \frac{1}{M}\sum_{m=1}^{M} |\hat{y}^{(m)} - y| - \left(\frac{\alpha}{2M(M-1)} + \frac{1-\alpha}{2M^2}\right)\sum_{m=1}^{M}\sum_{k=1}^{M} |\hat{y}^{(m)} - \hat{y}^{(k)}|$",
    "eq28_multiscale_loss": (
        r"$\mathcal{L}_{\mathrm{total}} = w_{\mathrm{pix}}\mathcal{L}_{\mathrm{afCRPS}}^{\mathrm{pix}} + w_{\mathrm{log}}\mathcal{L}_{\mathrm{afCRPS}}^{\mathrm{log1p}} + \frac{w_{\mathrm{ms}}}{|\mathcal{S}|}\sum_{s \in \mathcal{S}}\mathcal{L}_{\mathrm{afCRPS}}^{\mathrm{pool}(s)}$" "\n"
        r"$+\; w_{\mathrm{acc}}\mathcal{L}_{\mathrm{afCRPS}}^{\sum_{t=1}^{6}} + w_{\Delta t}\mathcal{L}_{\mathrm{afCRPS}}^{\Delta_t}$"
    ),
    "eq29_ar1_noise": r"$z_t = \rho\, z_{t-1} + \sqrt{1 - \rho^2}\,\epsilon_t, \qquad \rho = \exp\!\left(-\frac{\Delta t}{\tau_{\mathrm{noise}}}\right)$",
    "eq30_ssr": r"$\mathrm{Spread} = \sqrt{\frac{M+1}{M}\frac{1}{N}\sum_{i=1}^{N} s_i^2}, \qquad \mathrm{SSR} = \frac{\mathrm{Spread}}{\mathrm{RMSE}(\bar{y}, y)}$",
    "eq31_fss": r"$\mathrm{FSS}(n, u) = 1 - \frac{\sum_i (M_i(n) - O_i(n))^2}{\sum_i M_i(n)^2 + \sum_i O_i(n)^2}, \qquad \mathrm{FSS}_{\mathrm{unif}} = 0.5 + \frac{f_0}{2}$",
    "eq32_rapsd": r"$P(k) = \frac{1}{|R_k|} \sum_{(k_x, k_y) \in R_k} \left|\hat{P}(k_x, k_y)\right|^2, \qquad k = \sqrt{k_x^2 + k_y^2}$",
    "eq33_brier": r"$\mathrm{BS}(u) = \frac{1}{N}\sum_{i=1}^{N}\left(p_i(u) - \mathbf{1}_{y_i \geq u}\right)^2, \qquad \mathrm{BSS}(u) = 1 - \frac{\mathrm{BS}(u)}{\mathrm{BS}_{\mathrm{ref}}(u)}$",
    "eq34_crpss": r"$\mathrm{CRPSS} = 1 - \frac{\mathrm{CRPS}_{\mathrm{model}}}{\mathrm{CRPS}_{\mathrm{ref}}}$",
}


def render_equations():
    for name, tex in EQUATIONS.items():
        lines = tex.split("\n")
        height = 0.72 * len(lines) + 0.25
        fig = plt.figure(figsize=(8.8, height), dpi=240)
        fig.patch.set_facecolor("white")
        fig.text(
            0.5, 0.5, tex,
            ha="center", va="center",
            fontsize=14.5, color="#111111",
            linespacing=1.65
        )
        out = EQ_DIR / f"{name}.png"
        fig.savefig(out, dpi=240, bbox_inches="tight", pad_inches=0.14, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    print("Generating cover...")
    make_cover()
    print("Generating 16 architecture/concept diagrams...")
    make_diagrams()
    print(f"Rendering {len(EQUATIONS)} display equations...")
    render_equations()
    print("Done! Assets saved in:", BASE_DIR / "assets")
