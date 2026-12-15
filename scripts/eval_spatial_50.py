"""Inferencia y evaluación GPU en Colab para el Spatial Split de 50 cuencas (2019–2024).

Evalúa `E7a` (MF-LSTM), `E7b` (MTS-LSTM) y `E7c` (MTS-LSTM con consistencia) sobre:
- 40 cuencas vistas (`basins_spatial_40_train.csv`) -> generalización temporal
- 10 cuencas no vistas (`basins_spatial_10_unseen.csv`) -> generalización espacio-temporal (PUB)

Uso en Colab:
    python scripts/eval_spatial_50.py \
        --outputs-root /content/drive/MyDrive/hourly-hydrology/outputs
"""

import argparse
from pathlib import Path
import time

import pandas as pd
import torch

from hourly_hydrology.evaluation import (
    build_comparison_table,
    compute_basin_metrics,
    load_config,
    load_trained_model,
    predict_test_by_basin,
    save_eval_cache,
)

EXPERIMENTS = [
    ("e7a_mflstm_spatial50", Path("configs/e7a_mflstm_spatial50.yaml")),
    ("e7b_mtslstm_spatial50", Path("configs/e7b_mtslstm_spatial50.yaml")),
    ("e7c_mtslstm_consistent_spatial50", Path("configs/e7c_mtslstm_consistent_spatial50.yaml")),
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluar modelos E7a/E7b/E7c en 40 vistas vs. 10 no vistas (2019–2024)."
    )
    parser.add_argument(
        "--outputs-root",
        type=Path,
        default=Path("outputs"),
        help="Carpeta raíz que contiene los subdirectorios e7a_*, e7b_*, e7c_*.",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=None,
        help="Carpeta donde guardar spatial50_metrics.csv y spatial50_eval_cache.pkl (por defecto --outputs-root).",
    )
    parser.add_argument("--batch-size", type=int, default=1024)
    args = parser.parse_args()

    save_dir = args.save_dir or args.outputs_root
    save_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluando Spatial Split 50 (test 2019–2024) en dispositivo: {device}")

    seen_ids = pd.read_csv("data/processed/basins_spatial_40_train.csv")["gauge_id"].tolist()
    unseen_ids = pd.read_csv("data/processed/basins_spatial_10_unseen.csv")["gauge_id"].tolist()

    cache_payload: dict[str, dict] = {"predictions": {}, "metrics": {}}
    metrics_rows: list[pd.DataFrame] = []
    comparison_dict: dict[str, pd.DataFrame] = {}

    for exp_id, cfg_path in EXPERIMENTS:
        ckpt_path = args.outputs_root / exp_id / "best_model.pt"
        if not ckpt_path.exists():
            print(f"[SKIP] No se encontró {ckpt_path}")
            continue

        t0 = time.time()
        cfg = load_config(cfg_path)
        model = load_trained_model(cfg, ckpt_path, device=device)
        print(f"\n--- {exp_id} ---")

        for group_name, gids in (("seen_40", seen_ids), ("unseen_10", unseen_ids)):
            preds = predict_test_by_basin(
                model, cfg, device=device, batch_size=args.batch_size, gauge_ids=gids
            )
            mdf = compute_basin_metrics(preds, include_peak_timing=True)
            key = f"{exp_id}__{group_name}"
            cache_payload["predictions"][key] = preds
            cache_payload["metrics"][key] = mdf
            comparison_dict[key] = mdf

            tagged = mdf.reset_index()
            tagged.insert(0, "group", group_name)
            tagged.insert(0, "experiment", exp_id)
            metrics_rows.append(tagged)

            print(
                f"  {group_name:9s} | NSE med={mdf['nse'].median():.3f} (IQR={mdf['nse'].quantile(0.75)-mdf['nse'].quantile(0.25):.3f}) | "
                f"KGE med={mdf['kge'].median():.3f} | FHV med={mdf['fhv'].median():.1f}% | "
                f"Δt_peak med={mdf['delta_t_peak'].median():.1f}h"
            )
        print(f"  Tiempo total {exp_id}: {time.time() - t0:.1f}s")

    if not metrics_rows:
        print("No se evaluó ningún experimento (revisa --outputs-root).")
        return

    all_metrics_df = pd.concat(metrics_rows, ignore_index=True)
    csv_path = save_dir / "spatial50_metrics.csv"
    all_metrics_df.to_csv(csv_path, index=False)

    cache_path = save_dir / "spatial50_eval_cache.pkl"
    save_eval_cache(cache_payload, cache_path)

    cols = ["nse", "kge", "r", "alpha", "beta", "fhv", "flv", "delta_t_peak"]
    summary_table = build_comparison_table(comparison_dict, cols=cols)
    print("\n=== Resumen Test 2019–2024: Mediana (IQR) ===")
    print(summary_table.to_string())
    print(f"\nGuardado:\n  - {csv_path}\n  - {cache_path}")


if __name__ == "__main__":
    main()
