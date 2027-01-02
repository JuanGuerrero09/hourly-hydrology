"""Inferencia y evaluación GPU en Colab para PUB-642 (test 2019–2024).

Evalúa `E8a` (MF-LSTM), `E8b` (MTS-LSTM) y `E8c` (MTS-LSTM dual-head + consistencia) sobre:
- `seen_530` (`basins_pub642_train.csv`) -> generalización temporal en cuencas vistas
- `pub_nearby_68` (`basins_pub642_nearby.csv`) -> PUB en mismo régimen (0 % solapamiento)
- `pub_regime_44` (`basins_pub642_regime.csv`) -> PUB en otro régimen (Llanuras del Norte)

Uso en Colab:
    python scripts/eval_pub_642.py \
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
    ("e8a_mflstm_pub642", Path("configs/e8a_mflstm_pub642.yaml")),
    ("e8b_mtslstm_pub642", Path("configs/e8b_mtslstm_pub642.yaml")),
    ("e8c_mtslstm_consistent_pub642", Path("configs/e8c_mtslstm_consistent_pub642.yaml")),
    ("e8d_mflstm_matched_pub642", Path("configs/e8d_mflstm_matched_pub642.yaml")),
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluar E8a/E8b/E8c en Seen (530), PUB-Nearby (68) y PUB-Regime (44)."
    )
    parser.add_argument(
        "--outputs-root",
        type=Path,
        default=Path("outputs"),
        help="Carpeta raíz con los subdirectorios e8a_*, e8b_*, e8c_*.",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=None,
        help="Carpeta donde guardar pub642_metrics.csv y pub642_unseen_cache.pkl.",
    )
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument(
        "--save-seen-preds",
        action="store_true",
        help="Guardar también predicciones horarias de las 530 vistas (archivo más grande).",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="Lista opcional de experiment_id a evaluar (ej. --only e8d_mflstm_matched_pub642).",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="pub642",
        help="Prefijo de los archivos de salida (<prefix>_metrics.csv y <prefix>_unseen_cache.pkl).",
    )
    args = parser.parse_args()

    save_dir = args.save_dir or args.outputs_root
    save_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluando PUB-642 (test 2019–2024) en dispositivo: {device}")

    seen_ids = pd.read_csv("data/processed/basins_pub642_train.csv")["gauge_id"].tolist()
    nearby_ids = pd.read_csv("data/processed/basins_pub642_nearby.csv")["gauge_id"].tolist()
    regime_ids = pd.read_csv("data/processed/basins_pub642_regime.csv")["gauge_id"].tolist()

    groups = (
        ("seen_530", seen_ids),
        ("pub_nearby_68", nearby_ids),
        ("pub_regime_44", regime_ids),
    )

    cache_payload: dict[str, dict] = {"predictions": {}, "metrics": {}}
    metrics_rows: list[pd.DataFrame] = []
    comparison_dict: dict[str, pd.DataFrame] = {}

    selected = (
        [(eid, cfgp) for eid, cfgp in EXPERIMENTS if eid in set(args.only)]
        if args.only
        else EXPERIMENTS
    )

    for exp_id, cfg_path in selected:
        ckpt_path = args.outputs_root / exp_id / "best_model.pt"
        if not ckpt_path.exists():
            print(f"[SKIP] No se encontró {ckpt_path}")
            continue

        t0 = time.time()
        cfg = load_config(cfg_path)
        model = load_trained_model(cfg, ckpt_path, device=device)
        print(f"\n--- {exp_id} ---")

        for group_name, gids in groups:
            preds = predict_test_by_basin(
                model, cfg, device=device, batch_size=args.batch_size, gauge_ids=gids
            )
            mdf = compute_basin_metrics(preds, include_peak_timing=True)
            key = f"{exp_id}__{group_name}"
            if group_name != "seen_530" or args.save_seen_preds:
                cache_payload["predictions"][key] = preds
            cache_payload["metrics"][key] = mdf
            comparison_dict[key] = mdf

            tagged = mdf.reset_index()
            tagged.insert(0, "group", group_name)
            tagged.insert(0, "experiment", exp_id)
            metrics_rows.append(tagged)

            iqr_nse = mdf["nse"].quantile(0.75) - mdf["nse"].quantile(0.25)
            print(
                f"  {group_name:14s} | NSE med={mdf['nse'].median():.3f} (IQR={iqr_nse:.3f}) | "
                f"KGE med={mdf['kge'].median():.3f} | FHV med={mdf['fhv'].median():.1f}% | "
                f"Δt_peak med={mdf['delta_t_peak'].median():.1f}h"
            )
        print(f"  Tiempo total {exp_id}: {time.time() - t0:.1f}s")

    if not metrics_rows:
        print("No se evaluó ningún experimento (revisa --outputs-root).")
        return

    all_metrics_df = pd.concat(metrics_rows, ignore_index=True)
    csv_path = save_dir / f"{args.prefix}_metrics.csv"
    all_metrics_df.to_csv(csv_path, index=False)

    cache_path = save_dir / f"{args.prefix}_unseen_cache.pkl"
    save_eval_cache(cache_payload, cache_path)

    cols = ["nse", "kge", "r", "alpha", "beta", "fhv", "flv", "delta_t_peak"]
    summary_table = build_comparison_table(comparison_dict, cols=cols)
    print("\n=== Resumen Test 2019–2024: Mediana (IQR) ===")
    print(summary_table.to_string())
    print(f"\nGuardado:\n  - {csv_path}\n  - {cache_path}")


if __name__ == "__main__":
    main()
