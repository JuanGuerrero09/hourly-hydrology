# AGENTS.md — Regional Rainfall-Runoff LSTM & EA-LSTM

## 1. Propósito del repositorio

Recreación modular en PyTorch de modelos hidrológicos regionales basados en LSTM y EA-LSTM (Kratzert et al., 2018, 2019; Gauch et al., 2021), con transición a paso horario en CAMELS-DE-1h.

> **Especificación científica:** Antes de implementar modelos, pérdidas o scripts de evaluación, consulta `EXPERIMENTS.md` para la matriz de experimentos (E1–E5, incluyendo E1b EA-LSTM), hiperparámetros y particiones temporales.

## 2. Entorno y flujo de cómputo

- **Entorno local (WSL / Ubuntu):** Gestión de dependencias con `uv` (`uv run python ...`). PyTorch en CPU-only para desarrollo, depuración y _smoke tests_.
- **Entorno remoto (Google Colab):** Reservado exclusivamente para entrenamientos completos en GPU (presupuesto de 200 CCUs/mes).
- **Regla de oro:** Ningún script se sube a Colab sin pasar primero un _smoke test_ local en CPU (2 cuencas, 2 épocas, verificación de dimensiones y _loss_ finito).

## 3. Estructura esperada del proyecto

```text
.
├── AGENTS.md
├── EXPERIMENTS.md
├── pyproject.toml
├── configs/               # Archivos YAML por experimento (e1..e6b)
├── data/                  # Ignorado por Git (/data/raw y /data/processed)
├── outputs/               # Ignorado por Git (checkpoints best_model.pt e history.json)
├── src/
│   └── hourly_hydrology/
│       ├── data/          # dataset.py (HydroDataset) y multifreq_dataset.py (MF/MTS)
│       ├── models/        # lstm.py, ealstm.py, mflstm.py y mtslstm.py
│       ├── losses.py      # NSE* loss (con eps configurable) y MSE enmascarado
│       ├── metrics.py     # NSE, KGE (r, alpha, beta), FHV, FLV, delta_t_peak
│       ├── train.py       # Bucle de entrenamiento, clipping, early stopping y checkpoints
│       ├── evaluation.py  # Inferencia en test por cuenca, resúmenes y compuerta i
│       └── plots.py       # Curvas CDF, scatter ΔNSE, PCA de compuerta i e hidrogramas
├── scripts/               # 01_explore_and_sample.py, 02_preprocess_and_scale.py, 03_preprocess_hourly.py, smoke_test.py, run_experiment.py
├── tests/                 # Pruebas unitarias con pytest (dataset, losses, models, metrics)
└── notebooks/             # Lanzador ligero para Colab (colab_runner.ipynb) y cuaderno de resultados (results.ipynb)
```

## 4. Reglas estrictas de código y rigor científico

1. **Anotación explícita de tensores:** Documenta las dimensiones en comentarios en cada transformación relevante usando la convención `[B, L, D]` (`B`: batch, `L`: longitud de secuencia, `D`: features).
2. **Cero fuga de datos (_Zero Data Leakage_):**
   - La media ($\mu$) y desviación estándar ($\sigma$) para $z$-score se calculan **únicamente** sobre el periodo `train`.
   - La desviación estándar del caudal por cuenca ($s_b$) usada en $\text{NSE}^*$ se calcula **únicamente** sobre el periodo `train`.
   - Los parámetros de normalización deben guardarse en disco (`scaler_stats.json` o `.pt`) para reutilizarse en `val` y `test`.
3. **Precisión y estabilidad numérica:** Usa `torch.float32` por defecto, `gradient clipping` (`max_norm=1.0`) y fija semillas (`seed=42`) en `random`, `numpy` y `torch`.
4. **Manejo de NaNs:** Enmascara o filtra pasos con caudal observado `NaN` en el cálculo de la pérdida; nunca rellenes el target $Y$ con ceros.
5. **Checkpoints obligatorios:** Guarda el mejor modelo según pérdida de validación (`best_model.pt`) y el último estado cada 5 épocas para tolerar desconexiones en Colab.

## 5. Convenciones de trabajo con agentes

- Escribe código Python modular en `.py`; no generes lógica principal dentro de celdas `.ipynb`.
- Ante cambios en arquitecturas (`lstm.py`, `ealstm.py`) o `losses.py`, crea o actualiza una prueba rápida de dimensiones y gradiente (`pytest` o script en `scripts/smoke_test.py`).
- No instales librerías nuevas sin actualizar `pyproject.toml` vía `uv add`.
