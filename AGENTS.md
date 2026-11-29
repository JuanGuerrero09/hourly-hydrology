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
├── configs/               # Archivos YAML/JSON por experimento (e1.yaml, e1b_ealstm.yaml, etc.)
├── data/                  # Ignorado por Git (raw/ y processed/)
├── src/
│   ├── data/              # Carga, muestreo estratificado, escalado y Dataset/DataLoader
│   ├── models/            # lstm.py (estándar) y ealstm.py (Entity-Aware LSTM)
│   ├── losses.py          # NSE* loss y MSE
│   ├── metrics.py         # NSE, KGE (r, alpha, beta), FHV, FLV, delta_t_peak
│   └── train.py           # Bucle de entrenamiento, early stopping y checkpoints
├── scripts/               # Scripts ejecutables (preprocess.py, run_experiment.py, evaluate.py)
└── notebooks/             # Solo lanzadores ligeros para Colab (montar Drive + llamar a src/)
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
