# Apéndice B: Hoja de Referencia Rápida (Ecuaciones, Dimensiones e Hiperparámetros)

Este apéndice condensa en formato de consulta rápida las ecuaciones centrales, las dimensiones de tensores en los tres repositorios del ecosistema (`hourly-hydrology`, `emma_downscaler` y `precipscaler`), los hiperparámetros clave de los experimentos `E1` a `E7c` y de los modelos de `downscaling`, el catálogo maestro de bases de datos y la lista de verificación operativa para evitar fugas de datos y errores al pasar de Google Colab a un clúster HPC.

## B.1 Ecuaciones esenciales de referencia

### Función de pérdida hidrológica regional $\text{NSE}^*$

$$\mathcal{L}_{\text{NSE}^*} = \frac{1}{B} \sum_{k=1}^{B} \frac{(\hat{y}_k - y_k)^2}{(s_{b(k)} + \epsilon)^2}$$

Donde $s_{b(k)}$ es la desviación estándar del caudal observado de la cuenca $b(k)$ calculada **únicamente sobre `train`**, con $\epsilon = 0.1\text{ mm/d}$ en paso diario y $\epsilon = 0.005\text{ mm/h}$ en paso horario.

### Compuerta estática de la EA-LSTM

$$\mathbf{i} = \sigma(\mathbf{W}_i \mathbf{x}_{\text{stat}} + \mathbf{b}_i), \qquad \mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i} \odot \mathbf{g}_t, \qquad \mathbf{h}_t = \mathbf{o}_t \odot \tanh(\mathbf{c}_t)$$

La compuerta $\mathbf{i} \in [0, 1]^{H}$ se calcula una sola vez por cuenca y modula qué neuronas del estado de celda se activan para esa cuenca.

### Almost-Fair CRPS (`afCRPS`)

$$\text{afCRPS}(\{\hat{y}^{(m)}\}_{m=1}^M, y) = \frac{1}{M}\sum_{m=1}^{M} |\hat{y}^{(m)} - y| - \left[\frac{\alpha}{2M(M-1)} + \frac{1-\alpha}{2M^2}\right] \sum_{m=1}^{M}\sum_{k=1}^{M} |\hat{y}^{(m)} - \hat{y}^{(k)}|$$

Con $\alpha = 0.95$ por defecto en `precipscaler` (`alpha = 1.0` recupera el Fair CRPS puro; `alpha = 0.0` recupera el CRPS empírico estándar).

### Pérdida compuesta espaciotemporal (`MultiscaleTrajectoryCRPSLoss`)

$$\mathcal{L}_{\text{total}} = w_{\text{pix}} \mathcal{L}_{\text{pix}} + w_{\text{log}} \mathcal{L}_{\text{log1p}} + w_{\text{ms}} \mathcal{L}_{\text{ms}} + w_{\text{acc}} \mathcal{L}_{\text{acc6h}} + w_{\Delta t} \mathcal{L}_{\Delta t}$$

Donde $\mathcal{L}_{\text{log1p}}$ aplica $\log(1 + \max(y, 0) / s)$, $\mathcal{L}_{\text{ms}}$ promedia el `afCRPS` en bloques espaciales `2x2`, `4x4` y `8x8` con enmascaramiento de cobertura radar, $\mathcal{L}_{\text{acc6h}}$ conserva el acumulado cada 6 horas y $\mathcal{L}_{\Delta t}$ evalúa los cambios horarios $Y_t - Y_{t-1}$.

## B.2 Tabla maestra de dimensiones de tensores

Convenciones usadas: `B` = tamaño de lote (`batch_size`), `L` = longitud de secuencia temporal, `D_dyn` = variables meteorológicas dinámicas, `D_stat` = atributos estáticos de cuenca, `H_dim` = `hidden_size` de la LSTM, `M` = número de miembros del ensamble, `C` = canales de entrada/salida, `T` = pasos horarios de la trayectoria, `H, W` = alto y ancho de la grilla espacial.

| Repositorio / Módulo | Tensor / Etapa | Forma (`Shape`) | Unidades / Notas |
| :--- | :--- | :--- | :--- |
| `hourly-hydrology` (`LSTM`, `E1–E5`) | Entrada concatenada `X` | `[B, L, D_dyn + D_stat]` | `L=365` (diario) o `L=168/336` (horario); `D_dyn=4`, `D_stat=12` |
| `hourly-hydrology` (`EA-LSTM`, `E1b`) | Dinámicos / Estáticos / Compuerta `i` | `[B, L, D_dyn]` / `[B, D_stat]` / `[B, H_dim]` | `i` se calcula una vez y se reutiliza en los `L` pasos |
| `hourly-hydrology` (`MF-LSTM`, `E6a`, `E7a`) | Secuencia comprimida 1 año | `[B, 313, D_dyn]` + `[B, D_stat]` | `24` semanales + `193` diarios + `96` horarios; proyección `Linear(4, 8)` |
| `hourly-hydrology` (`MTS-LSTM`, `E6b`, `E7b–c`) | Rama diaria / Rama horaria | `[B, 351, D_in]` -> `[B, 336, D_in]` | Transferencia lineal `(h_d, c_d)` -> `(h_0, c_0)`; `seq_len=687` en disco |
| `hourly-hydrology` (Salida) | Predicción horaria o diaria `y_hat` | `[B, 1]` (o `[B, 2]` en `E7c` dual) | Unidades físicas `mm/d` o `mm/h` para pérdida `NSE*` |
| `emma_downscaler` (Espacial 2D) | Entrada gruesa + estáticos + ruido | `[B, C_in + C_noise, H, W]` | `C_noise=2` con ruido grueso (`factor=[8, 16]`), `upsample=bilinear` |
| `emma_downscaler` (Temporal) | Ventana de puenteo temporal (`T=6`) | `[B, M, T, H, W]` | Estado `t0` y `t6` + ruido AR(1) (`noise_hours=3`) |
| `precipscaler` (`TrajectoryUNet` / `HourGlass-3D`) | Entrada de trayectoria gruesa | `[B, C_in, T, H, W]` | Campos `ERA5`/`AIFS` interpolados + estáticos + ciclo diurno |
| `precipscaler` (Salida ensamble) | Trayectorias horarias de lluvia `ens` | `[B, M, T, H, W]` | Precipitación física `mm/h` (`>= 0` vía `Softplus` o `ReLU`) |
| `precipscaler` (`MultiscaleTrajectoryCRPSLoss`) | Target radar y máscara `RADOLAN` | `[B, 1, T, H, W]` / `[B, T, H, W]` | Máscara `>= 0.5` en bloques `2x2`, `4x4`, `8x8` |
| Acoplamiento Cuenca (Tesis) | Agregador conservativo `W_poly` | `[N_basins, H * W]` (dispersa) | Proyecta `[B, M, T, H, W]` -> `[B, M, T, N_basins]` conservando masa |

## B.3 Tabla maestra de hiperparámetros y pesos de pérdida

### Experimentos hidrológicos (`hourly-hydrology`, `E1` a `E7c`)

| Experimento | Modelo | Resolución / Split | `seq_len` (`L`) | `hidden_size` / `dropout` | `batch_size` / `epochs` | `lr` inicial y *schedule* | Pérdida y pesos específicos |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **E1** | LSTM | Diario / 100 cuencas (temporal) | `365` d | `128` / `0.4` | `256` / `30` (pac. `6`) | `1e-3` -> `5e-4` (ep.15) -> `1e-4` (ep.25) | `NSE*` (`eps=0.1`) |
| **E1b** | EA-LSTM | Diario / 100 cuencas (temporal) | `365` d | `128` / `0.4` | `256` / `30` (pac. `6`) | `1e-3` -> `5e-4` (ep.15) -> `1e-4` (ep.25) | `NSE*` (`eps=0.1`) |
| **E2** | LSTM (sin estáticos) | Diario / 100 cuencas (temporal) | `365` d | `128` / `0.4` | `256` / `30` (pac. `6`) | `1e-3` -> `5e-4` (ep.15) -> `1e-4` (ep.25) | `NSE*` (`eps=0.1`), `use_static=false` |
| **E3** | LSTM | Diario / 100 cuencas (temporal) | `365` d | `128` / `0.4` | `256` / `30` (pac. `6`) | `1e-3` -> `5e-4` (ep.15) -> `1e-4` (ep.25) | `MSE` enmascarado |
| **E4** | LSTM | Horario / 35 cuencas (temporal) | `336` h (`168` h abl.) | `128` / `0.4` | `256–512` / `20` (pac. `5`) | `1e-3` -> `5e-4` (ep.10) -> `1e-4` (ep.16) | `NSE*` (`eps=0.005`) |
| **E5** | LSTM | Diario / mismas 35 cuencas | `365` d | `128` / `0.4` | `256` / `20` (pac. `5`) | `1e-3` -> `5e-4` (ep.10) -> `1e-4` (ep.16) | `NSE*` (`eps=0.1`) |
| **E6a** | MF-LSTM | Horario / 35 cuencas (1 año) | `313` pasos (`embed=8`) | `128` / `0.4` | `512` / `20` (pac. `5`) | `1e-3` -> `5e-4` -> `1e-4` | `NSE*` (`eps=0.005`) |
| **E6b** | MTS-LSTM | Horario / 35 cuencas (1 año) | `351` d + `336` h (`687`) | `128` / `0.4` | `512` / `20` (pac. `5`) | `1e-3` -> `5e-4` -> `1e-4` | `NSE*` (`eps=0.005`) |
| **E7a** | MF-LSTM | Horario / 50 cuencas (PUB `40/10`) | `313` pasos (`embed=8`) | `128` / `0.4` | `1024` / `12` (pac. `4`) | `5e-4` -> `2e-4` (ep.5) -> `5e-5` (ep.8) | `NSE*` (`eps=0.005`) |
| **E7b** | MTS-LSTM | Horario / 50 cuencas (PUB `40/10`) | `351` d + `336` h (`687`) | `128` / `0.4` | `1024` / `12` (pac. `4`) | `5e-4` -> `2e-4` (ep.5) -> `5e-5` (ep.8) | `NSE*` (`eps=0.005`) |
| **E7c** | MTS-LSTM consistente | Horario / 50 cuencas (PUB `40/10`) | `351` d + `336` h (`687`) | `128` / `0.4` | `1024` / `12` (pac. `4`) | `5e-4` -> `2e-4` (ep.5) -> `5e-5` (ep.8) | `NSE*` horario + `0.5 * NSE*_daily` + `0.1 * consistency` |

Todos los experimentos hidrológicos fijan `seed = 42`, precisión `float32`, optimizador `Adam` y `grad_clip = 1.0`.

### Modelos de `downscaling` (`emma_downscaler` y `precipscaler`)

| Modelo / Componente | Parámetros estructurales clave | Entrenamiento y optimización | Pérdida y pesos por defecto |
| :--- | :--- | :--- | :--- |
| **Emma Spatial U-Net** (`t2m`, Francia) | `base_channels=32`, `depth=3`, `upsample=bilinear`, `noise_channels=2` (`factor=[8, 16]`, `fine_frac=0.0`) | `batch_size=8`, `epochs=20`, `lr=1e-3`, `weight_decay=1e-4`, `M=4` train / `8` eval | `CRPS` solo sobre tierra (`land_only=true`) |
| **Emma Temporal U-Net** (`t2m`, 1 h) | Inicializada desde modelo espacial + puenteo temporal + ruido AR(1) (`noise_hours=3`) | Fase 1: `OneCycleLR` (mejor ep. `8`). Fase 2: `6` ep. a `lr=3e-4` | Fase 1: `CRPS`. Fase 2: `CRPS` + multiescala `[2, 4, 8, 16]` |
| **TrajectoryUNet** (`precipscaler`) | U-Net 2D + bloques `TimeMix` (con `zero-init`) + `GroupNorm` + `FiLM` | `AdamW`, `OneCycleLR`, precisión mixta `bfloat16`/`float16`, `M=4` a `8` | `MultiscaleTrajectoryCRPSLoss` |
| **HourGlass-3D-UNet** (`precipscaler`) | Codificador/decodificador espaciotemporal 3D con atención en cuello de botella y conservación de bloques | `AdamW`, `OneCycleLR`, `grad_clip=1.0`, inferencia por mosaicos con ventana de Hann | `MultiscaleTrajectoryCRPSLoss` |
| **MultiscaleTrajectoryCRPSLoss** | `alpha=0.95`, `pool_scales=(2, 4, 8)`, `accum_hours=6`, `log_scale=1.0` | Aplica máscara de radar válida (`>= 0.5` en submuestreo) | `w_pixel=1.0`, `w_log_pixel=0.25`, `w_multiscale=0.5`, `w_accum=0.5`, `w_delta_t=0.25` |

## B.4 Tabla maestra de conjuntos de datos hidrológicos y meteorológicos

| Dataset / Modelo | Categoría | Cobertura | Resolución espacial | Paso temporal | Periodo / Horizonte | Uso principal |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CAMELS-US** | Hidrología de cuencas | EE. UU. (671 cuencas) | Escala de cuenca | `1 d` | `1980–2014` | Benchmark clásico de Kratzert (2018, 2019) |
| **Caravan** | Hidrología global unificada | Global (>6,800 cuencas) | Escala de cuenca | `1 d` | Variable | Estandarización de atributos y transferencia regional |
| **CAMELS-DE-1h** | Hidrología horaria | Alemania (1,611 cuencas) | Escala de cuenca | `1 h` | `2001–2024` | Base principal de `hourly-hydrology` y la tesis MSc |
| **ERA5** | Reanálisis global | Global | ~31 km (`0.25°`) | `1 h` | `1940–presente` | Forzamiento histórico grueso y pares de entrenamiento |
| **RADOLAN / RADKLIM** | Radar meteorológico ajustado | Alemania | `1 km` | `1 h` | `2001–presente` | Verdad terreno para `downscaling` 2D/3D de lluvia |
| **CERRA** | Reanálisis regional europeo | Europa | `5.5 km` | `3 h` (+`1 h`/`2 h` fcst) | `1984–2021` | Objetivo de alta resolución en `emma_downscaler` |
| **NASA IMERG** | Precipitación satelital | Cuasi global (`60°S–60°N`) | ~10 km (`0.1°`) | `30 min` / `1 h` | `2000–presente` | Validación espacial de la tesis en una segunda región |
| **ECMWF AIFS / AIFS-ENS** | Pronóstico global IA | Global | ~28 km (`0.25°`) | `6 h` | Hasta `+360 h` (15 d) | Pronóstico de mediano plazo y entrada de `downscaling` |
| **ECMWF IFS ENS** | Pronóstico global físico | Global | ~9 km | `3 h` (`0–144 h`) / `6 h` (`144–360 h`) | Hasta `+360 h` (15 d) | Referencia física global con cambio de paso temporal |
| **ICON-D2** | Pronóstico regional convectivo | Alemania y entorno | ~2.2 km | `1 h` | Hasta `+48 h` (2 d) | Forzamiento horario de corto plazo de alta resolución |
| **ICON-EU** | Pronóstico regional | Europa | ~6.5–7 km | `1 h` (`0–78 h`) / `3 h` (`78–120 h`) | Hasta `+120 h` (5 d) | Pronóstico puente multi-resolución |
| **Aurora 1.5** | Modelo fundacional IA | Global / corridas locales | ~10–28 km | `6 h` | Eventos extremos | Comparación en casos seleccionados de inundación |

## B.5 Lista de verificación: cero fuga de datos e ingeniería Colab-a-HPC

Esta lista resume los controles obligatorios antes de lanzar cualquier entrenamiento largo en GPU o subir resultados definitivos a la tesis.

### Control de cero fuga de datos (*Zero Data Leakage*)

- [ ] **Escalado estricto sobre `train`:** La media `mu` y la desviación estándar `sigma` de variables dinámicas y estáticas se calculan solo con las fechas (y cuencas, en splits PUB) del conjunto `train`, y se guardan en `scaler_stats.json` antes de tocar `val` o `test`.
- [ ] **Varianza de cuenca `s_b` aislada:** La desviación estándar del caudal `s_b` usada en `NSE*` proviene únicamente del periodo `train` (o se fija con una estadística robusta fuera de prueba en cuencas PUB).
- [ ] **Cero rellenado con ceros en targets:** Los pasos con caudal observado `NaN` o píxeles fuera del alcance radar se enmascaran en la pérdida; nunca se reemplazan por `0.0`.
- [ ] **Separación de ventanas en fronteras de split:** En secuencias largas (`L = 365 d` o `1 año`), la última fecha de `train` no se solapa con los targets de `val`, y los eventos de `test` no intervienen ni en el `early stopping` ni en la selección de hiperparámetros.
- [ ] **Alineación temporal exacta de pronósticos:** Verificar si la precipitación del modelo atmosférico es acumulada desde `step 0`, acumulada en el intervalo previo `(t - Δt, t]` o tasa instantánea, y confirmar que la zona horaria sea `UTC` en ambos extremos.

### Ingeniería reproducible de local a Colab y HPC

- [ ] **Regla del *smoke test* local en CPU:** Antes de gastar CCUs en Colab o tiempo de cola en el HPC del ECMWF, ejecutar una prueba local rápida (2 cuencas o 4 recortes, 2 épocas) verificando dimensiones exactas, `loss` finito y gradientes no nulos.
- [ ] **Checkpoints frecuentes y recuperación automática:** Guardar `best_model.pt` según métrica de validación y `last_checkpoint.pt` (con estado del modelo, optimizador, *scheduler* y época) cada 1 a 5 épocas para tolerar desconexiones en Colab o límites de tiempo de pared (*walltime*) en Slurm.
- [ ] **Código modular en `.py`:** Mantener arquitecturas, pérdidas y bucles en `src/` bajo control de versiones con `uv` (`pyproject.toml` y `uv.lock`). Los cuadernos `.ipynb` solo actúan como lanzadores ligeros o libretas de visualización.
- [ ] **Evaluación estandarizada y trazable:** Guardar `config.yaml`, `history.json`, predicciones de prueba y métricas por cuenca (mediana, IQR, CDF, `FHV`, `FLV`, `delta_t_peak`, `CRPS`) en una carpeta por experimento (`outputs/<experiment_id>/`) sin sobrescribir corridas previas.
