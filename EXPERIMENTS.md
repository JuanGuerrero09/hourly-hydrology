# EXPERIMENTS.md — Diseño Experimental y Referencias

Este documento define el protocolo científico para recrear los fundamentos de modelación lluvia-escorrentía regional con Deep Learning y preparar la transición a resolución horaria en **CAMELS-DE-1h**.

---

## 1. Base bibliográfica por componente

| Componente del diseño                                                           | Paper de referencia                                                                                                                  | Aporte específico que se recrea                                                                                                                             |
| :------------------------------------------------------------------------------ | :----------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Arquitectura base LSTM (_many-to-one_) y ventana temporal**                   | **Kratzert et al. (2018)**, _HESS_ — _"Rainfall–runoff modelling using Long Short-Term Memory (LSTM) networks"_                      | Uso de secuencias meteorológicas históricas (`L=365` días) para predecir caudal diario y dinámica de memoria hidrológica.                                   |
| **Modelación regional, atributos estáticos, EA-LSTM y pérdida $\text{NSE}^\*$** | **Kratzert et al. (2019)**, _HESS_ — _"Towards learning universal, regional, and local hydrological behaviors via machine learning"_ | Entrenamiento conjunto multi-cuenca, función de pérdida $\text{NSE}^*$ normalizada por cuenca y arquitectura **EA-LSTM** con compuerta de entrada estática. |
| **Salto a paso horario y MTS-LSTM**                                             | **Gauch et al. (2021)**, _HESS_ — _"Rainfall–runoff prediction at multiple timescales with a single Long Short-Term Memory network"_ | Dinámica de respuesta rápida en resolución horaria (`L=168`–`336` h), contraste frente a diario y arquitectura **MTS-LSTM** (diario $\rightarrow$ transferencia `(h, c)` $\rightarrow$ horario). |
| **LSTM multifrecuencia en una celda (MF-LSTM) y dataset horario**               | **Acuña Espinoza et al. (2025)**, _HESS_ & **Dolich et al. (2026)**, _ESSD_ — _CAMELS-DE-1h_                                         | Secuencia comprimida de 1 año en **313 pasos** (`24` semanales + `193` diarios + `96` horarios) con capas de *embedding* (`embed_dim=8`) sobre **CAMELS-DE-1h**. |

---

## 2. Datos y partición temporal

### A. Muestreo estratificado de cuencas

- **Bloque 1 — Diario (100 cuencas):** Estratificadas por percentiles en:
  1. Área de cuenca (`< 100 km²` hasta `> 1,000 km²`).
  2. Régimen climático (índice de aridez $PET/P$ y fracción de nieve).
  3. Elevación media y pendiente.
- **Bloque 2 — Horario en CAMELS-DE-1h (35 cuencas):** Cuencas con cobertura horaria completa y alta calidad, priorizando cuencas pequeñas y medianas (`50–500 km²`) con tiempo de concentración menor a 24 h.

### B. Partición temporal estricta

| Split     | Periodo base                      | Uso                                                         |
| :-------- | :-------------------------------- | :---------------------------------------------------------- |
| **Train** | 2001-01-01 a 2010-12-31 (10 años) | Ajuste de pesos, estadísticos $z$-score y $s_b$ por cuenca. |
| **Val**   | 2011-01-01 a 2013-12-31 (3 años)  | _Early stopping_ y selección de mejor _checkpoint_.         |
| **Test**  | 2014-01-01 a 2018-12-31 (5 años)  | Evaluación ciega final y diagnóstico de extremos.           |

_(Si la disponibilidad de precipitación radar en CAMELS-DE-1h acorta el inicio, desplazar manteniendo proporción ~60% / 20% / 20% en años completos)._

### C. Variables y escalado

- **Dinámicas ($X\_{\text{dyn}}$):** Precipitación, temperatura del aire, radiación solar de onda corta y humedad/presión de vapor.
- **Estáticas ($X\_{\text{stat}}$):** 10–12 atributos físicos (área, elevación, pendiente, precipitación media, temperatura media, aridez, fracción de nieve, profundidad y porosidad de suelo, fracción bosque y fracción urbana).
- **Target ($Y$):** Caudal específico en `mm/d` (Bloque 1) o `mm/h` (Bloque 2).
- **Normalización:** $z$-score global sobre `train` para $X_{\text{dyn}}$ y $X_{\text{stat}}$. Target $Y$ en unidades físicas para $\text{NSE}^*$.

---

## 3. Arquitecturas y función de pérdida

### A. LSTM Estándar (Kratzert et al., 2018)

- Concatenación en cada paso temporal: $\mathbf{X} = [\mathbf{X}_{\text{dyn}} \,\|\, \mathbf{X}_{\text{stat}}] \in \mathbb{R}^{B \times L \times (D_{\text{dyn}} + D_{\text{stat}})}$.
- 1 capa LSTM (`hidden_size=128`) $\rightarrow$ `Dropout(0.4)` sobre el último estado oculto $\mathbf{h}_L$ $\rightarrow$ `Linear(128, 1)`.

### B. EA-LSTM — Entity-Aware LSTM (Kratzert et al., 2019)

- Separa el rol de los atributos estáticos y dinámicos:
  - **Compuerta de entrada estática** (calculada una sola vez por secuencia/cuenca):
    $$\mathbf{i} = \sigma(\mathbf{W}_i \mathbf{x}_{\text{stat}} + \mathbf{b}_i)$$
  - **Compuertas dinámicas** (en cada paso $t = 1, \dots, L$ usando solo $\mathbf{x}_{\text{dyn}, t}$ y $\mathbf{h}_{t-1}$):
    $$\mathbf{f}_t = \sigma(\mathbf{W}_f \mathbf{x}_{\text{dyn}, t} + \mathbf{U}_f \mathbf{h}_{t-1} + \mathbf{b}_f)$$
    $$\mathbf{g}_t = \tanh(\mathbf{W}_g \mathbf{x}_{\text{dyn}, t} + \mathbf{U}_g \mathbf{h}_{t-1} + \mathbf{b}_g)$$
    $$\mathbf{o}_t = \sigma(\mathbf{W}_o \mathbf{x}_{\text{dyn}, t} + \mathbf{U}_o \mathbf{h}_{t-1} + \mathbf{b}_o)$$
    $$\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i} \odot \mathbf{g}_t, \qquad \mathbf{h}_t = \mathbf{o}_t \odot \tanh(\mathbf{c}_t)$$
- **Valor añadido:** Permite extraer el vector $\mathbf{i} \in \mathbb{R}^{H_{\text{dim}}}$ por cuenca tras el entrenamiento para analizar _clustering_ de comportamientos hidrológicos.

### C. Función de pérdida $\text{NSE}^*$ (Kratzert et al., 2019)

$$\mathcal{L}_{\text{NSE}^*} = \frac{1}{B} \sum_{k=1}^{B} \frac{(\hat{y}_k - y_k)^2}{(s_{b(k)} + \epsilon)^2}, \qquad \epsilon = 0.1 \text{ (diario, mm/d)} \;\;|\;\; \epsilon = 0.005 \text{ (horario, mm/h)}$$

### D. Arquitecturas multifrecuencia horarias (`E6a` y `E6b`, 1 año = 8,760 h)

- **MF-LSTM (`E6a`, Acuña Espinoza et al., 2025):** comprime `8,760 h` en `313` pasos (`24` semanales + `193` diarios + `96` horarios), proyecta cada frecuencia con su propia capa `Linear(4, 8)` y los pasa por **1 solo `nn.LSTM`**.
- **MTS-LSTM (`E6b`, Gauch et al., 2021):** `lstm_daily` recorre `351` días, transfiere `(h_d, c_d)` mediante capas lineales (`transfer_h`, `transfer_c`) y `lstm_hourly` recorre las últimas `336` horas arrancando desde ese estado.

---

## 4. Matriz de experimentos (11 ejecuciones)

| ID      | Bloque   | Resolución                      | Modelo       | Atributos estáticos     | Pérdida        | Objetivo / Hipótesis                                                                             |
| :------ | :------- | :------------------------------ | :----------- | :---------------------- | :------------- | :----------------------------------------------------------------------------------------------- |
| **E1**  | Bloque 1 | Diaria (100 cuencas)            | LSTM         | Sí (concatenados)       | $\text{NSE}^*$ | **Línea base regional** (Kratzert 2018/2019).                                                    |
| **E1b** | Bloque 1 | Diaria (100 cuencas)            | **EA-LSTM**  | Sí (compuerta estática) | $\text{NSE}^*$ | Comparar precisión e interpretabilidad de la compuerta $\mathbf{i}$ frente a E1 (Kratzert 2019). |
| **E2**  | Bloque 1 | Diaria (100 cuencas)            | LSTM         | **No**                  | $\text{NSE}^*$ | Cuantificar la ganancia real de los atributos físicos de cuenca.                                 |
| **E3**  | Bloque 1 | Diaria (100 cuencas)            | LSTM         | Sí (concatenados)       | **MSE**        | Demostrar el sesgo del MSE hacia cuencas caudalosas frente a $\text{NSE}^*$.                     |
| **E4**  | Bloque 2 | Horaria (35 cuencas)            | LSTM         | Sí (concatenados)       | $\text{NSE}^*$ | Salto a paso horario en CAMELS-DE-1h (`L=336` h y ablación `L=168` h).                           |
| **E5**  | Bloque 2 | Diaria (mismas 35 cuencas)      | LSTM         | Sí (concatenados)       | $\text{NSE}^*$ | Contraste justo 35 vs. 35 (diario vs. horario re-muestreado y en picos extremos).                |
| **E6a** | Bloque 2 | Horaria (35 cuencas, 1 año)     | **MF-LSTM**  | Sí (concatenados)       | $\text{NSE}^*$ | Recuperar memoria estacional de 1 año en 313 pasos (benchmark oficial CAMELS-DE-1h).             |
| **E6b** | Bloque 2 | Horaria (35 cuencas, 1 año)     | **MTS-LSTM** | Sí (concatenados)       | $\text{NSE}^*$ | Comparar transferencia de estados diario $\rightarrow$ horario (Gauch 2021) frente a MF-LSTM.    |
| **E7a** | Bloque 3 | Horaria (50 cuencas, 2001–2024) | **MF-LSTM**  | Sí (concatenados)       | $\text{NSE}^*$ | Generalización temporal (40 vistas) y espacial PUB (10 no vistas) con MF-LSTM.                   |
| **E7b** | Bloque 3 | Horaria (50 cuencas, 2001–2024) | **MTS-LSTM** | Sí (concatenados)       | $\text{NSE}^*$ | Generalización temporal (40 vistas) y espacial PUB (10 no vistas) con MTS-LSTM.                  |
| **E7c** | Bloque 3 | Horaria (50 cuencas, 2001–2024) | **MTS-LSTM** (dual head) | Sí (concatenados) | $\text{NSE}^* + \mathcal{L}_{\text{cons}}$ | MTS-LSTM con cabeza diaria y pérdida de consistencia entre escalas (`daily_loss_weight=0.5`, `consistency_weight=0.1`). |

---

## 5. Hiperparámetros y presupuesto de cómputo

| Parámetro                  | Bloque 1 (E1, E1b, E2, E3)                                            | Bloque 2 (E4, E5)                                                     |
| :------------------------- | :-------------------------------------------------------------------- | :-------------------------------------------------------------------- |
| `seq_len` ($L$)            | `365` días                                                            | `336` h (14 días) / ablación `168` h (7 días)                         |
| `hidden_size`              | `128`                                                                 | `128`                                                                 |
| `dropout`                  | `0.4`                                                                 | `0.4`                                                                 |
| `batch_size`               | `256`                                                                 | `256` (o `512` según VRAM)                                            |
| `optimizer` / `lr`         | Adam (`1e-3` $\rightarrow$ `5e-4` ep. 15 $\rightarrow$ `1e-4` ep. 25) | Adam (`1e-3` $\rightarrow$ `5e-4` ep. 10 $\rightarrow$ `1e-4` ep. 16) |
| `epochs` / paciencia       | `30` / paciencia `6`                                                  | `20` / paciencia `5`                                                  |
| **Consumo estimado Colab** | **~5–8 CCUs** (4 ejecuciones)                                         | **~10–20 CCUs** (2 ejecuciones)                                       |

---

## 6. Protocolo de evaluación (sobre Test)

Reportar **mediana e IQR** por cuenca (evitar basar conclusiones solo en la media):

- **Métricas globales:** NSE y KGE (desglosado en $r$, $\alpha$, $\beta$).
- **Extremos y flujo base:** FHV (sesgo en top 2% caudales máximos), FLV (sesgo en bottom 30% caudales bajos) y $\Delta t_{\text{peak}}$ en horas (para Bloque 2).
- **Diagnósticos visuales:**
  1. Curvas CDF de NSE comparando **E1 vs. E1b vs. E2 vs. E3**.
  2. _Scatter_ de $\Delta\text{NSE}$ (E1 − E3) vs. caudal medio / área de cuenca.
  3. Proyección 2D (PCA/UMAP) de las activaciones de la compuerta estática $\mathbf{i}$ de **E1b** coloreada por aridez o elevación.
  4. Hidrogramas de eventos extremos en 3 cuencas rápidas de **E4 vs. E5**.
