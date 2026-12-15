# Apéndice A: Glosario Técnico Bilingüe

Este glosario reúne en orden alfabético los términos técnicos más usados a lo largo del libro en hidrología con aprendizaje profundo, predicción meteorológica y `downscaling` probabilístico. Se mantiene el nombre estándar en inglés (o su sigla aceptada en la literatura) seguido de una definición breve y práctica en español.

## A

**afCRPS (Almost-Fair Continuous Ranked Probability Score)**
Variante del `CRPS` propuesta en AIFS-CRPS (Lang et al., 2024) que combina el `Fair CRPS` con un peso `alpha` (típicamente `0.95`) y el `CRPS` empírico con peso `1 - alpha`. Reduce el sesgo por tamaño pequeño del ensamble sin perder estabilidad numérica en entrenamiento con GPU cuando `M` es pequeño (por ejemplo, `M = 2` a `8` miembros).

**Autoregressive rollout (Desenrollado autorregresivo)**
Procedimiento de predicción paso a paso en el que la salida predicha en el instante `t` se vuelve a alimentar como entrada para predecir `t + 1`. Permite generar horizontes largos, pero acumula errores con rapidez si el modelo no se entrena para tolerar sus propias desviaciones.

## B

**Backpropagation (Retropropagación)**
Algoritmo que aplica la regla de la cadena para calcular el gradiente de la función de pérdida respecto a cada peso de una red neuronal. En redes recurrentes como las LSTM se extiende en el tiempo (*Backpropagation Through Time*, BPTT) a lo largo de la ventana de entrada.

**Batch (Lote)**
Subconjunto de ejemplos (`batch_size`) que se procesa en paralelo en una sola pasada hacia adelante y hacia atrás durante el entrenamiento. Un lote más grande aprovecha mejor la GPU y produce gradientes con menor varianza, pero consume más memoria VRAM.

**Bilinear upsampling (Sobremuestreo bilineal)**
Operación del decodificador de una U-Net que amplía la resolución espacial de un mapa de características mediante interpolación bilineal seguida de una convolución estándar. Se prefiere frente a la convolución transpuesta con *stride* porque evita los artefactos en tablero de ajedrez (`checkerboard artifacts`).

**Brier Score**
Regla de puntuación propia (`proper scoring rule`) que mide el error cuadrático medio entre la probabilidad predicha de un evento binario (por ejemplo, superar un umbral de caudal de inundación) y la ocurrencia observada (`0` o `1`). Un valor de `0` indica predicción perfecta.

## C

**Cell state (Estado de celda, `c_t`)**
Vector de memoria interna de una LSTM que transporta información a lo largo de muchos pasos temporales con actualizaciones aditivas reguladas por las compuertas de olvido y entrada. En hidrología suele aprender a representar almacenamientos físicos lentos como la humedad del suelo o el manto nivoso.

**Checkerboard artifacts (Artefactos en tablero de ajedrez)**
Patrones periódicos de alta frecuencia en forma de cuadrícula que aparecen en imágenes generadas cuando se usan convoluciones transpuestas cuyos tamaños de filtro no son divisibles por el *stride*. En mapas de lluvia o temperatura distorsionan el espectro espacial y se eliminan usando `bilinear upsampling` seguido de convolución.

**Conservative regridding (Regrillado conservativo)**
Método de remapeo entre grillas espaciales o de una grilla hacia polígonos de cuenca ponderando cada celda por la fracción exacta de área intersectada. Garantiza que el volumen total de precipitación (masa de agua) se conserve antes y después del cambio de resolución.

**Cross-timescale consistency (Consistencia entre escalas temporales)**
Término de regularización usado en arquitecturas multi-escala como `MTS-LSTM` (`E7c`) que penaliza la diferencia entre la predicción diaria directa y el promedio de las 24 predicciones horarias correspondientes. Asegura coherencia física del balance hídrico entre ambas frecuencias.

**CRPS (Continuous Ranked Probability Score)**
Métrica probabilística y función de pérdida que mide la distancia integrada entre la función de distribución acumulada (CDF) predicha por un ensamble y la observación escalar real. Tiene las mismas unidades físicas que la variable predicha (por ejemplo, `mm/h`) y se reduce al error absoluto medio (`MAE`) cuando el ensamble tiene un solo miembro.

## D

**Data leakage (Fuga de datos)**
Contaminación involuntaria del proceso de entrenamiento o escalado con información perteneciente a los conjuntos de validación o prueba. En hidrología ocurre, por ejemplo, si la media `mu`, la desviación estándar `sigma` o la variabilidad del caudal `s_b` se calculan usando todo el periodo histórico en lugar de limitarse estrictamente al split `train`.

**Double penalty (Doble penalización)**
Efecto típico de métricas píxel a píxel como `MSE` o `MAE` sobre campos de lluvia convectiva de alta resolución: si un modelo predice una tormenta con la intensidad correcta pero desplazada 15 km, se le castiga dos veces (como falso positivo donde la predijo y como falso negativo donde ocurrió realmente). Fomenta pronósticos artificialmente suaves y borrosos.

**Downscaling (Reducción de escala)**
Proceso de traducir campos meteorológicos o climáticos desde una resolución espacial o temporal gruesa (como `ERA5` o `AIFS` a `28 km` y `6 h`) hacia una resolución fina (como `4–5 km` y `1 h`). Puede ser estadístico, dinámico o basado en modelos generativos de aprendizaje profundo.

**Dropout**
Técnica de regularización que apaga de forma aleatoria una fracción `p` de las neuronas durante el entrenamiento (por ejemplo, `p = 0.4` sobre el estado oculto final de la LSTM). Reduce el sobreajuste y obliga a la red a distribuir su representación en múltiples unidades.

## E

**EA-LSTM (Entity-Aware LSTM)**
Arquitectura propuesta por Kratzert et al. (2019) que separa el rol de los atributos estáticos de la cuenca y las series meteorológicas dinámicas. Los atributos estáticos calculan una sola vez la compuerta de entrada `i` por cuenca, lo que permite analizar agrupamientos físicos de comportamientos hidrológicos sin perder precisión predictiva.

**Early stopping (Parada temprana)**
Criterio que detiene el entrenamiento cuando la pérdida sobre el conjunto de validación deja de mejorar durante un número definido de épocas (`patience`). Previene el sobreajuste y ahorra tiempo de GPU.

**End-to-end (De extremo a extremo)**
Esquema de entrenamiento conjunto en el que varios módulos acoplados (por ejemplo, un downscaler de precipitación y un modelo hidrológico) optimizan sus pesos simultáneamente mediante gradientes que atraviesan toda la cadena desde la pérdida final hasta la entrada inicial.

**Energy Score**
Generalización multivariada del `CRPS` que evalúa un ensamble de vectores o campos completos (como trayectorias temporales o mapas 2D) mediante distancias euclidianas entre los miembros y la observación. Penaliza tanto los errores marginales en cada punto como las correlaciones espaciales o temporales mal representadas.

**Epoch (Época)**
Una pasada completa de entrenamiento sobre todos los ejemplos del conjunto `train`. En series temporales horarias con muchas cuencas, una sola época puede contener cientos de miles o millones de ventanas de entrenamiento.

## F

**Fair CRPS (`fCRPS`)**
Estimador insesgado del `CRPS` poblacional para un ensamble finito de `M` miembros, obtenido dividiendo el término de dispersión por pares entre `2 M (M - 1)` en lugar de `2 M^2`. Permite comparar de manera justa ensambles de distinto tamaño.

**FHV (High-Flow Volume bias)**
Métrica diagnóstica hidrológica que calcula el sesgo porcentual acumulado sobre el 2% superior de los caudales observados. Valores negativos indican que el modelo subestima los volúmenes de crecida y los picos extremos.

**FiLM (Feature-wise Linear Modulation)**
Capa de condicionamiento que usa un vector de contexto (como atributos estáticos, `lead time` o ruido latente) para predecir coeficientes de escala `gamma` y desplazamiento `beta` aplicados canal por canal sobre un mapa de características: `gamma * x + beta`. Permite inyectar información externa en una U-Net con pocos parámetros.

**Fine-tuning (Ajuste fino)**
Segunda fase de entrenamiento en la que un modelo ya pre-entrenado (por ejemplo, sobre datos históricos de radar o reanálisis) continúa ajustando sus pesos con una tasa de aprendizaje baja sobre un dominio objetivo nuevo (como pronósticos operativos reales de `IFS` o `AIFS`).

**FLV (Low-Flow Volume bias)**
Métrica hidrológica que cuantifica el sesgo acumulado en el 30% inferior de los caudales observados, usando habitualmente una transformación logarítmica. Evalúa la fidelidad del modelo en periodos de estiaje y flujo base.

**FSS (Fractions Skill Score)**
Métrica espacial basada en vecindarios que compara la fracción de píxeles que superan un umbral de lluvia dentro de ventanas de tamaño `n x n` entre el pronóstico y el radar observado. Evita el problema de la doble penalización y muestra a partir de qué escala espacial el pronóstico tiene habilidad real.

## G

**Gradient clipping (Recorte de gradientes)**
Restricción aplicada antes del paso del optimizador que escala el vector de gradientes si su norma supera un umbral máximo (`max_norm = 1.0`). Resulta indispensable para estabilizar el entrenamiento de redes recurrentes sobre secuencias largas y evitar explosiones de gradiente.

**GroupNorm (Normalización por grupos)**
Capa de normalización que divide los canales de un tensor en grupos y normaliza cada grupo por ejemplo individual, sin depender del `batch_size`. Es mucho más estable que `BatchNorm` en modelos de `downscaling` 2D/3D donde el tamaño de lote en GPU suele ser pequeño (`B = 2` a `8`).

## H

**Hann window (Ventana de Hann)**
Función de ponderación suave en forma de campana cosenoidal que vale `1` en el centro y cae a `0` en los bordes. Se usa al inferir campos espaciales grandes por mosaicos solapados (*tiling*) para mezclar bordes vecinos sin dejar costuras visibles.

**Hidden state (Estado oculto, `h_t`)**
Vector de salida paso a paso de una celda LSTM que resume la información activa relevante para la predicción inmediata. Al final de la secuencia (`h_L`), una capa lineal proyecta este vector hacia el caudal predicho.

**Hindcast (Pronóstico retrospectivo)**
Ejecución de un modelo de pronóstico meteorológico o hidrológico sobre fechas pasadas usando solo la información que habría estado disponible en aquel instante. Sirve para verificar el desempeño real y entrenar modelos de posprocesamiento o `fine-tuning`.

**HourGlass**
Arquitectura probabilística de `downscaling` temporal y espaciotemporal (Ingstad et al., 2026) diseñada para transformar pronósticos de paso grueso (como `6 h`) en trayectorias horarias coherentes mediante bloques 3D/espaciotemporales y entrenamiento con `CRPS`.

## K

**KGE / KGE' (Kling-Gupta Efficiency)**
Métrica hidrológica que combina en una sola puntuación la correlación lineal `r`, la razón de variabilidad (`alpha` en KGE clásica, o razón de coeficientes de variación `gamma` en la versión modificada KGE') y el sesgo de la media `beta`. Su valor óptimo es `1.0` y permite diagnosticar por separado errores de sincronización, amplitud y volumen.

## L

**Large-sample hydrology (Hidrología de grandes muestras)**
Enfoque científico que estudia cientos o miles de cuencas de manera conjunta (como `CAMELS-US`, `Caravan` o `CAMELS-DE-1h`) en lugar de calibrar modelos en una sola cuenca. Permite descubrir leyes regionales transferibles y aprovechar la capacidad de generalización del aprendizaje profundo.

**Lead time (Horizonte de pronóstico, `tau`)**
Tiempo transcurrido desde la hora de inicialización de un pronóstico meteorológico hasta el instante futuro que se predice (por ejemplo, `+24 h`, `+72 h` o `+144 h`). En general, la incertidumbre atmosférica crece y la precisión determinista disminuye conforme aumenta `tau`.

**Log1p (`log(1 + x / s)`)**
Transformación no lineal usada en precipitación para comprimir la cola derecha extrema manteniendo el cero exacto (`log1p(0) = 0`). Evita que unos pocos aguaceros aislados dominen por completo los gradientes durante el entrenamiento del downscaler.

## M

**Masked loss (Pérdida enmascarada)**
Cálculo de la función de pérdida que ignora los pasos temporales o píxeles sin dato válido (como caudales `NaN` o zonas fuera del alcance del radar `RADOLAN`). Nunca debe sustituirse un dato faltante de target por cero, pues introduciría sesgos físicos severos.

**Message passing (Paso de mensajes)**
Operación central de las Graph Neural Networks (GNNs) mediante la cual cada nodo envía información transformada a sus vecinos a través de las aristas del grafo y agrega los mensajes recibidos para actualizar su estado. En hidrología modela de forma explícita la propagación de ondas de crecida desde subcuencas aguas arriba hacia estaciones aguas abajo.

**MF-LSTM (Multi-Frequency LSTM)**
Arquitectura de una sola celda LSTM propuesta por Acuña Espinoza et al. (2025) que comprime un año de historia en una secuencia corta de frecuencias mixtas (por ejemplo, 24 pasos semanales, 193 diarios y 96 horarios en `313` pasos totales), usando una capa de proyección lineal distinta por frecuencia.

**Mode collapse (Colapso de modos)**
Fallo de un modelo generativo probabilístico en el que todos los miembros `M` del ensamble producen casi la misma predicción, ignorando el ruido latente de entrada. Produce un `Spread-Skill Ratio` muy bajo y se corrige usando pérdidas propias como `afCRPS` y ruido multiescala inyectado en el decodificador.

**MTS-LSTM (Multi-Timescale LSTM)**
Arquitectura propuesta por Gauch et al. (2021) que procesa primero la historia larga a paso diario con una rama `lstm_daily`, transfiere los estados `(h, c)` mediante capas lineales a una rama `lstm_hourly` y ejecuta esta última sobre las horas recientes (por ejemplo, 336 horas).

## N

**NSE / NSE\* (Nash-Sutcliffe Efficiency y pérdida NSE\*)**
`NSE` mide el ajuste cuadrático del caudal simulado frente a la varianza del caudal observado (`1.0` es perfecto; `0.0` equivale a predecir siempre la media). La función de pérdida `NSE*` (Kratzert et al., 2019) normaliza el error cuadrático de cada ejemplo por `(s_b + eps)^2`, evitando que las cuencas más caudalosas dominen los gradientes del entrenamiento regional.

## O

**OneCycleLR**
Planificador de tasa de aprendizaje que sube progresivamente el `learning rate` desde un valor inicial bajo hasta un pico máximo durante el primer tramo del entrenamiento y luego desciende de forma suave (habitualmente cosenoidal) hasta casi cero. Acelera la convergencia en arquitecturas U-Net y ResNet.

## P

**Proper scoring rule (Regla de puntuación propia)**
Función de evaluación probabilística cuyo valor esperado óptimo solo se alcanza cuando la distribución predicha coincide exactamente con la verdadera distribución condicional de los datos. El `CRPS`, el `Brier Score` y el `Energy Score` son reglas propias; la varianza o el error cuadrático por sí solos no lo son.

**PUB (Prediction in Ungauged Basins)**
Predicción de caudal en cuencas donde no existen observaciones históricas de aforo para entrenar ni calibrar el modelo. Se evalúa mediante particiones espaciales estrictas (como el split `40 train / 10 unseen test` en `E7a–E7c`).

## R

**RAPSD (Radially Averaged Power Spectral Density)**
Densidad espectral de potencia promediada radialmente en el espacio de frecuencias 2D (transformada de Fourier). Sirve para comprobar si un campo generado por `downscaling` reproduce la energía real en escalas pequeñas (tormentas de `5–20 km`) en lugar de salir excesivamente suavizado.

**Receptive field (Campo receptivo)**
Región espacial o temporal de la entrada que influye en el cálculo de una salida concreta de la red. En `downscaling` 2D/3D, un campo receptivo amplio permite que la red vea la orografía circundante y el desplazamiento de frentes meteorológicos.

**Residual connection (Conexión residual)**
Atajo aditivo `y = x + F(x)` que permite a un bloque convolucional o de atención aprender solo la corrección sobre la identidad. Facilita el flujo de gradientes en redes profundas y mejora la estabilidad del entrenamiento.

## S

**Skip connections (Conexiones de salto)**
Enlaces directos en una arquitectura U-Net que copian los mapas de características de alta resolución del codificador hacia el nivel correspondiente del decodificador. Preservan detalles finos como costas, crestas montañosas y bordes de tormenta que se pierden durante el submuestreo.

**Spread-Skill Ratio (SSR)**
Cociente entre la dispersión media del ensamble (raíz del promedio de la varianza entre miembros) y el `RMSE` de la media del ensamble frente a la observación. En un ensamble bien calibrado, el SSR se acerca a `1.0`.

## T

**Temporal bridging (Puenteo temporal)**
Formulación en la que un modelo de `downscaling` temporal recibe los estados gruesos en los extremos de un intervalo (por ejemplo, `t = 0 h` y `t = 6 h`) y sintetiza las horas intermedias (`+1 h` a `+5 h`) de forma consistente con ambos extremos.

**TimeMix (Mezcla temporal)**
Bloque ligero de convolución o atención a lo largo del eje temporal `T` intercalado dentro de una U-Net espacial (`TrajectoryUNet`). Permite acoplar horas consecutivas de una trayectoria de lluvia con mucho menor costo de memoria que una convolución 3D completa en todos los niveles.

## Z

**Zero-init (Inicialización en cero)**
Técnica que inicializa en cero los pesos de la última capa de un bloque residual o de una rama nueva (como `TimeMix` o `FiLM`) al hacer transferencia de aprendizaje desde un modelo previo. Garantiza que, al inicio del entrenamiento, el bloque se comporte exactamente como la función identidad sin destruir las representaciones ya aprendidas.

**Z-score (Estandarización)**
Transformación lineal `x_norm = (x - mu) / sigma` que centra cada variable de entrada en media cero y desviación estándar uno. En aprendizaje profundo hidrológico se calcula exclusivamente sobre el periodo `train` y los estadísticos se guardan en disco (`scaler_stats.json`) para aplicarlos sin cambios a `val` y `test`.
