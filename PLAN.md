# Proyecto II — Detección de Anomalías Industriales (Destilado + Autoencoders)

**Entrega:** jueves 3 de diciembre de 2026 ·

**Equipo:** Jenny A, B, Isaac C

## Reparto de responsabilidades

| Persona | Dueño de | Rúbrica principal |
| --- | --- | --- |
| **A** | Base del proyecto: entorno, dataset, Hydra, W&B, DataModule, utilidades, `train.py`, exploración + backbone ResNet (conv1–conv3_x) + **Modelo A (scratch)** | CNN (15), Diseño experimental (15) |
| **B** | Teacher ResNet-18 + **Modelo B (destilado)** + detector Mahalanobis + umbrales + informe (marco teórico, experimentos, conclusiones) | CNN (15), Evaluación con embeddings (10) |
| **C** | **Modelo C (U-Net AE)** + extracción de embeddings/scores de A, B, C + comparación final de modelos + DBSCAN / PCA / t-SNE + empaquetado | Autoencoder (10), Comparación mejores modelos (10), DBSCAN (10) |

Rebalanceo (26 nov): A tomó las tareas 2, 3, 5, 6 y 8 → B recibe 22, 31 y 34; C recibe 25, 28 y 37. La tarea 9 (prueba de humo) se eliminó. Quedan A 12, B 13, C 13 tareas.

Cada persona entrena **≥ 3 combinaciones de hiperparámetros** de su modelo (rúbrica: diseño experimental, 15) y redacta las secciones del informe de su parte (rúbrica: informe, 20).

## Reglas clave (no olvidar)

- Entrenar **solo con imágenes** `good` (sin defectos). Las anomalías solo aparecen en test.
- Clasificador A/B: clasifica entre las **10 clases** de MVTec usando únicamente imágenes `good`.
- Todo LightningModule redefine `training_step`, `validation_step`, `test_step`, `configure_optimizers`.
- Todo entrenamiento usa `EarlyStopping` y se registra en W&B.
- **Nada de runs locales:** métricas, config, checkpoints (artifact `model-<run_id>:best`) y **todos los gráficos significativos** van a W&B (`log_figure`, `log_table`, `init_run`, `load_model` en `src/utils/wandb_utils.py`). La API key va en `.env` (ver `.env.example`, nunca se sube a git).
- La ejecución del entrenamiento va en **Jupyter Notebook**; el código auxiliar en `src/`.
- Cada modelo expone un método para obtener el **embedding** (salida conv / bottleneck).

## Plan de trabajo (orden cronológico)

### Fase 1 — Base del proyecto (21–23 nov)

| \# | Fecha | Quién | Tarea | Con qué | Para qué | ✅ |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 21 nov | A | Crear `requirements.txt` y entorno virtual común | Python 3.11, PyTorch, Lightning, Hydra, wandb, scikit-learn | Que los 3 trabajen con las mismas versiones | ✅ |
| 2 | 21 nov | A | Descargar MVTec AD y elegir las 10 clases (mezcla de objetos y texturas) | MVTec AD, `src/data/prepare_mvtec.py` → `data/processed/mvtec_224/` | Tener un dataset común y fijo para todo el proyecto | ✅ |
| 3 | 21 nov | A | Crear proyecto W&B compartido y `conf/logger/wandb.yaml` | wandb, Hydra | Registrar todos los experimentos en un solo lugar | ✅ |
| 4 | 22 nov | A | Crear `conf/config.yaml` (defaults list) y `conf/trainer/default.yaml` (épocas, batch, lr, seed, early stopping) | Hydra | Separar hiperparámetros de modelo, entrenamiento y logging | ✅ |
| 5 | 22 nov | A | Implementar `MVTecDataModule` (train/val solo `good`, test con `good` + defectos y etiqueta `is_anomaly`) | `LightningDataModule`, torchvision (224×224, normalización ImageNet) | Carga de datos reproducible y sin fuga de anomalías al entrenamiento | ✅ |
| 6 | 22 nov | A | Utilidades: callbacks (`EarlyStopping`, `ModelCheckpoint`), `set_seed`, `extract_embeddings()` | Lightning callbacks, `src/utils/` | Reutilizar lo mismo en los 3 modelos | ✅ |
| 7 | 23 nov | A | Script `src/train.py` que instancia datamodule, modelo, trainer y logger desde la config | Hydra `instantiate`, Lightning `Trainer` | Lanzar cualquier experimento desde el notebook con overrides (`run()`, `sweep()`) | ✅ |
| 8 | 23 nov | A | Notebook `00_exploracion.ipynb`: conteo por clase, ejemplos `good` vs defecto, tamaño de defectos, aumentos | matplotlib, pandas → `report/figures/` | Conocer el dataset y obtener figuras para el informe | ✅ |

### Fase 2 — Modelos y entrenamientos (24–27 nov)

| \# | Fecha | Quién | Tarea | Con qué | Para qué | ✔ |
| --- | --- | --- | --- | --- | --- | --- |
| 10 | 24 nov | A | Backbone `ResNetStem` (conv1, conv2_x, conv3_x) + cabeza FC + método `get_embedding()` | `nn.Module`, BasicBlock (Fig. 1) | Arquitectura base compartida por Modelos A y B (`src/models/resnet_stem.py`) | ✅ |
| 11 | 24 nov | B | Investigar destilado teacher–student y definir la pérdida (KL con temperatura *T*, peso α, opcional feature matching) | Hinton et al. 2015, documentación | Aplicar correctamente el destilado y justificarlo en el informe | ✅ |
| 12 | 24 nov | C | Diseñar autoencoder U-Net (encoder, bottleneck = embedding *z*, decoder con skips) + `conf/model/unet_ae.yaml` | PyTorch | Reconstruir imágenes y obtener embedding (Modelo C) | ✅ |
| 13 | 25 nov | A | `ScratchClassifier` (LightningModule) + `conf/model/cnn_scratch.yaml` | Lightning, CrossEntropy, Adam/SGD | Modelo A entrenado desde pesos aleatorios (1.er run: W&B `go5fasnp`, test/acc 1.0) | ✅ |
| 14 | 25 nov | B | Ajustar teacher ResNet-18 preentrenado a las 10 clases + `conf/model/teacher_resnet18.yaml` | `torchvision.models.resnet18(weights=IMAGENET1K_V1)` | Tener un teacher que conozca las 10 clases | ✅ |
| 15 | 25 nov | C | `UNetAutoencoder` (LightningModule) con pérdida MSE/SSIM y log de reconstrucciones | Lightning, W&B images | Entrenar el Modelo C desde cero y ver su calidad | ✅ |
| 16 | 26 nov | A | Entrenar Modelo A con ≥ 3 combinaciones (lr, batch, weight decay) | Hydra multirun (`-m`), W&B | Cumplir diseño experimental y no quedarse con la 1.ª combinación (4 runs, tag `task16`; comparación en W&B) | ✅ |
| 17 | 26 nov | B | `DistilledStudent` (LightningModule) con la pérdida de destilado + `conf/model/cnn_distill.yaml` | Lightning, teacher congelado | Modelo B = student con la misma arquitectura que A | ✅ |
| 18 | 26 nov | C | Entrenar Modelo C con ≥ 3 combinaciones (dimensión de *z*, lr, profundidad) | Hydra multirun, W&B | Elegir el mejor autoencoder | ✅ |
| 19 | 27 nov | A | Analizar curvas train/val del Modelo A, overfitting y elegir mejor checkpoint | W&B (curvas + artifact `model-<run_id>:best`) | Sección de modelos base del informe (`03_analisis_modelo_A.ipynb`; mejor: `model-5kwo0wyu:best`, lr 3e-4) | ✅ |
| 20 | 27 nov | B | Entrenar Modelo B con ≥ 3 combinaciones (*T*, α, lr) | Hydra multirun, W&B | Elegir el mejor modelo destilado (6 runs; mejor: W&B `model-ptb23et6:best`, T=2, α=0.5, lr=1e-3, elegido por AUROC medio por clase; comparación en el run `evaluacion_A_vs_B`, `4hx1kh2h`) | ✅ |
| 21 | 27 nov | C | Analizar curvas y reconstrucciones del Modelo C, elegir mejor checkpoint | W&B, matplotlib | Sección de reconstrucción del informe | ✅ |

### Fase 3 — Detección de anomalías y DBSCAN (28–30 nov)

| \# | Fecha | Quién | Tarea | Con qué | Para qué | ✔ |
| --- | --- | --- | --- | --- | --- | --- |
| 22 | 28 nov | B | `src/anomaly/mahalanobis.py`: μ, Σ (con regularización/Ledoit-Wolf), distancia y umbral por percentil sobre val `good` | NumPy, scikit-learn `LedoitWolf` | Detector de anomalías basado en embeddings | ✅ |
| 23 | 28 nov | B | Comparar A vs B: accuracy, nº parámetros, tiempo de inferencia, teacher vs student | `torchinfo`, `time`, W&B | Validar la hipótesis del destilado (eficiencia vs desempeño) (notebooks/06_evaluacion_A_vs_B.ipynb; run `evaluacion_A_vs_B`) | ✅ |
| 24 | 28 nov | C | `src/anomaly/reconstruction.py`: score por error de reconstrucción y distancia euclidiana | PyTorch, NumPy | Estrategia alternativa de detección para el Modelo C | ✅ |
| 25 | 29 nov | C | Notebook `04_anomalias.ipynb`: extraer embeddings de los mejores A, B, C y calcular scores en test | `load_model()` desde W&B, `extract_embeddings()`, `log_figure()` | Tener los scores de los 3 modelos en un mismo formato | ✅ |
| 26 | 29 nov | B | Estudio de umbral (percentiles 90/95/99) y métricas AUROC, F1, precisión, recall, matriz de confusión por clase | scikit-learn metrics | Definir cómo se clasifica anomalía vs normal (notebooks/06_evaluacion_A_vs_B.ipynb; run `evaluacion_A_vs_B`) | ✅ |
| 27 | 29 nov | C | Script `src/clustering/dbscan.py`: PCA y t-SNE + búsqueda de `eps` / `min_samples` (k-distance plot) | scikit-learn `PCA`, `TSNE`, `DBSCAN` | Preparar el análisis de outliers no supervisado | ✅ |
| 28 | 30 nov | C | Tabla comparativa final de detección + curvas ROC de A, B y C; elegir el mejor modelo | matplotlib, pandas | Comparación de mejores modelos (rúbrica) | ✅ |
| 29 | 30 nov | B | Generar figuras/tablas finales de eficiencia y desempeño para el informe | matplotlib → W&B (`log_figure`, `log_table`) | Material visual listo para el informe (notebooks/06_evaluacion_A_vs_B.ipynb; run `evaluacion_A_vs_B`) | ✅ |
| 30 | 30 nov | C | Aplicar DBSCAN a los embeddings de test del mejor modelo; comparar ruido vs etiquetas reales (PCA vs t-SNE) | Notebook `05_dbscan.ipynb` | Análisis visual y cuantitativo de outliers (run W&B `pvnh1sx7`; artifact `dbscan-test-model-b`) | ✅ |

### Fase 4 — Informe y entrega (1–3 dic)

| \# | Fecha | Quién | Tarea | Con qué | Para qué | ✔ |
| --- | --- | --- | --- | --- | --- | --- |
| 31 | 1 dic | B | Informe: introducción, marco teórico (ResNet, destilado, Mahalanobis) y metodología de Modelos A/B | LaTeX (formato IEEE) | Calidad de informe científico | \[ \] |
| 32 | 1 dic | B | Informe: diseño experimental, hiperparámetros probados y resultados A vs B | LaTeX, tablas de W&B | Documentar experimentos y la hipótesis | \[ \] |
| 33 | 1 dic | C | Informe: autoencoder U-Net, reconstrucciones y análisis DBSCAN/PCA/t-SNE | LaTeX, figuras | Documentar Modelo C y clustering | \[ \] |
| 34 | 2 dic | B | Discusión y conclusiones (¿se cumple la hipótesis del destilado?) | Resultados de fases 2–3 | Cerrar el informe con conclusiones sólidas | \[ \] |
| 35 | 2 dic | B | Ejecutar todos los notebooks de inicio a fin con outputs visibles | Jupyter "Restart & Run All" | El informe se verifica contra los notebooks | \[ \] |
| 36 | 2 dic | C | Revisión cruzada del informe: referencias, numeración de figuras/tablas, ortografía | LaTeX, BibTeX | Evitar que el trabajo se considere incompleto | \[ \] |
| 37 | 3 dic | C | Empaquetar el entregable (conf/, src/, notebooks/, informe PDF) | zip | Entregar todos los archivos usados | \[ \] |
| 38 | 3 dic | B | Verificar cada punto de la rúbrica contra el entregable | Tabla I de la rúbrica | No perder puntos por omisiones | \[ \] |
| 39 | 3 dic | C | Probar reproducibilidad desde una copia limpia (instalar + `fast_dev_run`) | `requirements.txt`, Hydra | Garantizar que el proyecto corre fuera de nuestras máquinas | \[ \] |

## Estructura del proyecto

```
Proyecto02_Anomalias/
├── PLAN.md
├── conf/                # Hydra
│   ├── config.yaml
│   ├── model/           # cnn_scratch.yaml, cnn_distill.yaml, teacher_resnet18.yaml, unet_ae.yaml
│   ├── trainer/         # default.yaml
│   └── logger/          # wandb.yaml
├── data/
│   ├── raw/             # MVTec AD (no subir al repo)
│   └── processed/
├── src/
│   ├── data/            # MVTecDataModule
│   ├── models/          # ResNetStem, ScratchClassifier, DistilledStudent, UNetAutoencoder
│   ├── anomaly/         # mahalanobis.py, reconstruction.py
│   ├── clustering/      # dbscan.py (PCA, t-SNE)
│   ├── train.py         # run() / sweep(): entrena y registra todo en W&B (sin runs locales)
│   └── utils/           # callbacks, seeds, extract_embeddings, wandb_utils (figuras, tablas, modelos)
├── notebooks/           # 00_exploracion … 05_dbscan (entrenamientos se ejecutan aquí)
├── .env                 # WANDB_API_KEY (no se sube a git; copiar de .env.example)
└── report/
    └── figures/
```