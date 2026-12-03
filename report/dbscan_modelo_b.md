# DBSCAN sobre embeddings del modelo B

Se aplicó DBSCAN a los 1,177 embeddings de test de la mejor corrida del modelo B (`ptb23et6`), con 128 dimensiones. Antes de reducirlos, se estandarizaron los embeddings. Se compararon dos representaciones: las dos primeras componentes de un PCA de 10 dimensiones y la proyección t-SNE 2D calculada sobre esas 10 componentes. Las dos primeras componentes PCA explican el 34.6 % de la varianza estandarizada.

## Selección y evaluación

Se buscó `eps` con cuantiles 0.80, 0.90, 0.95 y 0.98 de la curva k-distance para `min_samples` 5 y 10. La selección final se fijó, antes de consultar las etiquetas, en `min_samples=10` y cuantil 0.90 para cada espacio. Se define como predicción de anomalía que DBSCAN clasifique el punto como ruido (`label = -1`).

| Espacio | `eps` (q90) | Clusters | Ruido | Tasa de ruido | TN | FP | FN | TP | Precisión | Recall | F1 | Balanced accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PCA-2D | 0.242030 | 10 | 63 | 5.35 % | 322 | 6 | 792 | 57 | 0.905 | 0.067 | 0.125 | 0.524 |
| t-SNE-2D | 1.951166 | 17 | 9 | 0.76 % | 328 | 0 | 840 | 9 | 1.000 | 0.011 | 0.021 | 0.505 |

El conjunto tiene 328 imágenes normales y 849 defectuosas. Aunque el ruido de PCA muestra una precisión de 0.905, solo recupera 57 de los 849 defectos. t-SNE marca apenas 9 muestras como ruido, todas anomalías, y deja sin detectar 840. Por tanto, en esta configuración DBSCAN no es un detector de anomalías competitivo; la señal de ruido es muy conservadora y pierde la mayoría de los defectos.
