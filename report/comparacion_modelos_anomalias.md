# Comparación final de detección de anomalías

Se evaluaron los scores por imagen de los 1,177 ejemplos de test de MVTec (328 `good`, 849 defectuosos). A y B usan distancia de Mahalanobis sobre los embeddings de sus mejores checkpoints, C usa como score principal el error MSE de reconstrucción. También se reporta la distancia euclidiana al centro normal del embedding de C como alternativa. Los scores se generaron previamente y el conjunto de test no se usó para ajustar modelos, estimar referencias ni seleccionar umbrales.

| Método | Score | AUROC global | AUROC macro por clase | Average precision |
|---|---|---:|---:|---:|
| A (`xywqbqqd`) | Mahalanobis | 0.591 | 0.686 | 0.788 |
| **B (`ptb23et6`)** | **Mahalanobis** | **0.633** | **0.760** | **0.813** |
| C (`5hoj5rpf`) | MSE de reconstrucción | 0.468 | 0.479 | 0.696 |
| C (`5hoj5rpf`) | Distancia euclidiana | 0.577 | 0.529 | 0.781 |

## Comparación por clase

| Clase | A | B | C — MSE | C — euclidiana |
|---|---:|---:|---:|---:|
| bottle | 0.843 | 0.891 | 0.349 | 0.756 |
| cable | 0.778 | 0.782 | 0.525 | 0.541 |
| capsule | 0.743 | 0.760 | 0.202 | 0.532 |
| carpet | 0.335 | 0.439 | 0.320 | 0.447 |
| hazelnut | 0.555 | 0.762 | 0.782 | 0.656 |
| leather | 0.342 | 0.499 | 0.285 | 0.499 |
| metal_nut | 0.768 | 0.817 | 0.620 | 0.393 |
| pill | 0.791 | 0.845 | 0.534 | 0.301 |
| transistor | 0.763 | 0.821 | 0.400 | 0.495 |
| wood | 0.942 | 0.987 | 0.774 | 0.666 |

## Selección y limitaciones

Se elige **B (`ptb23et6`)** como el mejor detector entre los métodos evaluados: obtuvo el mayor AUROC global (0.633) y el mayor promedio macro por clase (0.760). Su AUROC por clase supera al de A en las diez categorías, aunque en `carpet` ambos resultados están por debajo de azar. C con MSE queda por debajo de azar global (AUROC 0.468), mientras que la distancia euclidiana mejora a 0.577, pero no supera a B. Esto sugiere que las representaciones discriminativas A/B, en particular las de B, separan mejor las anomalías del conjunto evaluado que el criterio de reconstrucción actual.

Las curvas ROC y las tablas agregadas y por clase se registraron en W&B desde `notebooks/05_comparacion_final.ipynb`. Fuente de scores: artifact `test-embeddings-and-anomaly-scores:v0`.
