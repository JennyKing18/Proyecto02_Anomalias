# Modelo C: curvas de entrenamiento y reconstrucciones

Se compararon tres configuraciones del autoencoder U-Net, entrenadas únicamente con imágenes normales (`train/good`). La selección se hizo por el mínimo error MSE.

| `z_dim` | Profundidad | Tasa de aprendizaje | Épocas | Mejor época* | Mejor MSE de validación | Run |
|---:|---:|---:|---:|---:|---:|---|
| 64 | 3 | 0.0010 | 34 | 27 | **0.003345** | [5hoj5rpf](https://forge.coreweave.com/wandb/kpiedra262-instituto-tecnol-gico-de-costa-rica/Autoencoder_Anomalias_P2/runs/5hoj5rpf) |
| 128 | 4 | 0.0003 | 24 | 17 | 0.007459 | [f5dmknyb](https://forge.coreweave.com/wandb/kpiedra262-instituto-tecnol-gico-de-costa-rica/Autoencoder_Anomalias_P2/runs/f5dmknyb) |
| 256 | 5 | 0.0001 | 33 | 26 | 0.011333 | [s9vuiok5](https://forge.coreweave.com/wandb/kpiedra262-instituto-tecnol-gico-de-costa-rica/Autoencoder_Anomalias_P2/runs/s9vuiok5) |

## Curvas y generalización
La pérdida de validación final quedó aproximadamente 49 %, 60 % y 42 % por encima del mínimo en las configuraciones de `z_dim` 64, 128 y 256, respectivamente. Por ello, se debe conservar el checkpoint del mínimo de validación, no los pesos de la última época.

## Reconstrucciones
En los cuatro ejemplos de validación mostrados por corrida, la configuración `z_dim=64`, profundidad 3, conserva mejor la estructura global. La configuración `z_dim=128`, profundidad 4, muestra distorsiones en los bordes de la imagen y `z_dim=256`, profundidad 5, presenta desviaciones de color y residuos más notorios en la región central.

## Selección
Se selecciona `z_dim=64`, profundidad 3 y tasa de aprendizaje `0.001`, cuyo mínimo de validación es `0.003345`. Las curvas y la galería comparativa de los mejores epochs se registraron en el [run de análisis W&B](https://forge.coreweave.com/wandb/kpiedra262-instituto-tecnol-gico-de-costa-rica/Autoencoder_Anomalias_P2/runs/toakmaf5).
