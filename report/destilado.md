Destilado teacher–student (Modelo B)

Teacher: ResNet-18 preentrenado en ImageNet y ajustado a las 10 clases; congelado y en modo eval durante el destilado.
Student: StemClassifier (conv1–conv3_x + FC), la misma arquitectura que el Modelo A.

Pérdida:
L = (1 - α) · CE(z_s, y) + α · T² · KL(softmax(z_t / T) || softmax(z_s / T)) + β · MSE(f_s, f_t)

- z_s, z_t: logits del student y del teacher.
- y: clase real. CE usa los mismos pesos por clase que el Modelo A.
- f_s: conv3_x del student; f_t: layer2 del teacher (ambos 128×28×28).
- Valores iniciales: T = 4, α = 0.7, β = 1.0.

Justificación:
- La temperatura suaviza la salida del teacher y expone la similitud relativa entre clases; T² mantiene comparable la magnitud de los gradientes (Hinton et al., 2015).
- La clasificación entre 10 clases es sencilla y las salidas del teacher pueden ser casi one-hot, por lo que se añade imitación de características intermedias (Romero et al., 2015), relacionadas directamente con el embedding usado para detectar anomalías.

Seguimiento: val/loss es la pérdida total y depende de T, α y β; para comparar combinaciones entre sí se registra además val/ce.

Referencias:
- G. Hinton, O. Vinyals, J. Dean, "Distilling the Knowledge in a Neural Network", arXiv:1503.02531, 2015.
- A. Romero et al., "FitNets: Hints for Thin Deep Nets", ICLR, 2015.