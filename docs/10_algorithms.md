# 10. Algorithms
* **Convolution / depthwise-separable convolution** – a 3×3 depthwise convolution per channel followed by a 1×1 pointwise convolution, using far fewer parameters than a standard convolution.
* **Batch Normalisation, ReLU, Dropout, Global Average Pooling** – stabilise training, add non-linearity, regularise and replace large dense layers.
* **Residual connections** – `y = x + F(x)` (1×1 projection when shapes change) for easier optimisation.
* **Softmax and cross-entropy** – class probabilities and training loss.
* **Adam** with ReduceLROnPlateau and EarlyStopping.
* **Transfer learning** – ImageNet-pre-trained feature extractor, new classification head, then fine-tuning.
* **Difference hash (dHash) + union-find** – near-duplicate grouping for leakage-safe splitting.
* **Class weighting** – `w_c = N / (K · n_c)` for imbalanced data.
* **Grad-CAM** – `α_k = mean_{i,j} ∂y_c/∂A_k(i,j)`, `L = ReLU(Σ_k α_k A_k)`; normalised, resized and overlaid on the image.
