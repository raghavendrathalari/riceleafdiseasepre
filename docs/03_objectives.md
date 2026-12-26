# 3. Objectives
1. Build a reproducible dataset pipeline: corrupt-image detection, duplicate handling, class-distribution analysis, leakage-safe stratified splitting, resizing, normalisation and realistic augmentation.
2. Design **RiceLeaf-LiteCNN**, a lightweight CNN using depthwise-separable convolutions, residual connections, Batch Normalisation and Global Average Pooling.
3. Implement **MobileNetV3** and **EfficientNetB0** transfer learning (frozen-base training followed by fine-tuning).
4. Evaluate every model with accuracy, precision, recall, F1 (macro and weighted), confusion matrix and per-class metrics; measure parameters, model size and inference time; select the best model by a configurable metric.
5. Explain predictions with Grad-CAM.
6. Provide a FastAPI backend, SQLite history and a React web application with dashboard and model selection.
7. Keep all reported numbers honest: only values produced by this project's own evaluation.
