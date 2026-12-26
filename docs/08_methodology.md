# 8. Methodology
1. **Data preparation** – scan and decode every image; flag corrupt files; remove byte-identical duplicates; group near-duplicates by 64-bit difference hash (Hamming distance ≤ 2); stratified per-class split into train/validation/test (default 70/15/15, seed 42) in which a group is never split; verify there is no cross-split duplicate.
2. **Preprocessing** – RGB conversion, bilinear anti-aliased resize to 224×224, pixels kept in 0–255, normalised inside the model.
3. **Augmentation (training split only)** – horizontal/vertical flip, rotation ±20°, shifts ±10 %, zoom ±15 %, brightness ±15 %, contrast ±15 %; all configurable and mild.
4. **Training** – Adam, (sparse) categorical cross-entropy, class weights, ReduceLROnPlateau, EarlyStopping with best-weights restore, ModelCheckpoint. Transfer models: frozen-base phase then fine-tuning of the last N layers at a lower learning rate (BatchNorm frozen).
5. **Evaluation** – on the held-out test split with sklearn metrics; validation metrics and training curves saved; efficiency measured.
6. **Comparison** – automatic table and best-model choice by a configurable metric (default test macro-F1).
7. **Explainability** – Grad-CAM on the last convolutional map.
8. **Deployment** – FastAPI + React.
