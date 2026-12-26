# 7. System Architecture
```
 Browser (React/Vite) ──HTTP/JSON──► FastAPI
                                       ├─ api/            routes (prediction, disease, models, history, system)
                                       ├─ services/       image, model registry, prediction, Grad-CAM, disease KB
                                       ├─ utils/          validation, preprocessing, logging, errors
                                       ├─ database/       SQLite (predictions)
                                       └─ saved_models/ + outputs/   (written by the ML pipeline)

 ML pipeline: data/ → dataset.py → trainer.py (train.py | train_transfer_learning.py)
              → evaluate.py → compare_models.py ; gradcam.py, predict.py (CLI tools)
```
**Request flow:** upload → validation (type, size, decodability, dimensions, quality heuristics) → resize to 224×224 → selected model → softmax → confidence level and top-3 → Grad-CAM overlay → disease knowledge-base entry → history record → JSON response → result page.

**Design decisions.** All models are flat Keras functional graphs with named head layers (`head_gap`, `head_logits`, `head_softmax`), which makes Grad-CAM generic; each model embeds its own rescaling/normalisation so both training and serving use raw 0–255 pixels; the backend never crashes on missing models, database or Grad-CAM failures.
