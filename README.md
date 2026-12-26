# Advanced Rice Leaf Disease Detection and Classification Using Deep Learning with Explainable AI

An end-to-end application: dataset pipeline → three deep-learning models → evaluation & comparison → Grad-CAM →
FastAPI backend → React web app (upload, result, history, dashboard).

> **Research-integrity note.** This repository contains **no trained models and no dataset**, and therefore **no
> accuracy numbers**. Every metric shown in the app or documents is produced by *your own* training/evaluation runs
> and is stored in `backend/outputs/`. Results of the reference IEEE paper are never mixed with ours.
> Until you train a model, the app runs in a clear state: **"Model not trained yet. Please train the model first."**

---

## 1. Abstract
Rice is a staple crop and leaf diseases cause serious yield loss, yet field diagnosis needs expertise that is not always
available. This project builds an intelligent system that classifies a photograph of a rice leaf into one of five
diseases (Bacterial Leaf Blight, Blast, Brown Spot, Sheath Blight, Tungro). Inspired by the lightweight dCNN of the
reference paper *"Towards Sustainable Agriculture: A Novel Approach for Rice Leaf Disease Detection Using dCNN and
Enhanced Dataset"*, we implement our own lightweight network (**RiceLeaf-LiteCNN**) and compare it with two
transfer-learning models (**MobileNetV3**, **EfficientNetB0**). Predictions come with a confidence level, top-3 classes,
a **Grad-CAM** explanation and general educational disease information, and are served through a REST API and a web UI.
*(Replace this paragraph with your official project abstract.)*

## 2. Problem statement
Farmers and students need a fast, understandable first indication of which disease affects a rice leaf. Black-box
predictions are hard to trust, so the system must also show *why* the model decided as it did, and must admit when it
is uncertain.

## 3. Objectives
1. Build a reproducible, leakage-safe dataset pipeline (validation, de-duplication, stratified split, augmentation).
2. Design a lightweight CNN and compare it fairly with two ImageNet transfer-learning models.
3. Evaluate with accuracy, precision, recall, F1, confusion matrix, per-class metrics and efficiency measures.
4. Explain predictions with Grad-CAM.
5. Deliver a robust web application with history, dashboard and model selection.

## 4. System architecture
```
USER → Upload image → [React + Vite frontend :5173]
                           │  multipart POST /predict/explain
                           ▼
                [FastAPI backend :8000]
   Image validation → Preprocessing → Selected model (Keras) → Softmax probabilities
        → Confidence level + Top-3 → Grad-CAM overlay → Disease knowledge base
        → SQLite history (+ sanitised image copy) → JSON response → Result page

ML pipeline (offline):  data/ → ml.dataset → ml.train / ml.train_transfer_learning → ml.evaluate → ml.compare_models
                        └─ writes backend/saved_models/<model>/ and backend/outputs/<model>/
```
Contract shared by training and serving: images are RGB, resized to 224×224, pixel values stay in **0–255**, and every
model contains its own rescaling/normalisation layer.

## 5. Technologies
Python 3.11 · TensorFlow/Keras 2.16 · scikit-learn · matplotlib · FastAPI · Pydantic · SQLite · React 18 · Vite ·
Recharts · pytest · Vitest · Docker.

## 6. Dataset structure
See [`data/README.md`](data/README.md). Either `data/raw/<class>/*.jpg` (auto-split) or ready-made
`data/{train,validation,test}/<class>/*.jpg`. Default classes: `bacterial_leaf_blight`, `blast`, `brown_spot`,
`sheath_blight`, `tungro`. **No Healthy class** is used by default (the paper has none); add one only with real,
labelled healthy images — the pipeline then works with any folder set automatically.

What the pipeline does: corrupt-image detection · exact-duplicate removal (MD5) · near-duplicate grouping (dHash) so
near-copies never straddle train/test · stratified split with fixed seed (42) · leakage check for pre-split data ·
class-distribution report/plot · resize + normalisation · class weights for imbalance.
Reports are written to `data/dataset_report.json` and `backend/outputs/dataset/`.

## 7. Installation

### Windows (exact commands)
Prerequisites: **Python 3.11** (3.10–3.12 work; **3.13/3.14 do not support TensorFlow 2.16**) and **Node.js 18+**.

Open **Command Prompt in the project root** (`rice-leaf-disease-ai\`):
```bat
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
Frontend (also in the project root):
```bat
cd frontend
npm install
cd ..
```
Shortcut: `setup_windows.bat` does all of the above.

### Linux / macOS
```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -U pip && pip install -r requirements.txt
cd frontend && npm install && cd ..
```
> TensorFlow ≥ 2.11 has no native Windows GPU support. Training on CPU works but is slow; for faster training use
> WSL2 + GPU, or Google Colab, and copy the resulting `backend/saved_models/` and `backend/outputs/` folders back.

## 8. Training  *(run from the project root, with `.venv` activated)*
1. Put the dataset in `data/` (section 6). Check it: `python -m ml.dataset inspect`
2. Train:
```bat
python -m ml.train                                   :: RiceLeaf-LiteCNN
python -m ml.train_transfer_learning --model mobilenetv3
python -m ml.train_transfer_learning --model efficientnetb0
python -m ml.train_transfer_learning --model all     :: both
```
Every parameter is configurable (`python -m ml.train --help`): `--img-size`, `--batch-size`, `--epochs`,
`--learning-rate`, `--frozen-epochs`, `--finetune-epochs`, `--finetune-learning-rate`, `--unfreeze-layers`, `--dropout`,
`--patience`, `--seed`, `--label-mode int|categorical`, `--no-class-weights`, augmentation (`--aug-rotation-degrees 15`,
`--no-aug-vertical-flip`, …) or a JSON file via `--config my.json`.

* **LiteCNN**: trained from scratch (Adam, ReduceLROnPlateau, EarlyStopping, ModelCheckpoint).
* **Transfer models**: phase 1 = frozen ImageNet base, phase 2 = fine-tuning of the last N layers (BatchNorm kept frozen)
  with a lower learning rate. ImageNet weights are downloaded by Keras on first use (internet needed). If the download
  fails the code **falls back to random initialisation, logs a warning and records `pretrained: false`**, and the
  dashboard flags it. Use `--require-pretrained` to fail instead.
* Outputs: `backend/saved_models/<model>/{model.keras,metadata.json}` and `backend/outputs/<model>/…`.

## Rice-leaf image verification
The disease classifier is closed-set, so it always ranks one of its disease classes. The API also requires a separate
two-class rice-leaf image verifier. Positive examples use the existing field-study splits; negative examples use COCO
2017 validation photos under the COCO terms of use. Download `val2017.zip` and `annotations_trainval2017.zip` from
[COCO 2017](https://cocodataset.org/#download), then extract the validation images and run:
```bat
Expand-Archive data\non_rice_gate\downloads\val2017.zip -DestinationPath data\non_rice_gate\coco
python -m ml.prepare_image_gate --coco-images-dir data\non_rice_gate\coco\val2017 --annotations-zip data\non_rice_gate\downloads\annotations_trainval2017.zip
python -m ml.train_image_gate --manifest data\non_rice_gate\manifest.json
```
The trainer calibrates its acceptance threshold on validation rice-leaf images and activates the verifier only if held-out
rice acceptance and non-rice rejection rates meet the configured minimums. If the verifier is absent, prediction fails
closed rather than returning a disease label. This screen can still miss unsupported images or reject unusual rice photos;
COCO-based held-out performance does not establish field readiness.

## 9. Evaluation
Training already evaluates automatically. Re-run or compare any time:
```bat
python -m ml.evaluate --model all
python -m ml.compare_models                      :: best model by test macro-F1
python -m ml.compare_models --metric test_accuracy --write-docs
```
Produces per model: `metrics.json` (accuracy, macro/weighted precision/recall/F1, per-class metrics, confusion matrix,
validation metrics, parameters, size, inference time), `confusion_matrix.png`, `training_curves.png`,
`per_class_metrics.png`, `classification_report.txt`; and overall `model_comparison.{json,csv,md,png}` + `best_model.json`.
Inference time is the mean single-image latency **on the machine that ran the evaluation**.

## 10. Running the backend
```bat
cd backend
..\.venv\Scripts\activate
uvicorn app.main:app --reload --port 8000
```
(`run_backend.bat` from the root does this.) Swagger UI: <http://localhost:8000/docs>. The API starts even with no
trained model; it simply reports "Model not trained yet".

## 11. Running the frontend
```bat
cd frontend
npm run dev
```
Open <http://localhost:5173>. The backend URL is `VITE_API_URL` (default `http://localhost:8000`, see
`frontend/.env.example`); the backend must allow the frontend origin via `CORS_ORIGINS`.

Docker alternative: `docker compose up --build` (train on the host first; trained files are mounted into the backend).

## 12. API documentation
| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/` | API overview, model status |
| GET | `/health` | Liveness, DB / TensorFlow / models status |
| GET | `/classes` | Classes of the selected model (default five if untrained) |
| POST | `/predict` | Classify an image (`file`, optional `model`) |
| POST | `/predict/explain` | Same + Grad-CAM overlay (base64 + stored URL) |
| GET | `/disease/{name}` | Knowledge base entry (`blast`, `Brown Spot`, …); `/diseases` lists all |
| GET | `/models` · POST `/models/select` | Available models, choose the active one |
| GET | `/models/{key}/metrics` | Full evaluation results of one model |
| GET | `/model-comparison` | Real comparison table + best model |
| GET | `/history` · `/history/{id}` · `/stats` | Stored predictions and dashboard statistics |

Errors are always `{"error": {"code": "...", "message": "..."}}` with proper HTTP codes (400 invalid image, 413 too
large, 415 unsupported type, 422 low-quality/invalid input, 503 model missing/DB down). Stack traces are only logged.
Example response of `/predict`: see Swagger; fields include `predicted_class`, `confidence`, `confidence_level`,
`top_predictions[{class,key,confidence}]`, `model`, `gradcam_available`, `disease_info`, `warnings`.

Configuration is via environment variables / `.env` (see `.env.example`): upload limit, CORS, confidence thresholds
(`CONFIDENCE_HIGH` 0.85 / `CONFIDENCE_MEDIUM` 0.60 → high / moderate / low messages), storage paths, Grad-CAM switch.

## 13. Grad-CAM explanation
Grad-CAM takes the last convolutional feature map *A* and the gradient of the predicted class's pre-softmax score with
respect to it, averages the gradients per channel to get weights, forms `ReLU(Σ weights·A)`, normalises it and overlays
it on the image. Red/yellow regions influenced the model's decision most. **It explains the model, it does not prove a
diagnosis** — the model may also look at the background. All models are flat Keras graphs with named head layers
(`head_gap`, `head_logits`, `head_softmax`) so the same code works for LiteCNN, MobileNetV3 and EfficientNetB0.

## 14. Model comparison
Run `python -m ml.compare_models`; the table is shown in the **Dashboard** and written to
`backend/outputs/model_comparison.md`. Reference-paper results are *not* inserted anywhere automatically — add them
manually in `docs/16_results.md` under "Reference paper result", clearly separated from "Our implementation result".

## 15. Testing
```bat
pytest                          :: backend + ML tests (from the project root, .venv active)
cd frontend && npm test         :: frontend tests (Vitest)
```
Backend tests that need a Keras model use a **randomly initialised** model created in a temp folder: they verify
loading, API, history, Grad-CAM and error handling — never accuracy.

## 16. Screenshots
*(Add your own after training — suggested: `docs/screenshots/home.png`, `result.png`, `dashboard.png`, `history.png`.)*

## 17. Limitations
* The image check cannot confirm that a photo really shows a rice leaf; other images get meaningless predictions.
* Only the five paper classes are supported; no healthy class by default.
* Accuracy depends entirely on your dataset (field photos vs lab backgrounds, class balance, label quality).
* Single-leaf close-ups are assumed; no field-level detection or segmentation.
* Information shown is general education, not a professional diagnosis or treatment advice.
* Predictions and uploaded copies are stored locally (metadata-stripped); set `STORE_UPLOADS=false` to disable images.

## 18. Future enhancements
Healthy-leaf class, more diseases, leaf/non-leaf validation model, mobile app, multilingual UI, cloud deployment,
agricultural-expert feedback loop, weather/IoT integration, real-time camera input, field-level detection and
segmentation of infected regions, ensemble learning.

## Troubleshooting
| Problem | Fix |
| --- | --- |
| `pip install tensorflow` fails / no matching distribution | You are on Python 3.13+. Install Python 3.11 and recreate `.venv`. |
| "Model not trained yet" in the app | Train first (section 8); restart is not required. |
| Frontend: "Cannot reach the server" | Start the backend; check `VITE_API_URL` and that `CORS_ORIGINS` contains the frontend URL. |
| `No dataset found` | Place images as in `data/README.md`; check with `python -m ml.dataset inspect`. |
| `DATA LEAKAGE` warning | Your pre-split folders share identical images; re-split with `python -m ml.dataset prepare --force`. |
| Warning "FALLING BACK TO RANDOM INITIALISATION" | ImageNet weights could not be downloaded; check internet/proxy and retrain, or accept a from-scratch model. |
| Model load error after upgrading TensorFlow | Retrain with the same TensorFlow version as the backend (`pip install -r requirements.txt`). |
| `uvicorn` not found | Activate `.venv`, run from `backend/`. |
| Slow training | Reduce `--img-size 160`, `--batch-size 16`, or use Colab/GPU. |

## How the complete system works (summary)
The dataset tool validates and splits images. The trainers build a model (all share one input contract), train with
augmentation and callbacks, keep the best checkpoint and save a lean `model.keras` + `metadata.json`. The evaluator writes
real metrics; the comparer ranks models with a configurable metric. At run time the backend validates the upload, resizes it,
runs the selected model, converts probabilities to confidence level and top-3, computes Grad-CAM, looks up the disease
entry, stores the result in SQLite, and the React app renders it. Everything the UI shows about performance is read from
the evaluation files — nothing is hard-coded.
