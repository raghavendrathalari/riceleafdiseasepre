# 12. Implementation
| Area | Files |
| --- | --- |
| Dataset | `ml/dataset.py` |
| Models | `ml/models/{riceleaf_litecnn,mobilenet,efficientnet,common}.py` |
| Training | `ml/trainer.py`, `ml/train.py`, `ml/train_transfer_learning.py`, `ml/config.py` |
| Evaluation / comparison | `ml/evaluate.py`, `ml/compare_models.py`, `ml/utils/{metrics,plotting}.py` |
| Explainability / CLI | `ml/gradcam.py`, `ml/predict.py` |
| Backend | `backend/app/{main,config,deps}.py`, `api/`, `services/`, `database/`, `models/schemas.py`, `utils/` |
| Frontend | `frontend/src/{App,api,utils}`, `pages/`, `components/` |
| Tests | `tests/` (pytest), `frontend/src/__tests__/` (Vitest) |
| Deployment | `backend/Dockerfile`, `frontend/Dockerfile`, `docker-compose.yml`, Windows `.bat` scripts |

Security measures: extension + content-type + real decode checks, size and pixel limits, sanitised file names (never used as paths; stored copies get random names and are re-encoded, removing EXIF/GPS), restricted CORS, configuration through environment variables, no stack traces in responses.
