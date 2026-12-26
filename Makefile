# Linux/macOS convenience targets
setup:      ; python3.11 -m venv .venv && . .venv/bin/activate && pip install -U pip && pip install -r requirements.txt && cd frontend && npm install
train:      ; . .venv/bin/activate && python -m ml.train && python -m ml.train_transfer_learning --model all && python -m ml.compare_models --write-docs
backend:    ; . .venv/bin/activate && cd backend && uvicorn app.main:app --reload --port 8000
frontend:   ; cd frontend && npm run dev
test:       ; . .venv/bin/activate && pytest && cd frontend && npm test
