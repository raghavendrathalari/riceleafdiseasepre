@echo off
REM Trains all three models, evaluates them and builds the comparison. Run from project root.
call .venv\Scripts\activate
python -m ml.train || exit /b 1
python -m ml.train_transfer_learning --model all || exit /b 1
python -m ml.compare_models --write-docs
