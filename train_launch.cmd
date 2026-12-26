@echo off
python -u -m ml.train --config ml\train_config_improved.json > train_litecnn_improved.log 2>&1
