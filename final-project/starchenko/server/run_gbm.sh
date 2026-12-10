#!/bin/bash
# Install LightGBM into our venv (no sudo) and run the boosted prefix ranker on the CPU.
W=/home/mstarchenko/llm_fill
cd $W
. venv/bin/activate
/home/mstarchenko/.local/bin/uv pip install -q lightgbm > logs/install_lgb.log 2>&1
python -c "import lightgbm; print('lightgbm', lightgbm.__version__)" >> logs/versions.txt
echo "$(date +%T) gbm start" >> logs/ft_queue.log
python train_gbm.py > logs/train_gbm.log 2>&1
echo "$(date +%T) gbm exit $?" >> logs/ft_queue.log
