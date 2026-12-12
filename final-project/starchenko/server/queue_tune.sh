#!/bin/bash
# After train_ft.py has finished scoring the test pairs, score the tune pairs with the same adapter.
W=/home/mstarchenko/llm_fill
cd $W
while pgrep -f "train_ft.py" > /dev/null; do sleep 30; done
echo "$(date +%T) tune start" >> logs/ft_queue.log
. venv/bin/activate
python score_ft.py in/ft_tune.jsonl.gz out/ft/scores_tune.jsonl > logs/score_tune.log 2>&1
echo "$(date +%T) tune exit $?" >> logs/ft_queue.log
