#!/bin/bash
# Second LoRA run (TAG=ctx: the same facts plus the customer's other recent buys by name),
# then the tune pairs with the new adapter.
W=/home/mstarchenko/llm_fill
cd $W
. venv/bin/activate
echo "$(date +%T) ctx start" >> logs/ft_queue.log
python train_ft.py ctx testl > logs/train_ctx.log 2>&1
echo "$(date +%T) ctx exit $?" >> logs/ft_queue.log
python score_ft.py in/ctx_tune.jsonl.gz out/ctx/scores_tune.jsonl ctx > logs/score_ctx_tune.log 2>&1
echo "$(date +%T) ctx tune exit $?" >> logs/ft_queue.log
