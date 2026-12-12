#!/bin/bash
# Rerun of the Qwen3-Embedding-8B fine-tune after the out-of-memory fix in train_emb_ft.py.
# Waits for queue_big.sh to finish (the GPU slice holds one job at a time). Pass 1 of the failed run
# finished (log logs/emb_q8ft_failed.log), so its val curve is reused and only pass 2 is trained.
# The guard gets the pattern '[q]ueue_q8' so that it does not match its own command line.
cd ~/llm_fill
source venv/bin/activate
L=logs/ft_queue.log
while pgrep -u "$USER" -f '[q]ueue_big' > /dev/null; do sleep 60; done
./thermal_guard.sh '[q]ueue_q8' >> logs/thermal_guard.log 2>&1 &
echo "$(date +%T) q8ft rerun start" >> $L
PASS1_CURVE=0.1053,0.1053,0.1079,0.1084 python train_emb_ft.py qwen3-emb-8b q8ft last lora q8_orig > logs/emb_q8ft.log 2>&1
rc=$?
echo "$(date +%T) q8ft rerun exit $rc" >> $L
