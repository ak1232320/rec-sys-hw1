#!/bin/bash
# Larger models, one after another on the MIG slice:
#   1. mE5-base fine-tuned on the purchase pairs (control: the team's encoder with the same fine-tune)
#   2. Qwen3-Embedding-8B fine-tuned with LoRA on the same pairs (large LLM encoder for the fill)
#   3. Qwen3-8B LoRA prefix ranker, same data and settings as the Qwen3-4B run, then the tune pairs
# Steps whose output already exists are skipped (rerun after a fix).
# thermal_guard.sh pauses our python processes at 87 C and resumes them at 80 C.
cd ~/llm_fill
source venv/bin/activate
L=logs/ft_queue.log
./thermal_guard.sh >> logs/thermal_guard.log 2>&1 &
step() {   # name, log, command...
  local name=$1 log=$2; shift 2
  echo "$(date +%T) $name start" >> $L
  "$@" > "$log" 2>&1
  local rc=$?
  echo "$(date +%T) $name exit $rc" >> $L
}
[ -f out/emb/e5ft_orig.npy ] || step e5ft logs/emb_e5ft.log python train_emb_ft.py me5-base e5ft mean full e5_orig
[ -f out/emb/q8ft_orig.npy ] || step q8ft logs/emb_q8ft.log python train_emb_ft.py qwen3-emb-8b q8ft last lora q8_orig
until [ -f models/qwen3-8b/.ok ]; do sleep 60; done
step ft8 logs/train_ft8.log env MODEL_KEY=qwen3-8b RUN=ft8 python train_ft.py ft testl
step "ft8 tune" logs/score_ft8_tune.log env MODEL_KEY=qwen3-8b RUN=ft8 python score_ft.py in/ft_tune.jsonl.gz out/ft8/scores_tune.jsonl ft
