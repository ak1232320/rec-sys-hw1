#!/bin/bash
# Qwen3-14B LoRA prefix ranker: the third point of the size curve (4B, 8B, 14B), same data and settings.
# bf16 weights (~30 GB) leave ~9 GB on the 40 GB slice, so every batch of 16 runs as micro-batches of 8
# (MICRO=8, same update); if that still runs out of memory, the run is repeated with micro-batches of 4.
# Waits for the download and for the Qwen3-Embedding-8B rerun (queue_q8.sh): one GPU job at a time.
cd ~/llm_fill
source venv/bin/activate
export PYTORCH_ALLOC_CONF=expandable_segments:True
L=logs/ft_queue.log
step() {   # name, log, command...
  local name=$1 log=$2; shift 2
  echo "$(date +%T) $name start" >> $L
  "$@" > "$log" 2>&1
  local rc=$?
  echo "$(date +%T) $name exit $rc" >> $L
  return $rc
}
while pgrep -u "$USER" -f '[d]ownload.py qwen3-14b' > /dev/null; do sleep 60; done
[ -f models/qwen3-14b/.ok ] || { echo "$(date +%T) qwen3-14b download missing, stop" >> $L; exit 1; }
while pgrep -u "$USER" -f '[q]ueue_q8' > /dev/null; do sleep 60; done
./thermal_guard.sh '[q]ueue_14b' >> logs/thermal_guard.log 2>&1 &
step ft14 logs/train_ft14.log env MODEL_KEY=qwen3-14b RUN=ft14 MICRO=8 python train_ft.py ft testl ||
  step "ft14 micro4" logs/train_ft14_micro4.log env MODEL_KEY=qwen3-14b RUN=ft14 MICRO=4 python train_ft.py ft testl ||
  exit 1
step "ft14 tune" logs/score_ft14_tune.log env MODEL_KEY=qwen3-14b RUN=ft14 python score_ft.py in/ft_tune.jsonl.gz out/ft14/scores_tune.jsonl ft
