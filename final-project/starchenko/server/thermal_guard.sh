#!/bin/bash
# Pause our training / scoring processes when the GPU reaches 87 C, resume at 80 C or below.
# Runs while the queue script named in $1 runs (default queue_big.sh).
Q=${1:-queue_big.sh}
paused=0
while pgrep -u "$USER" -f "$Q" > /dev/null; do
  t=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits | head -n 1)
  pids=$(pgrep -u "$USER" -f 'python (train_|score_)')
  if [ -n "$pids" ] && [ "$t" -ge 87 ] && [ $paused -eq 0 ]; then
    kill -STOP $pids; paused=1; echo "$(date +%T) $t C: paused $pids"
  elif [ -n "$pids" ] && [ "$t" -le 80 ] && [ $paused -eq 1 ]; then
    kill -CONT $pids; paused=0; echo "$(date +%T) $t C: resumed $pids"
  fi
  sleep 30
done
[ $paused -eq 1 ] && [ -n "$pids" ] && kill -CONT $pids
echo "$(date +%T) guard stopped"
