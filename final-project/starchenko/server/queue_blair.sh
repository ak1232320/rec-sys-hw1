#!/bin/bash
# After the ctx LoRA run (and its tune scoring) has freed the GPU, fine-tune BLaIR base and large.
W=/home/mstarchenko/llm_fill
cd $W
while pgrep -f "queue_ctx.sh" > /dev/null; do sleep 30; done
. venv/bin/activate
for M in "models/blair-roberta-large blftL" "models/blair-roberta-base blftB"; do
  set -- $M
  echo "$(date +%T) blair $2 start" >> logs/ft_queue.log
  python train_blair.py $1 $2 > logs/train_$2.log 2>&1
  echo "$(date +%T) blair $2 exit $?" >> logs/ft_queue.log
done
