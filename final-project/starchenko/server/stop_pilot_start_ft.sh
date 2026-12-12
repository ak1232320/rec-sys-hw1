#!/bin/bash
# Stop the 32B refiner pilot (and its orphan EngineCore), then start the LoRA run when Qwen3-4B is in.
W=/home/mstarchenko/llm_fill
cd $W
cat out/lr_pilot/progress.log
P=$(pgrep -f "run_lr_refine.py" | head -1)
[ -n "$P" ] && kill $P
sleep 15
for E in $(pgrep -f "VLLM::EngineCore"); do kill $E; done
sleep 5
nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv,noheader
wc -l out/lr_pilot/raw_lr.jsonl
until [ -f models/qwen3-4b/.ok ] && venv/bin/python -c "import peft" 2>/dev/null; do sleep 20; done
echo "$(date +%T) ft start"
. venv/bin/activate
python train_ft.py > logs/train_ft.log 2>&1
echo "$(date +%T) ft exit $?"
