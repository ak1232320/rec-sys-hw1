#!/bin/bash
# Run enrich.py when the generator and the venv are ready, then embed.py when both encoders are.
# CUDA_VISIBLE_DEVICES stays unset: CUDA picks MIG device 0 (vLLM 0.19 cannot parse MIG ids).
W=/home/mstarchenko/llm_fill
cd $W
. venv/bin/activate
until [ -f models/qwen3-32b-awq/.ok ] && [ -f logs/versions.txt ]; do sleep 30; done
echo "$(date +%T) enrich start, GPU $(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader) C"
python enrich.py > logs/enrich.log 2>&1 || { echo "enrich failed"; exit 1; }
echo "$(date +%T) enrich done"
until [ -f models/me5-base/.ok ] && [ -f models/qwen3-emb-8b/.ok ]; do sleep 30; done
echo "$(date +%T) embed start"
python embed.py > logs/embed.log 2>&1 || { echo "embed failed"; exit 1; }
echo "$(date +%T) embed done"
