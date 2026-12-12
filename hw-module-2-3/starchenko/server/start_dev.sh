#!/bin/bash
# Start the development generation in the background on the A100 slice (MIG device 0).
# CUDA_VISIBLE_DEVICES stays unset: vLLM 0.19 cannot parse MIG ids, and CUDA then picks
# the first MIG device, which is the free slice.
cd /home/mstarchenko/xai_x/s3
LISTINGS=${1:-isin,perm1,perm2,perm3}
setsid nohup /home/mstarchenko/xai_x/venv/bin/python run_dev_llm.py payloads.jsonl.gz out "$LISTINGS" \
  > logs/run_dev_llm.log 2>&1 < /dev/null &
echo "started pid $!"
