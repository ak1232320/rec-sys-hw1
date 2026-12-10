#!/bin/bash
# Provided LLM comparison: the course's LLMRank adaptation (project/far-trans-llm/ranker.py at
# dryjins/RecSys-LLMs@86df0e8, unchanged) on the HW2 teaching sample, with the course's pinned
# transformers 4.57.6 (installed with --no-deps into s3/tf457; torch 2.10.0+cu128 from the venv).
# Same model snapshot as the prefix runs (Qwen/Qwen3-1.7B @ 70d244cc...), CUDA, greedy, fallback.
cd /home/mstarchenko/xai_x/s3/course/far-trans-llm
PYTHONPATH=/home/mstarchenko/xai_x/s3/tf457 setsid nohup /home/mstarchenko/xai_x/venv/bin/python ranker.py \
  --data-dir /home/mstarchenko/xai_x/s3/data --output-dir /home/mstarchenko/xai_x/s3/course_ranker \
  --max-users 100 --candidate-count 50 --model /home/mstarchenko/xai_x/models/qwen3-1.7b \
  --device cuda --on-invalid fallback \
  > /home/mstarchenko/xai_x/s3/logs/course_ranker.log 2>&1 < /dev/null &
echo "started pid $!"
