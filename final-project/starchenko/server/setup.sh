#!/bin/bash
# Fresh workspace for the final-project LLM fill on the A100 (own folder only, nothing system-wide).
# 1) a small venv with huggingface_hub, so the model downloads start at once;
# 2) the model downloads in the background (download.py);
# 3) vLLM 0.19.1 + sentence-transformers into the same venv.
set -e
W=/home/mstarchenko/llm_fill
mkdir -p $W/models $W/logs $W/out $W/in
cd $W
UV=/home/mstarchenko/.local/bin/uv
[ -d venv ] || $UV venv -p python3.10 venv
. venv/bin/activate
$UV pip install -q "huggingface_hub[hf_xet]" > logs/install_hub.log 2>&1
setsid nohup python download.py > logs/download.log 2>&1 < /dev/null &
echo "download pid $!"
$UV pip install vllm==0.19.1 sentence-transformers > logs/install_vllm.log 2>&1
python -c "import vllm, torch, transformers, sentence_transformers as st; print('vllm', vllm.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__, 'st', st.__version__)" | tee logs/versions.txt
