#!/bin/bash
# Network receive rate on ens33 over 10 s (hf_xet writes shards in bursts, so du lags behind).
a=$(awk '/ens33/ {print $2}' /proc/net/dev); sleep 10; b=$(awk '/ens33/ {print $2}' /proc/net/dev)
echo "rx $(( (b - a) / 10 / 1024 / 1024 )) MB/s"
du -sh /home/mstarchenko/llm_fill/models/* /home/mstarchenko/llm_fill/models/*/.cache 2>/dev/null
ls /home/mstarchenko/llm_fill/models/*/.ok 2>/dev/null
tail -c 200 /home/mstarchenko/llm_fill/logs/download.log; echo
tail -1 /home/mstarchenko/llm_fill/logs/install_vllm.log
cat /home/mstarchenko/llm_fill/logs/versions.txt 2>/dev/null
