#!/usr/bin/env bash
# Single-node Linux. Start serve first, then run one trainer at a time.
set -euo pipefail
cd "$(dirname "$0")/.."
base=${BASE:-Qwen/Qwen3-8B}
adapter=${ADAPTER:-rl/data/adapters/sft-qwen3}
mode=${1:-help}
export NO_PROXY="127.0.0.1,localhost,${NO_PROXY:-}"
export no_proxy="$NO_PROXY"
case "$mode" in
  serve)
    exec python -m rl.train.launch_vllm --base "$base" --gpus 2,3 --tp 2 \
      --gpu-memory-utilization 0.85 --max-model-len 16384 ;;
  smoke) options=(--smoke) ;;
  pilot) options=(--steps 20 --eval-every 10 --eval-n 32) ;;
  train) options=(--steps 500 --eval-every 25 --eval-n 100) ;;
  *) echo "Usage: bash rl/a100_4x40.sh serve|smoke|pilot|train [run-name] [trainer flags ...]" >&2
     exit 2 ;;
esac
name=${2:-"$mode-$(date +%Y%m%d-%H%M%S)"}
[[ "$name" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo "Invalid run name" >&2; exit 2; }
out="rl/data/adapters/$name"
log="rl/data/metrics/$name.jsonl"
[[ ! -e "$log" && ! -e "$out" ]] || { echo "Use a fresh run name: $name already exists" >&2; exit 2; }
[[ -f "$adapter/adapter_config.json" ]] || { echo "Set ADAPTER to a local SFT LoRA directory: $adapter" >&2; exit 2; }
[[ -s rl/data/corpus/docs.jsonl ]] || { echo "Run python -m rl.cli setup --model $base first" >&2; exit 2; }
echo "Metrics: $log"
export CUDA_VISIBLE_DEVICES=0,1
exec torchrun --standalone --nproc_per_node=2 -m rl.train.run_grpo \
  --base "$base" --adapter "$adapter" --rollout-gpus 2,3 --vllm-tp 2 \
  --adv-estimator gigpo --gigpo-gamma 0.95 --gigpo-step-weight 1 \
  --questions-per-step 4 -G 8 --batch-size 32 --micro-batch-size 1 \
  --concurrency 16 --lr 1e-6 --kl-coef 0.02 --top-p 1 --max-tokens 1024 \
  --metrics "$log" --adapter-root "$out" "${options[@]}" "${@:3}"
