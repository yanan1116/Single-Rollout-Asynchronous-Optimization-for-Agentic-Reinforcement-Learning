#!/usr/bin/env bash
# Evaluate the base model and the kept SAO adapters of one AppWorld run on dev, test_normal_scen1 and
# test_challenge_scen1. One queue follower per GPU (eval_queue_follow.sh -> eval_gpu_pool.py); every GPU serves the
# current model with its own vLLM and claims tasks from a shared, seeded order.
#
# Protocol (the one every AppWorld SAO evaluation used): greedy (temperature 0, top_p 1, seed 1234), thinking off,
# 32,768-token context, at most 50 executed calls and 24,576 generated tokens per episode, the LoRA served unmerged,
# up to 3 attempts per task for infrastructure failures. A model's result.json is withheld when more than 5% of its
# tasks failed for infrastructure reasons. The system prompt is the fixed one (app descriptions filled, 2026-11-26).
#
#   EVAL=/path/to/eval-out ADAPTERS=/path/to/adapters bash exp_scripts/appworld/eval/run_eval.sh
#
# ADAPTERS holds one directory per checkpoint named global_step_<N> with adapter_model.safetensors inside
# (the sidecar keeps them as hf_rollout_<N-1>/hf; copy or link them under these names).
# Optional: MODEL (base model dir), GPUS ("0 1"), SPLITS ("dev test_normal_scen1 test_challenge_scen1"),
#           SELECT ("all+base": every adapter and the base; also whole:N, half:N), EPISODES_PER_GPU (8),
#           EVAL_PYTHON (exp_scripts/.venv-eval/bin/python, see setup_eval_venv.sh), APPWORLD_ROOT
#           (a local AppWorld root used only for evaluation), PORT_BASE (18630), POLL_S (300).
# Stop: touch $EVAL/queue/STOP. Results: python3 summarize_eval.py $EVAL/<split> ...
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
EVAL=${EVAL:?set EVAL to the output directory}
ADAPTERS=${ADAPTERS:?set ADAPTERS to the directory of global_step_<N> adapters}
MODEL=${MODEL:-/home/yanan/reef-sao/models/qwen35-4b-851bf6e8-eosfix}
GPUS=${GPUS:-0 1}
SPLITS=${SPLITS:-dev test_normal_scen1 test_challenge_scen1}
SELECT=${SELECT:-all+base}
EPISODES_PER_GPU=${EPISODES_PER_GPU:-8}
EVAL_PYTHON=${EVAL_PYTHON:-$(cd "$HERE/../.." && pwd)/.venv-eval/bin/python}
export APPWORLD_ROOT=${APPWORLD_ROOT:-/home/yanan/appworld-root-eval}
PORT_BASE=${PORT_BASE:-18630}
POLL_S=${POLL_S:-300}
CTRL=$EVAL/queue
[ -x "$EVAL_PYTHON" ] || { echo "missing $EVAL_PYTHON (run setup_eval_venv.sh)" >&2; exit 1; }
[ -d "$APPWORLD_ROOT/data/tasks" ] || { echo "missing AppWorld root $APPWORLD_ROOT" >&2; exit 1; }
[ -f "$MODEL/config.json" ] || { echo "missing model $MODEL" >&2; exit 1; }
ls "$ADAPTERS"/global_step_*/adapter_model.safetensors >/dev/null 2>&1 || { echo "no global_step_*/adapter_model.safetensors in $ADAPTERS" >&2; exit 1; }
mkdir -p "$CTRL"
log() { echo "$(TZ=America/New_York date '+%F %T %Z') $*" | tee -a "$EVAL/eval.log"; }
{
  echo "# SPLIT OUT ADAPTER_SOURCE SELECT"
  for split in $SPLITS; do echo "$split $EVAL/$split $ADAPTERS $SELECT"; done
} > "$CTRL/queue.txt"
for g in $GPUS; do
  used=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits)
  [ "$used" -lt 1000 ] || { log "GPU $g is in use ($used MiB); nothing started"; exit 1; }
done
# vLLM 0.22.1's cu129 wheel loads the CUDA 13 runtime libraries installed beside it.
CU13=$(ls -d "$(dirname "$EVAL_PYTHON")"/../lib/python3.11/site-packages/nvidia/cu13/lib 2>/dev/null | head -1)
for g in $GPUS; do
  setsid nohup env EVAL_PYTHON="$EVAL_PYTHON" APPWORLD_ROOT="$APPWORLD_ROOT" APPWORLD_LLM_TIMEOUT_S=1800 \
    ${CU13:+LD_LIBRARY_PATH=$CU13} \
    "$HERE/eval_queue_follow.sh" "$g" $((PORT_BASE + g)) "$CTRL" "$CTRL/queue.txt" "$POLL_S" -- \
    --model-path "$MODEL" --episodes-per-gpu "$EPISODES_PER_GPU" \
    > /dev/null 2>&1 < /dev/null 9<&- &
  echo $! > "$CTRL/follower-gpu$g.pid"
done
log "followers started on GPUs $GPUS: splits $SPLITS, adapters $ADAPTERS ($SELECT), model $MODEL"
