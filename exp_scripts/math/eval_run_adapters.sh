#!/bin/bash
# Evaluate one run's kept adapters on AIME 2024+2025, one model at a time: base first, then the adapters in step
# order. Run on the host that holds the run directory, from a copy outside ~/agents (edits here never touch a
# running copy):
#
#   mkdir -p /works/yanan/sao-math/eval/<name> && cp eval_run_adapters.sh /works/yanan/sao-math/eval/<name>/eval.sh
#   RUN_DIR=/works/yanan/sao-math/runs/<run> EVAL=/works/yanan/sao-math/eval/<name> \
#     nohup /works/yanan/sao-math/eval/<name>/eval.sh > /works/yanan/sao-math/eval/<name>/eval.log 2>&1 &
#
# REPO (default: the checkout this file sits in, else /home/yanan/agents/sao-appworld) supplies eval_math.py,
# serve_eval.sh and the grader.
#
# Settings are those of the earlier async PRPO/SAO evaluation (after_async.sh): eval_math.py defaults (16 runs per
# problem, 16384 tokens, temperature 1.0, thinking off, strict score), the SGLang servers of serve_eval.sh on GPUS (default both), and three attempts per model (eval_math.py resumes). Output: $EVAL/base.jsonl and $EVAL/s<step>.jsonl, one
# log per model, and one STATUS line per phase. STEPS (default: every adapter in $RUN_DIR/adapters) sets the order.
set -uo pipefail
RUN_DIR=${RUN_DIR:?RUN_DIR=<run directory>}
EVAL=${EVAL:?EVAL=<output directory>}
REPO=${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}
[ -f "$REPO/exp_scripts/math/eval_math.py" ] || REPO=/home/yanan/agents/sao-appworld
CODE=$REPO/exp_scripts/math
GRADER=$REPO/recipes/sao/examples/imo_answerbench
IMAGE=${IMAGE:-reef:sao-76fb540e}
CONCURRENCY=${CONCURRENCY:-128}
STEPS=${STEPS:-$(ls "$RUN_DIR/adapters" | sed -n 's/^step_\([0-9]*\)$/\1/p' | sort -n | tr '\n' ' ')}
GPUS=${GPUS:-0,1}  # the eval servers, one per GPU (port 31000 + GPU); e.g. GPUS=0 while GPU 1 still trains
BASE=${BASE-1}  # 0: skip the base model (e.g. when an earlier evaluation on this host already scored it)
mkdir -p "$EVAL"
status() { echo "$(date '+%F %T %Z') $*" | tee -a "$EVAL/STATUS"; }

for s in $STEPS; do
  [ -f "$RUN_DIR/adapters/step_$s/adapter_model.safetensors" ] || { status "failed: $RUN_DIR/adapters/step_$s missing"; exit 1; }
done
status "order: $([ "$BASE" = 1 ] && echo "base ")$STEPS (run $RUN_DIR, image $IMAGE)"
for g in ${GPUS//,/ }; do
  used=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits)
  [ "$used" -le 1000 ] || { status "failed: GPU $g is in use ($used MiB)"; exit 1; }
done
loras=""
for s in $STEPS; do loras="$loras s$s=$RUN_DIR/adapters/step_$s"; done
status "setup: starting eval servers"
(cd "$CODE" && IMAGE="$IMAGE" GPUS="$GPUS" LORAS="${loras# }" ./serve_eval.sh) >> "$EVAL/serve.log" 2>&1 \
  || { status "failed: eval servers did not start (serve.log)"; exit 1; }
URLS=$(for g in ${GPUS//,/ }; do printf 'http://127.0.0.1:%s,' $((31000 + g)); done)
URLS=${URLS%,}

evaluate() {  # label model; eval_math.py exits 1 when requests failed and resumes on rerun
  for attempt in 1 2 3; do
    python3 "$CODE/eval_math.py" --problems "$CODE/data/aime_2024_2025.jsonl" --urls "$URLS" --model "$2" \
      --label "$1" --out "$EVAL/$1.jsonl" --grader-dir "$GRADER" --concurrency "$CONCURRENCY" \
      >> "$EVAL/$1.log" 2>&1 && return 0
    sleep 60
  done
  return 1
}
for model in $([ "$BASE" = 1 ] && echo base) $(for s in $STEPS; do echo "s$s"; done); do
  status "eval: $model"
  evaluate "$model" "$model" || { status "failed: $model eval ($model.log)"; exit 1; }
  status "finished: $model ($(python3 -c "import json,sys; s=json.load(open(sys.argv[1]))['sources']; print('; '.join(f'{k}: {v}' for k, v in s.items()))" "$EVAL/$model.jsonl.summary.json" 2>&1 | cut -c1-400))"
done
(cd "$CODE" && GPUS="$GPUS" ./serve_eval.sh stop)
status "done: all evaluations finished"
