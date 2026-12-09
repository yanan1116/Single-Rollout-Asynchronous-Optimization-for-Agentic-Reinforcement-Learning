#!/bin/bash
# Evaluate one DeepCoder run's kept adapters on the 687-problem test split, one model at a time: base first, then
# the adapters in step order. Run on the host that holds the run directory, from a copy outside ~/agents (edits
# here never touch a running copy):
#
#   mkdir -p /works/yanan/sao-deepcoder/eval/<name> && cp eval_run_adapters.sh /works/yanan/sao-deepcoder/eval/<name>/eval.sh
#   RUN_DIR=/works/yanan/sao-deepcoder/runs/<run> EVAL=/works/yanan/sao-deepcoder/eval/<name> GPUS=1 \
#     nohup /works/yanan/sao-deepcoder/eval/<name>/eval.sh > /works/yanan/sao-deepcoder/eval/<name>/eval.log 2>&1 &
#
# Serving is math/serve_eval.sh (SGLang of the Reef image, the engine that served the training rollouts; LoRA
# adapters unmerged, one server per GPU in GPUS, port 31000 + GPU). Scoring is deepcoder/eval_deepcoder.py (the
# training prompt and grader on the test split; greedy, max_tokens 16384, 32 in flight per server: the earlier
# DeepCoder evaluations' protocol). Three attempts per model (eval_deepcoder.py resumes).
#
# STEPS (default: every 38th kept step and the last one, about ten points over a one-epoch run) sets the order;
# BASE=0 skips the base. LIMIT=N scores only the first N test problems (a smoke; default 0 = all 687). Output: $EVAL/<model>.jsonl (+ .summary.json, .log) and one STATUS line per phase.
# REPO (default: the checkout this file sits in, else /home/yanan/agents/sao-appworld) supplies the code.
set -uo pipefail
RUN_DIR=${RUN_DIR:?RUN_DIR=<run directory>}
EVAL=${EVAL:?EVAL=<output directory>}
GPUS=${GPUS:?GPUS=<comma-separated GPU indices, e.g. 1>}
REPO=${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}
[ -f "$REPO/exp_scripts/deepcoder/eval_deepcoder.py" ] || REPO=/home/yanan/agents/sao-appworld
X=$REPO/exp_scripts
PY=$X/.venv-driver/bin/python
IMAGE=${IMAGE:-reef:sao-76fb540e}
DEEPCODER_DATA=${DEEPCODER_DATA:-/home/yanan/reef-sao/deepcoder-data}
CONCURRENCY_PER_GPU=${CONCURRENCY_PER_GPU:-32}
EVERY=${EVERY:-38}
LIMIT=${LIMIT:-0}
if [ -z "${STEPS:-}" ]; then
  all=$(ls "$RUN_DIR/adapters" | sed -n 's/^step_\([0-9]*\)$/\1/p' | sort -n)
  last=$(echo "$all" | tail -n 1)
  STEPS=$(echo "$all" | awk -v e="$EVERY" -v l="$last" '$1 % e == 0 || $1 == l' | tr '\n' ' ')
fi
BASE=${BASE-1}
mkdir -p "$EVAL"
status() { echo "$(date '+%F %T %Z') $*" | tee -a "$EVAL/STATUS"; }

[ -s "$DEEPCODER_DATA/test.parquet" ] && [ -s "$DEEPCODER_DATA/test_problems.jsonl" ] \
  || { status "failed: $DEEPCODER_DATA lacks test.parquet / test_problems.jsonl"; exit 1; }
for s in $STEPS; do
  [ -f "$RUN_DIR/adapters/step_$s/adapter_model.safetensors" ] || { status "failed: $RUN_DIR/adapters/step_$s missing"; exit 1; }
done
status "order: $([ "$BASE" = 1 ] && echo "base ")$STEPS (run $RUN_DIR, GPUs $GPUS, image $IMAGE)"
for g in ${GPUS//,/ }; do
  used=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits)
  [ "$used" -le 1000 ] || { status "failed: GPU $g is in use ($used MiB)"; exit 1; }
done
loras=""
for s in $STEPS; do loras="$loras s$s=$RUN_DIR/adapters/step_$s"; done
status "setup: starting eval servers"
(cd "$X/math" && IMAGE="$IMAGE" GPUS="$GPUS" LORAS="${loras# }" ./serve_eval.sh) >> "$EVAL/serve.log" 2>&1 \
  || { status "failed: eval servers did not start (serve.log)"; exit 1; }
URLS=$(for g in ${GPUS//,/ }; do printf 'http://127.0.0.1:%s,' $((31000 + g)); done)
URLS=${URLS%,}
NGPU=$(echo "${GPUS//,/ }" | wc -w)

evaluate() {  # label model; eval_deepcoder.py exits 1 when requests failed and resumes on rerun
  for attempt in 1 2 3; do
    DEEPCODER_DATA="$DEEPCODER_DATA" PYTHONPATH="$X/deepcoder" "$PY" -u "$X/deepcoder/eval_deepcoder.py" \
      --urls "$URLS" --model "$2" --label "$1" --out "$EVAL/$1.jsonl" \
      --concurrency $((CONCURRENCY_PER_GPU * NGPU)) --limit "$LIMIT" >> "$EVAL/$1.log" 2>&1 && return 0
    sleep 60
  done
  return 1
}
for model in $([ "$BASE" = 1 ] && echo base) $(for s in $STEPS; do echo "s$s"; done); do
  status "eval: $model"
  evaluate "$model" "$model" || { status "failed: $model eval ($model.log)"; exit 1; }
  status "finished: $model ($("$PY" -c "import json,sys; s=json.load(open(sys.argv[1]))['subsets']; print('; '.join(f'{k}: {v[\"correct\"]}/{v[\"samples\"]}' for k, v in s.items()))" "$EVAL/$model.jsonl.summary.json" 2>&1 | cut -c1-300))"
done
(cd "$X/math" && GPUS="$GPUS" ./serve_eval.sh stop)
status "done: all evaluations finished"
