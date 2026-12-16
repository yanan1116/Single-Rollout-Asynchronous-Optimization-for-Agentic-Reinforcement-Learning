#!/bin/bash
# Evaluate the base model and a tau2 run's kept adapters on the tau2 test split (100 tasks), one model at a time
# on every GPU in GPUS. Run on the host that holds the adapters, from a copy outside ~/agents (edits here never touch
# a running copy):
#
#   mkdir -p /works/yanan/tau2-eval/<name> && cp run_eval.sh /works/yanan/tau2-eval/<name>/eval.sh
#   ADAPTERS=<dir with step_<N>/adapter_model.safetensors> EVAL=/works/yanan/tau2-eval/<name> GPUS=0,1 \
#     STEPS="12 24 36 48 60" nohup bash /works/yanan/tau2-eval/<name>/eval.sh > /works/yanan/tau2-eval/<name>/eval.log 2>&1 &
#
# A finished run's RUN_ROOT/kept-checkpoints holds the adapters as hf_rollout_<N-1>/hf: link them as step_<N>.
# BASE=0 skips the base. LIMIT=N scores only the first N tasks (a smoke). SPLIT=test (default, 100 tasks) | train
# (178) | "test train" (both, one after the other per model; outputs $EVAL/<model>-<split>/ when SPLIT has two).
# User simulator and judges: the hosted Qwen3.8-27B endpoint (SAO_HOSTED_LLM / SAO_HOSTED_API_BASE, tau2_common.py);
# no GPT model. Output: $EVAL/<model>/episodes.jsonl + result.json, one STATUS line per phase.
set -uo pipefail
ADAPTERS=${ADAPTERS:?ADAPTERS=<directory of step_<N> adapters>}
EVAL=${EVAL:?EVAL=<output directory>}
GPUS=${GPUS:?GPUS=<comma-separated GPU indices>}
REPO=${REPO:-/home/yanan/agents/sao-appworld}
T=$REPO/exp_scripts/tau2
PY=$T/.venv/bin/python
STEPS=${STEPS:-$(ls "$ADAPTERS" | sed -n 's/^step_\([0-9]*\)$/\1/p' | sort -n | tr '\n' ' ')}
BASE=${BASE-1}
LIMIT=${LIMIT:-0}
PORT_BASE=${PORT_BASE:-31100}
export TAU2_DATA_DIR=$T/.tau2-d9222900/data
mkdir -p "$EVAL"
status() { echo "$(TZ=America/New_York date '+%F %T %Z') $*" | tee -a "$EVAL/STATUS"; }
[ -x "$PY" ] || { status "failed: missing $PY (tau2/setup_tau2_venv.sh)"; exit 1; }
SPLIT=${SPLIT:-test}
for sp in $SPLIT; do [ "$sp" = test ] || [ "$sp" = train ] || { status "failed: SPLIT must be test and/or train, got $SPLIT"; exit 1; }; done
loras=""
for s in $STEPS; do
  [ -f "$ADAPTERS/step_$s/adapter_model.safetensors" ] || { status "failed: $ADAPTERS/step_$s missing"; exit 1; }
  loras="$loras s$s=$ADAPTERS/step_$s"
done
for g in ${GPUS//,/ }; do
  used=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits)
  [ "$used" -le 1000 ] || { status "failed: GPU $g is in use ($used MiB)"; exit 1; }
done
status "order: $([ "$BASE" = 1 ] && echo "base ")$STEPS (adapters $ADAPTERS, GPUs $GPUS, tau2 $(cat "$T"/.tau2-*/COMMIT))"
(cd "$T/eval" && GPUS="$GPUS" PORT_BASE="$PORT_BASE" LORAS="${loras# }" bash serve_tau2_eval.sh) >> "$EVAL/serve.log" 2>&1 \
  || { status "failed: eval servers did not start (serve.log)"; exit 1; }
URLS=$(for g in ${GPUS//,/ }; do printf 'http://127.0.0.1:%s,' $((PORT_BASE + g)); done)
for model in $([ "$BASE" = 1 ] && echo base) $(for s in $STEPS; do echo "s$s"; done); do
 for sp in $SPLIT; do
  name=$model; [ "$(echo $SPLIT | wc -w)" = 1 ] || name=$model-$sp
  status "eval: $name (split $sp)"
  PYTHONPATH="$T:$REPO/exp_scripts/vendor" "$PY" -u "$T/eval/eval_tau2.py" --urls "${URLS%,}" --model "$model" \
    --split "$sp" --out "$EVAL/$name" --limit "$LIMIT" >> "$EVAL/$name.log" 2>&1 \
    || { status "failed: $name ($name.log)"; continue; }
  status "finished: $name ($("$PY" -c "import json,sys; o=json.load(open(sys.argv[1]))['overall']; print(f\"SR {o['solved']}/{o['tasks']}, avg reward {o['avg_reward']:.3f}\")" "$EVAL/$name/result.json" 2>&1))"
 done
done
(cd "$T/eval" && GPUS="$GPUS" bash serve_tau2_eval.sh stop)
status "done: all evaluations finished"
