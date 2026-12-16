#!/usr/bin/env bash
# Start the Reef stack for one tau2 run, the checkpoint copier and the driver (stream_tau2.py); started by
# tau2/launch.sh, which fixes the host settings and writes the run's config. appworld/run_appworld.sh with the
# benchmark swapped: same image, recipe (finqa/sao_multiturn.py, loaded from /repro/finqa), sidecar and driver shape;
# its own container name and Reef port, so it can share a host with another stack.
#
# Required environment (launch.sh sets it): IMAGE CFG (container path) TAG RUN_ROOT CONTAINER REEF_PORT SAO_BATCH
# SAO_BUDGET SAO_IN_FLIGHT SAO_MAX_SAMPLE_TOKENS; SAO_HOSTED_LLM / SAO_HOSTED_API_BASE name the Qwen3.8 user simulator
# and judges (no GPT model). Optional: STACK_GPUS STACK_MEMORY STACK_SAO_RECIPE.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPRO="$(cd "$HERE/.." && pwd)"
: "${IMAGE:?}" "${CFG:?}" "${TAG:?}" "${RUN_ROOT:?}" "${CONTAINER:?}" "${REEF_PORT:?}" "${SAO_BATCH:?}" "${SAO_BUDGET:?}"
: "${SAO_IN_FLIGHT:?}" "${SAO_MAX_SAMPLE_TOKENS:?}"
STATE_DIR=$RUN_ROOT/state
KEEP_DIR=$RUN_ROOT/kept-checkpoints
PY=$HERE/.venv/bin/python
OUT=$REPRO/results/tau2/$TAG
HOST_CFG="$REPRO/${CFG#/repro/}"
MODEL_DIR=/home/yanan/reef-sao/models/$(basename "$(grep -m1 -E '^\s*model-path:' "$HOST_CFG" | awk '{print $2}')")
export TAU2_DATA_DIR=$HERE/.tau2-d9222900/data
[ -x "$PY" ] || { echo "[tau2] expected $PY (tau2/setup_tau2_venv.sh)" >&2; exit 1; }
[ -f "$TAU2_DATA_DIR/tau2/domains/airline/split_tasks.json" ] || { echo "[tau2] expected the pinned tau2 data at $TAU2_DATA_DIR" >&2; exit 1; }
[ -f "$MODEL_DIR/config.json" ] || { echo "[tau2] expected the model at $MODEL_DIR (start_stack.sh mounts ~/reef-sao/models)" >&2; exit 1; }
[ -e "$STATE_DIR/checkpoints" ] && { echo "[tau2] $STATE_DIR already holds checkpoints; a fresh run needs a fresh RUN_ROOT" >&2; exit 1; }
mkdir -p "$OUT" "$KEEP_DIR"

echo "[tau2] $(date '+%F %T %Z') tag=$TAG image=$IMAGE ($(docker image inspect -f '{{.Id}}' "$IMAGE")) state=$STATE_DIR cfg=$CFG model=$MODEL_DIR container=$CONTAINER port=$REEF_PORT"
NAME="$CONTAINER" STATE_DIR="$STATE_DIR" KEEP_DIR="$KEEP_DIR" CFG="$CFG" EXTRA_PYTHONPATH=/repro/finqa \
  STACK_NETWORK=private STACK_TE_FA2_SM89_HDIM256=1 DOCKER_RUNTIME=${DOCKER_RUNTIME-nvidia} REEF_BF16_LOGITS=0 \
  bash "$REPRO/scripts/start_stack.sh"

for _ in $(seq 1 160); do
  if curl -sf -m 5 "http://127.0.0.1:$REEF_PORT/healthz" >/dev/null 2>&1; then echo "[tau2] reef healthy $(date +%T)"; break; fi
  if ! docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"; then
    echo "[tau2] stack exited during startup; see $STATE_DIR/reef.log" >&2; exit 1
  fi
  sleep 15
done
curl -sf -m 5 "http://127.0.0.1:$REEF_PORT/healthz" >/dev/null || { echo "[tau2] reef never became healthy" >&2; exit 1; }

export PYTHONPATH="$HERE:$REPRO/vendor"
export SAO_SERVICE_URL=http://127.0.0.1:$REEF_PORT REEF_SERVICE_URL=http://127.0.0.1:$REEF_PORT
export SAO_SCENARIO=${SAO_SCENARIO:-sao-tau2}
export SAO_RUN_TAG="$TAG"
export SAO_TEMPERATURE=1.0                        # = rollout-temperature in $CFG (SAO's DIS / PRPO's clip ratio need them equal)
export SAO_TOP_P=1.0
export SAO_CONTEXT_TOKENS=32768                   # = context-length in $CFG
export SAO_MODEL_PATH="$MODEL_DIR"                 # the served model's tokenizer counts prompt tokens
export SAO_SEED=${SAO_SEED:-0}
export SAO_RECORDS_PATH="$OUT/records.jsonl"
export SAO_EPISODES_PATH="$OUT/episodes.jsonl"
export SAO_PROGRESS_FILE="$OUT/progress.txt"
export SIDECAR_CONTAINER="$CONTAINER"
export SIDECAR_HF_DIR="$STATE_DIR/checkpoints/hf"
export SIDECAR_KEEP_DIR="$KEEP_DIR"
export SIDECAR_LOG="$OUT/sidecar.log"
export SIDECAR_ADAPTER_EVERY=1                    # every step's adapter: each is evaluated later
export SIDECAR_FULL_EVERY=0                       # adapter-only checkpoints (reef-checkpoint-adapter-only)
export SIDECAR_FINAL_STEP=$((SAO_BUDGET / SAO_BATCH))

"$REPRO/.venv-driver/bin/python" -u "$REPRO/deepcoder/sidecar.py" > "$OUT/sidecar.stdout" 2>&1 &
SIDECAR=$!
echo "$SIDECAR" > "$OUT/sidecar.pid"
finish() {
  rc=$?
  kill "$SIDECAR" 2>/dev/null || true
  docker logs "$CONTAINER" > "$OUT/docker.log" 2>&1 || true
  curl -sf -m 30 -H "Authorization: Bearer reef-local" "http://127.0.0.1:$REEF_PORT/reef/scenarios/$SAO_SCENARIO/releases" \
    > "$OUT/releases.json" 2>/dev/null || true
  docker stop "$CONTAINER" > /dev/null 2>&1 && echo "[tau2] stack stopped $(date '+%F %T %Z')"
  echo "[tau2] exit=$rc $(date '+%F %T %Z')"
  exit "$rc"
}
trap finish EXIT

echo "[tau2] driver: batch=$SAO_BATCH in_flight=$SAO_IN_FLIGHT budget=$SAO_BUDGET max_sample_tokens=$SAO_MAX_SAMPLE_TOKENS sidecar=$SIDECAR"
"$PY" -u "$HERE/stream_tau2.py" --sync --no_think 2>&1 | tee "$OUT/driver.log"
rc=${PIPESTATUS[0]}
echo "[tau2] driver exited rc=$rc $(date '+%F %T %Z')"
exit "$rc"
