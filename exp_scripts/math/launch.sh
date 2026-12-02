#!/usr/bin/env bash
# SAO on math (DeepMath training problems; AIME 2024 + 2025 test with eval_run_adapters.sh). One entry point:
# MODE=async|sync selects the driver, and nothing else differs between the two modes.
#
#   MODE=async RUN=async-e10 EPOCHS=10 nohup bash math/launch.sh > /dev/null 2>&1 &
#   MODE=sync  RUN=sync-e10  EPOCHS=10 nohup bash math/launch.sh > /dev/null 2>&1 &
#   MODE=sync  RUN=smoke-sync BATCH=8 BUDGET=96 bash math/launch.sh      # 12 steps: 10 warm-up + 2 actor steps
#
#   MODE=async  start_stream.py -> recipes/sao/examples/imo_answerbench/stream.py (upstream): SAO_IN_FLIGHT requests
#               open, generation at most SAO_AHEAD batches ahead of the trained steps; Reef admits samples up to
#               max-staleness (2) versions old.
#   MODE=sync   sync_stream.py: each batch on one weight version, checked against Reef's records, then trained.
# Shared by both: config configs/math-sao.yaml (BATCH replaces its batch size), problem order (SAO_SEED), request
# (stream.py's one_rollout: prompt + "Put your final answer within \boxed{}", temperature 1.0, top_p 1.0,
# MAX_TOKENS, thinking off), grader (imo_answerbench harness/grader.py) and report.
#
# The stack is scripts/start_stack.sh (as for AppWorld): Reef serves inside the image, the drivers and the checkpoint
# copier (deepcoder/sidecar.py, which also writes the progress file the async pacer reads) run on the host with
# exp_scripts/.venv-driver (scripts/setup_driver_venv.sh). Every step's adapter is kept: RUN_DIR/adapters/step_<N>.
#
# Settings (environment): MODE, RUN (required); BATCH (64), EPOCHS (sets BUDGET = EPOCHS x pool rows) or BUDGET (3200),
# IN_FLIGHT (BATCH), MAX_TOKENS (6144), SEED (0), AHEAD (1), POOL (data/deepmath_candidates.jsonl), IMAGE
# (reef:sao-76fb540e), RUNS_ROOT (/works/yanan/sao-math/runs), MODEL_DIR (the eosfix Qwen3.5-4B).
# Recorded in RUN_DIR: launch.env (settings, image ID, sha256 of config, drivers and pool; the exit line), serve.yaml,
# gpu.csv (nvidia-smi every 10 s), driver.log, sidecar.log, records/stream.jsonl, state/ (Reef's stack and reef.log).
set -euo pipefail
MODE=${MODE:?MODE=async|sync}
RUN=${RUN:?RUN=<run name>}
HERE="$(cd "$(dirname "$0")" && pwd)"
REPRO="$(cd "$HERE/.." && pwd)"
IMAGE=${IMAGE:-reef:sao-76fb540e}
BATCH=${BATCH:-64}
BUDGET=${BUDGET:-3200}
EPOCHS=${EPOCHS-}
IN_FLIGHT=${IN_FLIGHT:-$BATCH}
MAX_TOKENS=${MAX_TOKENS:-6144}
SEED=${SEED:-0}
AHEAD=${AHEAD:-1}
POOL=${POOL:-$HERE/data/deepmath_candidates.jsonl}
RUNS_ROOT=${RUNS_ROOT:-/works/yanan/sao-math/runs}
MODEL_DIR=${MODEL_DIR:-/home/yanan/reef-sao/models/qwen35-4b-851bf6e8-eosfix}
PY=${DRIVER_VENV:-$REPRO/.venv-driver}/bin/python
RUN_DIR=$RUNS_ROOT/$RUN
CONTAINER=reef-sao-stack   # start_stack.sh's and sidecar.py's default name

case "$MODE" in async) DRIVER=start_stream.py ;; sync) DRIVER=sync_stream.py ;; *) echo "MODE must be async or sync, got $MODE" >&2; exit 1 ;; esac
[ -e "$RUN_DIR" ] && { echo "$RUN_DIR exists; pick a new RUN" >&2; exit 1; }
[ -x "$PY" ] || { echo "missing $PY (scripts/setup_driver_venv.sh)" >&2; exit 1; }
[ -f "$MODEL_DIR/config.json" ] || { echo "missing model $MODEL_DIR (scripts/make_eosfix_model_dir.sh)" >&2; exit 1; }
[ "$(basename "$MODEL_DIR")" = "$(basename "$(grep -m1 -E '^\s*model-path:' "$HERE/configs/math-sao.yaml" | awk '{print $2}')")" ] \
  || { echo "MODEL_DIR $MODEL_DIR is not the config's model-path" >&2; exit 1; }
docker image inspect "$IMAGE" > /dev/null 2>&1 || { echo "image $IMAGE is not on this host" >&2; exit 1; }
[ -s "$POOL" ] || { echo "training pool $POOL is missing or empty" >&2; exit 1; }
POOL_ROWS=$(wc -l < "$POOL")
if [ -n "$EPOCHS" ]; then
  [[ "$EPOCHS" =~ ^[1-9][0-9]*$ ]] || { echo "EPOCHS must be a positive integer, got $EPOCHS" >&2; exit 1; }
  BUDGET=$((EPOCHS * POOL_ROWS))
fi
[ "$MODE" = async ] || [ $((BUDGET % BATCH)) = 0 ] || { echo "MODE=sync needs BUDGET a multiple of BATCH" >&2; exit 1; }
STEPS=$((BUDGET / BATCH))
docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER" && docker ps --format '{{.Names}}' | grep -qx "$CONTAINER" \
  && { echo "$CONTAINER is running; one stack per host" >&2; exit 1; }
busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 1000' | wc -l)
[ "$busy" = 0 ] || { echo "$busy GPU(s) already hold memory; refusing to start" >&2; exit 1; }

mkdir -p "$RUN_DIR/state" "$RUN_DIR/kept" "$RUN_DIR/records"
# The run's config: the repository file with BATCH as both batch sizes. state/ is mounted at /var/lib/reef.
sed -e "s/^    batch-size: [0-9]*/    batch-size: $BATCH/" -e "s/^    global_batch_size: [0-9]*/    global_batch_size: $BATCH/" \
  "$HERE/configs/math-sao.yaml" > "$RUN_DIR/state/serve.yaml"
[ "$(grep -cE "^    (batch-size|global_batch_size): $BATCH( |\$)" "$RUN_DIR/state/serve.yaml")" = 2 ] \
  || { echo "could not set the batch size in serve.yaml" >&2; exit 1; }
cp "$RUN_DIR/state/serve.yaml" "$RUN_DIR/serve.yaml"
STREAM="$REPRO/../recipes/sao/examples/imo_answerbench/stream.py"
{
  echo "date=$(TZ=America/New_York date '+%F %T %Z') host=$(hostname)"
  echo "mode=$MODE driver=$DRIVER run=$RUN batch=$BATCH budget=$BUDGET steps=$STEPS epochs=${EPOCHS:-unset} in_flight=$IN_FLIGHT max_tokens=$MAX_TOKENS seed=$SEED ahead=$AHEAD"
  echo "image=$IMAGE id=$(docker image inspect -f '{{.Id}}' "$IMAGE")"
  echo "pool=$POOL rows=$POOL_ROWS sha256=$(sha256sum < "$POOL" | cut -c1-16)"
  (cd "$REPRO/.." && sha256sum exp_scripts/math/configs/math-sao.yaml exp_scripts/math/start_stream.py exp_scripts/math/sync_stream.py \
    recipes/sao/examples/imo_answerbench/stream.py recipes/sao/examples/imo_answerbench/harness/grader.py \
    exp_scripts/scripts/start_stack.sh exp_scripts/deepcoder/sidecar.py | cut -c1-16,65-)
  echo "serve.yaml sha256=$(sha256sum < "$RUN_DIR/serve.yaml" | cut -c1-16)"
} > "$RUN_DIR/launch.env"

nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv,nounits -l 10 > "$RUN_DIR/gpu.csv" &
MONITOR=$!
SIDECAR=
finish() {
  rc=$?
  [ -n "$SIDECAR" ] && kill "$SIDECAR" 2>/dev/null
  kill "$MONITOR" 2>/dev/null
  docker logs "$CONTAINER" > "$RUN_DIR/docker.log" 2>&1 || true
  # The release chain (each training release with its time and runtime load), for summarize_run.py.
  curl -sf -m 30 -H "Authorization: Bearer reef-local" http://127.0.0.1:8900/reef/scenarios/sao-smoke/releases \
    > "$RUN_DIR/releases.json" 2>/dev/null || true
  docker stop "$CONTAINER" > /dev/null 2>&1 && echo "stack stopped $(TZ=America/New_York date '+%F %T %Z')" >> "$RUN_DIR/launch.env"
  # adapters/step_<N>: the layout eval_run_adapters.sh and adapter_check.py read (sidecar: hf_rollout_<N-1>/hf).
  mkdir -p "$RUN_DIR/adapters"
  for d in "$RUN_DIR"/kept/adapters/hf_rollout_*/hf; do
    [ -d "$d" ] || continue
    id=$(basename "$(dirname "$d")"); id=$((10#${id#hf_rollout_}))
    ln -sfn "$d" "$RUN_DIR/adapters/step_$((id + 1))"
  done
  echo "adapters kept: $(ls "$RUN_DIR/adapters" | wc -l) of $STEPS steps" >> "$RUN_DIR/launch.env"
  echo "exit=$rc at $(TZ=America/New_York date '+%F %T %Z')" >> "$RUN_DIR/launch.env"
  exit "$rc"
}
trap finish EXIT

STATE_DIR="$RUN_DIR/state" KEEP_DIR="$RUN_DIR/kept" CFG=/var/lib/reef/serve.yaml IMAGE="$IMAGE" \
  STACK_NETWORK=private STACK_TE_FA2_SM89_HDIM256=1 STACK_MEMORY=${STACK_MEMORY:-160g} DOCKER_RUNTIME=${DOCKER_RUNTIME-nvidia} \
  NVTE_DEBUG=${NVTE_DEBUG:-1} NVTE_DEBUG_LEVEL=${NVTE_DEBUG_LEVEL:-1} \
  bash "$REPRO/scripts/start_stack.sh" >> "$RUN_DIR/launch.env" 2>&1
for _ in $(seq 1 240); do
  curl -sf -m 5 http://127.0.0.1:8900/healthz > /dev/null 2>&1 && break
  docker ps --format '{{.Names}}' | grep -qx "$CONTAINER" || { echo "stack exited during startup; see $RUN_DIR/state/reef.log" >> "$RUN_DIR/launch.env"; exit 1; }
  sleep 15
done
curl -sf -m 5 http://127.0.0.1:8900/healthz > /dev/null || { echo "reef never became healthy" >> "$RUN_DIR/launch.env"; exit 1; }
echo "reef healthy $(TZ=America/New_York date '+%F %T %Z')" >> "$RUN_DIR/launch.env"

export PYTHONPATH="$HERE:$REPRO/vendor"
export SAO_SCENARIO=sao-smoke   # stream.py's scenario
export SAO_PROGRESS_FILE="$RUN_DIR/progress"
SIDECAR_HF_DIR="$RUN_DIR/state/checkpoints/hf" SIDECAR_KEEP_DIR="$RUN_DIR/kept" SIDECAR_LOG="$RUN_DIR/sidecar.log" \
  SIDECAR_FULL_EVERY=0 SIDECAR_ADAPTER_EVERY=1 SIDECAR_FINAL_STEP="$STEPS" \
  "$PY" -u "$REPRO/deepcoder/sidecar.py" > "$RUN_DIR/sidecar.stdout" 2>&1 &
SIDECAR=$!

SAO_PROBLEMS="$POOL" SAO_BATCH="$BATCH" SAO_BUDGET="$BUDGET" SAO_IN_FLIGHT="$IN_FLIGHT" SAO_MAX_TOKENS="$MAX_TOKENS" \
  SAO_SEED="$SEED" SAO_AHEAD="$AHEAD" SAO_RECORDS_PATH="$RUN_DIR/records/stream.jsonl" \
  "$PY" -u "$HERE/$DRIVER" > "$RUN_DIR/driver.log" 2>&1
echo "driver exited 0 $(TZ=America/New_York date '+%F %T %Z')" >> "$RUN_DIR/launch.env"
# Give the copier time to keep the last step's adapter before the stack stops.
for _ in $(seq 1 60); do
  [ "$(ls -d "$RUN_DIR"/kept/adapters/hf_rollout_* 2>/dev/null | wc -l)" -ge "$STEPS" ] && break
  sleep 10
done
