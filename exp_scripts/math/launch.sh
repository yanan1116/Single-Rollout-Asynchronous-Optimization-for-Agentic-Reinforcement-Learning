#!/usr/bin/env bash
# SAO on a single-turn benchmark: BENCH=math (default; DeepMath training problems, AIME 2024 + 2025 test with
# eval_run_adapters.sh) or BENCH=deepcoder (set by deepcoder/launch.sh, the DeepCoder entry point; see the BENCH
# block below). MODE=async|sync selects the driver, and nothing else differs between the two modes.
#
#   MODE=async RUN=async-e10 EPOCHS=10 nohup bash math/launch.sh > /dev/null 2>&1 &
#   MODE=sync  RUN=sync-e10  EPOCHS=10 nohup bash math/launch.sh > /dev/null 2>&1 &
#   MODE=sync  RUN=smoke-sync BATCH=8 BUDGET=96 bash math/launch.sh      # 12 steps: 10 warm-up + 2 actor steps
#
#   MODE=async  start_stream.py -> the BENCH's stream.py (math: recipes/sao/examples/imo_answerbench/stream.py,
#               upstream; deepcoder: deepcoder/stream.py): SAO_IN_FLIGHT requests open, generation at most SAO_AHEAD
#               batches ahead of the trained steps; Reef admits samples up to max-staleness (18) versions old.
#   MODE=sync   sync_stream.py: each batch on one weight version, checked against Reef's records, then trained.
# Shared by both modes: the BENCH's config (BATCH replaces its batch size), problem order (SAO_SEED), request
# (stream.py's one_rollout, temperature 1.0, top_p 1.0, MAX_TOKENS, thinking off; math: prompt + "Put your final
# answer within \boxed{}", deepcoder: the rLLM DeepCoder system prompt + the problem), grader (math:
# imo_answerbench harness/grader.py; deepcoder: the rLLM hidden-test verifier, deepcoder/deepcoder_grader.py) and
# report.
#
# The stack is scripts/start_stack.sh (as for AppWorld): Reef serves inside the image, the drivers and the checkpoint
# copier (deepcoder/sidecar.py, which also writes the progress file the async pacer reads) run on the host with
# exp_scripts/.venv-driver (scripts/setup_driver_venv.sh). Every step's adapter is kept: RUN_DIR/adapters/step_<N>.
#
# Settings (environment): MODE, RUN (required); BENCH (math); BATCH (64), EPOCHS (sets BUDGET = EPOCHS x pool rows,
# rounded down to a multiple of BATCH: the last partial batch would never train) or BUDGET (math 3200; deepcoder
# one epoch), IN_FLIGHT (BATCH), MAX_TOKENS (math 6144, deepcoder 12288), SEED (0), AHEAD (1), POOL (the BENCH's
# training pool), IMAGE (reef:sao-76fb540e), RUNS_ROOT (/works/yanan/sao-<BENCH>/runs), MODEL_DIR (the eosfix
# Qwen3.5-4B). DeepCoder only: DEEPCODER_DATA (/home/yanan/reef-sao/deepcoder-data, from deepcoder/setup_data.py),
# DEEPCODER_GRADE_CONCURRENCY (16), GRADER_MAX_AS_GB (16).
# GPU layout (user rule 2026-12-03, every benchmark): MODE=sync runs on ONE GPU, colocated (the BENCH's config with
# training.colocate true and num-gpus-per-node 1, written into the run's serve.yaml; SGLang releases its memory
# while the actor/critic train, which the sync driver never overlaps with generation); MODE=async keeps the
# config's two GPUs (GPU 0 trains, GPU 1 serves). Sync only: GPU (0) is the host GPU index; the stack is named
# reef-sao-stack-gpu<GPU> and publishes Reef on 127.0.0.1:891<GPU> (REEF_PORT), so two sync runs (one per GPU) can
# share the host. STACK_MEMORY (host RAM cap of the container): 160g async, 120g sync (two fit the 250 GB host).
# Recorded in RUN_DIR: launch.env (settings, image ID, sha256 of config, drivers and pool; the exit line), serve.yaml,
# gpu.csv (nvidia-smi every 10 s), driver.log, sidecar.log, records/stream.jsonl, state/ (Reef's stack and reef.log).
set -euo pipefail
MODE=${MODE:?MODE=async|sync}
RUN=${RUN:?RUN=<run name>}
BENCH=${BENCH:-math}
HERE="$(cd "$(dirname "$0")" && pwd)"
REPRO="$(cd "$HERE/.." && pwd)"
# Everything that differs between the benchmarks. The stream file runs under start_stream.py / sync_stream.py
# (SAO_STREAM); SOURCES are hashed into launch.env (paths relative to the repository root).
case "$BENCH" in
  math)
    CFG_SRC=$HERE/configs/math-sao.yaml
    STREAM=$REPRO/../recipes/sao/examples/imo_answerbench/stream.py
    SCENARIO=sao-smoke   # upstream stream.py's scenario
    DEFAULT_POOL=$HERE/data/deepmath_candidates.jsonl
    DEFAULT_MAX_TOKENS=6144
    SOURCES="exp_scripts/math/configs/math-sao.yaml recipes/sao/examples/imo_answerbench/stream.py
      recipes/sao/examples/imo_answerbench/harness/grader.py"
    ;;
  deepcoder)
    DC=$REPRO/deepcoder
    DEEPCODER_DATA=${DEEPCODER_DATA:-/home/yanan/reef-sao/deepcoder-data}
    CFG_SRC=$DC/configs/deepcoder-sao.yaml
    STREAM=$DC/stream.py
    SCENARIO=sao-deepcoder   # deepcoder/stream.py's default
    DEFAULT_POOL=$DEEPCODER_DATA/train_problems.jsonl
    DEFAULT_MAX_TOKENS=12288
    SOURCES="exp_scripts/deepcoder/configs/deepcoder-sao.yaml exp_scripts/deepcoder/stream.py
      exp_scripts/deepcoder/deepcoder_grader.py exp_scripts/deepcoder/check_grader.py
      $(cd "$REPRO/.." && ls exp_scripts/deepcoder/verifier/*.py exp_scripts/deepcoder/verifier/code_utils/*.py | tr '\n' ' ')"
    ;;
  *) echo "BENCH must be math or deepcoder, got $BENCH" >&2; exit 1 ;;
esac
IMAGE=${IMAGE:-reef:sao-76fb540e}
BATCH=${BATCH:-64}
BUDGET=${BUDGET-}
EPOCHS=${EPOCHS-}
IN_FLIGHT=${IN_FLIGHT:-$BATCH}
MAX_TOKENS=${MAX_TOKENS:-$DEFAULT_MAX_TOKENS}
SEED=${SEED:-0}
AHEAD=${AHEAD:-1}
POOL=${POOL:-$DEFAULT_POOL}
RUNS_ROOT=${RUNS_ROOT:-/works/yanan/sao-$BENCH/runs}
MODEL_DIR=${MODEL_DIR:-/home/yanan/reef-sao/models/qwen35-4b-851bf6e8-eosfix}
PY=${DRIVER_VENV:-$REPRO/.venv-driver}/bin/python
RUN_DIR=$RUNS_ROOT/$RUN
CONTAINER=reef-sao-stack   # start_stack.sh's and sidecar.py's default name

case "$MODE" in async) DRIVER=start_stream.py ;; sync) DRIVER=sync_stream.py ;; *) echo "MODE must be async or sync, got $MODE" >&2; exit 1 ;; esac
if [ "$MODE" = sync ]; then
  GPU=${GPU:-0}
  [[ "$GPU" =~ ^[0-9]$ ]] || { echo "GPU must be one host GPU index, got $GPU" >&2; exit 1; }
  CONTAINER=reef-sao-stack-gpu$GPU
  REEF_PORT=${REEF_PORT:-$((8910 + GPU))}
  STACK_GPUS=$GPU
  STACK_MEMORY=${STACK_MEMORY:-120g}
else
  [ -z "${GPU:-}" ] || { echo "MODE=async uses both GPUs; unset GPU" >&2; exit 1; }
  REEF_PORT=8900   # stream.py's URL; the async mode runs it unchanged
  STACK_GPUS=
  STACK_MEMORY=${STACK_MEMORY:-160g}
fi
REEF_URL=http://127.0.0.1:$REEF_PORT
[ -e "$RUN_DIR" ] && { echo "$RUN_DIR exists; pick a new RUN" >&2; exit 1; }
[ -x "$PY" ] || { echo "missing $PY (scripts/setup_driver_venv.sh)" >&2; exit 1; }
[ -f "$MODEL_DIR/config.json" ] || { echo "missing model $MODEL_DIR (scripts/make_eosfix_model_dir.sh)" >&2; exit 1; }
[ "$(basename "$MODEL_DIR")" = "$(basename "$(grep -m1 -E '^\s*model-path:' "$CFG_SRC" | awk '{print $2}')")" ] \
  || { echo "MODEL_DIR $MODEL_DIR is not the config's model-path" >&2; exit 1; }
docker image inspect "$IMAGE" > /dev/null 2>&1 || { echo "image $IMAGE is not on this host" >&2; exit 1; }
[ -s "$POOL" ] || { echo "training pool $POOL is missing or empty" >&2; exit 1; }
POOL_ROWS=$(wc -l < "$POOL")
# The response window: the driver's max_tokens must fit the trainer's response cap.
CFG_RESPONSE=$(grep -m1 -E '^\s*rollout-max-response-len:' "$CFG_SRC" | tr -dc '0-9')
[ "$MAX_TOKENS" -le "$CFG_RESPONSE" ] || { echo "MAX_TOKENS $MAX_TOKENS exceeds the config's rollout-max-response-len $CFG_RESPONSE" >&2; exit 1; }
[ -n "$EPOCHS" ] || [ -n "$BUDGET" ] || case "$BENCH" in math) BUDGET=3200 ;; deepcoder) EPOCHS=1 ;; esac
if [ -n "$EPOCHS" ]; then
  [[ "$EPOCHS" =~ ^[1-9][0-9]*$ ]] || { echo "EPOCHS must be a positive integer, got $EPOCHS" >&2; exit 1; }
  BUDGET=$((EPOCHS * POOL_ROWS / BATCH * BATCH))   # drop_last: a partial last batch would never train
fi
[[ "$BUDGET" =~ ^[1-9][0-9]*$ ]] || { echo "BUDGET must be a positive integer, got $BUDGET" >&2; exit 1; }
if [ "$BENCH" = deepcoder ]; then
  case "$(readlink -f "$DEEPCODER_DATA")/" in /home/yanan/agents/*) echo "DEEPCODER_DATA $DEEPCODER_DATA is on NFS; use local disk" >&2; exit 1 ;; esac
  for f in train.parquet train_problems.jsonl manifest.json; do
    [ -s "$DEEPCODER_DATA/$f" ] || { echo "missing $DEEPCODER_DATA/$f (deepcoder/setup_data.py)" >&2; exit 1; }
  done
fi
[ "$MODE" = async ] || [ $((BUDGET % BATCH)) = 0 ] || { echo "MODE=sync needs BUDGET a multiple of BATCH" >&2; exit 1; }
STEPS=$((BUDGET / BATCH))
docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER" && docker ps --format '{{.Names}}' | grep -qx "$CONTAINER" \
  && { echo "$CONTAINER is running" >&2; exit 1; }
if [ "$MODE" = sync ]; then
  busy=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 1000' | wc -l)
else
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 1000' | wc -l)
fi
[ "$busy" = 0 ] || { echo "$busy GPU(s) already hold memory; refusing to start" >&2; exit 1; }

mkdir -p "$RUN_DIR/state" "$RUN_DIR/kept" "$RUN_DIR/records"
if [ "$BENCH" = deepcoder ]; then
  # The grader before any GPU work: the split's row count, the pool against the parquet, reference solutions
  # graded 1 and wrong programs 0 through the forkserver verifier. Any failure stops the launch.
  DEEPCODER_DATA="$DEEPCODER_DATA" PYTHONPATH="$DC" "$PY" -u "$DC/check_grader.py" --preflight --pool "$POOL" \
    > "$RUN_DIR/grader_preflight.log" 2>&1 \
    || { echo "grader preflight failed; see $RUN_DIR/grader_preflight.log" >&2; exit 1; }
fi
# The run's config: the repository file with BATCH as both batch sizes. state/ is mounted at /var/lib/reef.
sed -e "s/^    batch-size: [0-9]*/    batch-size: $BATCH/" -e "s/^    global_batch_size: [0-9]*/    global_batch_size: $BATCH/" \
  "$CFG_SRC" > "$RUN_DIR/state/serve.yaml"
[ "$(grep -cE "^    (batch-size|global_batch_size): $BATCH( |\$)" "$RUN_DIR/state/serve.yaml")" = 2 ] \
  || { echo "could not set the batch size in serve.yaml" >&2; exit 1; }
if [ "$MODE" = sync ]; then   # one GPU, colocated: the only two lines that change
  sed -i -e 's/^  colocate: false/  colocate: true/' -e 's/^    num-gpus-per-node: "2"/    num-gpus-per-node: "1"/' "$RUN_DIR/state/serve.yaml"
  [ "$(grep -cE '^  colocate: true|^    num-gpus-per-node: "1"' "$RUN_DIR/state/serve.yaml")" = 2 ] \
    || { echo "could not set the single-GPU colocated layout in serve.yaml" >&2; exit 1; }
fi
cp "$RUN_DIR/state/serve.yaml" "$RUN_DIR/serve.yaml"
{
  echo "date=$(TZ=America/New_York date '+%F %T %Z') host=$(hostname)"
  echo "layout=$([ "$MODE" = sync ] && echo "1gpu colocated, host GPU $GPU" || echo "2gpu (train GPU 0, serve GPU 1)") container=$CONTAINER reef=$REEF_URL stack_memory=$STACK_MEMORY"
  echo "bench=$BENCH mode=$MODE driver=$DRIVER run=$RUN batch=$BATCH budget=$BUDGET steps=$STEPS epochs=${EPOCHS:-unset} in_flight=$IN_FLIGHT max_tokens=$MAX_TOKENS seed=$SEED ahead=$AHEAD"
  echo "stream=$STREAM scenario=$SCENARIO config=$CFG_SRC"
  echo "image=$IMAGE id=$(docker image inspect -f '{{.Id}}' "$IMAGE")"
  echo "pool=$POOL rows=$POOL_ROWS sha256=$(sha256sum < "$POOL" | cut -c1-16)"
  if [ "$BENCH" = deepcoder ]; then
    echo "deepcoder_data=$DEEPCODER_DATA manifest sha256=$(sha256sum < "$DEEPCODER_DATA/manifest.json" | cut -c1-16)" \
      "grade_concurrency=${DEEPCODER_GRADE_CONCURRENCY:-16} grader_max_as_gb=${GRADER_MAX_AS_GB:-16}"
  fi
  # SOURCES is a whitespace-separated list of paths without spaces; word splitting is intended.
  (cd "$REPRO/.." && sha256sum exp_scripts/math/start_stream.py exp_scripts/math/sync_stream.py exp_scripts/math/launch.sh \
    $SOURCES exp_scripts/scripts/start_stack.sh exp_scripts/deepcoder/sidecar.py | cut -c1-16,65-)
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
  curl -sf -m 30 -H "Authorization: Bearer reef-local" $REEF_URL/reef/scenarios/$SCENARIO/releases \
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

NAME="$CONTAINER" REEF_PORT="$REEF_PORT" STACK_GPUS="$STACK_GPUS" \
STATE_DIR="$RUN_DIR/state" KEEP_DIR="$RUN_DIR/kept" CFG=/var/lib/reef/serve.yaml IMAGE="$IMAGE" \
  STACK_NETWORK=private STACK_TE_FA2_SM89_HDIM256=1 STACK_MEMORY=$STACK_MEMORY DOCKER_RUNTIME=${DOCKER_RUNTIME-nvidia} \
  NVTE_DEBUG=${NVTE_DEBUG:-1} NVTE_DEBUG_LEVEL=${NVTE_DEBUG_LEVEL:-1} \
  bash "$REPRO/scripts/start_stack.sh" >> "$RUN_DIR/launch.env" 2>&1
for _ in $(seq 1 240); do
  curl -sf -m 5 $REEF_URL/healthz > /dev/null 2>&1 && break
  docker ps --format '{{.Names}}' | grep -qx "$CONTAINER" || { echo "stack exited during startup; see $RUN_DIR/state/reef.log" >> "$RUN_DIR/launch.env"; exit 1; }
  sleep 15
done
curl -sf -m 5 $REEF_URL/healthz > /dev/null || { echo "reef never became healthy" >> "$RUN_DIR/launch.env"; exit 1; }
echo "reef healthy $(TZ=America/New_York date '+%F %T %Z')" >> "$RUN_DIR/launch.env"

export PYTHONPATH="$HERE:$REPRO/vendor"
export SAO_STREAM="$STREAM" SAO_SCENARIO="$SCENARIO"   # start_stream.py checks the scenario against the stream's
if [ "$BENCH" = deepcoder ]; then
  export PYTHONPATH="$HERE:$DC:$REPRO/vendor"
  export DEEPCODER_DATA DEEPCODER_SPLIT=train
  export DEEPCODER_GRADE_CONCURRENCY=${DEEPCODER_GRADE_CONCURRENCY:-16} GRADER_MAX_AS_GB=${GRADER_MAX_AS_GB:-16}
fi
export SAO_PROGRESS_FILE="$RUN_DIR/progress"
export REEF_SERVICE_URL="$REEF_URL" SIDECAR_CONTAINER="$CONTAINER"   # drivers (start_stream.py) and sidecar.py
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
