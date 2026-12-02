#!/usr/bin/env bash
# Run ON .16. Resume a base->SAO DS run (launch_base_ds_dot16.sh) from its latest checkpoint after a crash (user,
# 2026-11-06: "如果训练中途遇到 OOM 那么修复之后 继续训练 从最近的检查点 继续训练下去"). Needs full checkpoints (the
# config without reef-checkpoint-adapter-only, e.g. configs/serve-appworld-qwen35-tp2-warmup40.yaml). Apply the fix
# first; this script only restarts.
#   1. Require: the run's launcher is dead, and the job marker says COMPLETE. A RUNNING marker means the crash hit a
#      training job; a LoRA run then needs its checkpoint root restored from a copy (docs/user-guide/troubleshooting.rst,
#      "A restart fails with ambiguous training job"), so nothing is started.
#   2. Kill leftover AppWorld servers and containers, remove reef-sao-stack, wait for free GPUs.
#   3. Restart the stack on the SAME state dir with launch_16_qwen35_2gpu.sh's settings. Reef restores the last
#      checkpoint and continues the step counter (troubleshooting.rst).
#   4. Read the trained steps S from Reef (training releases) and require S = marker rollout_id + 1.
#   5. Start the sidecar and stream_appworld.py in attach mode, SAO_START_DONE = 15 S, outputs in <tag>-resume<S>:
#      S < SWITCH_STEP: uniform order (the same seeded order, continued), records seeded with the earlier ones, and
#        switch_difficulty_dot16.sh SWITCH_STEP armed again; S >= SWITCH_STEP: --difficulty_sampling with every earlier
#        record (deduplicated) as the history.
# Required environment: RUN (run root), BASE_TAG (the first driver's tag), VARIANT, BUDGET, SWITCH_STEP.
# Optional: DRIVER_FLAGS (default: none), STACK_MEMORY (default 160g), IMAGE (default reef:sao-76fb540e).
# Log: $RUN/ops/resume.log.
#
#   RUN=/works/yanan/reef-sao-appworld-qwen35-tp2-warmup40-ds BASE_TAG=appworld-qwen35-tp2-warmup40-ds-b15-20261106T151238 \
#     VARIANT=warmup40 BUDGET=2700 SWITCH_STEP=60 DRIVER_FLAGS="--container_servers --episode_timeout_s 2400" \
#     setsid nohup bash resume_base_ds_dot16.sh > /dev/null 2>&1 < /dev/null &
set -u
RUN=${RUN:?} BASE_TAG=${BASE_TAG:?} VARIANT=${VARIANT:?} BUDGET=${BUDGET:?} SWITCH_STEP=${SWITCH_STEP:?}
DRIVER_FLAGS=${DRIVER_FLAGS-}
HERE="$(cd "$(dirname "$0")" && pwd)"; REPRO="$(cd "$HERE/.." && pwd)"
RESULTS=$REPRO/results/appworld
STATE=$RUN/state
LOG=$RUN/ops/resume.log
log() { echo "$(TZ=America/New_York date '+%F %T %Z') $*" >> "$LOG"; }
die() { log "$*; nothing resumed"; exit 1; }
[[ " $(hostname -I) " == *" 10.225.68.16 "* ]] || { echo "run this on .16" >&2; exit 1; }
[ -d "$STATE/checkpoints/megatron" ] || die "no Megatron checkpoint under $STATE (adapter-only run?)"
kill -0 "$(cat "$RUN/ops/launcher.pid")" 2>/dev/null && die "launcher $(cat "$RUN/ops/launcher.pid") is still alive"
# The marker and checkpoints are root-owned: read them in a throwaway container.
marker=$(docker run --rm -v "$STATE":/s:ro ubuntu:24.04 cat /s/checkpoints/hf/.reef-latest-job.json) \
  || die "cannot read the job marker"
read -r status rollout < <(python3 -c 'import json,sys; m=json.loads(sys.argv[1]); print(m["status"], m["rollout_id"])' "$marker")
log "job marker: status=$status rollout_id=$rollout"
[ "$status" = COMPLETE ] || die "job marker is $status (crash inside a training job): restore the checkpoint root from a copy first"

ps -eo pid=,args= | awk '$0 ~ /appworld serve environment/ && $0 ~ /--root \/home\/yanan\/appworld-root( |$)/ {print $1}' \
  | xargs -r kill -9 && log "killed leftover AppWorld servers"
docker ps -aq --filter label=reef-sao-appworld-server | xargs -r docker rm -f > /dev/null && log "removed AppWorld server containers"
docker rm -f reef-sao-stack > /dev/null 2>&1 && log "removed the reef-sao-stack container"
busy=2
for _ in $(seq 1 60); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 1000' | wc -l)
  [ "$busy" = 0 ] && break; sleep 10
done
[ "$busy" = 0 ] || die "GPUs still busy"

# Stack settings of launch_16_qwen35_2gpu.sh (LAYOUT=tp2), on the existing state dir.
export IMAGE=${IMAGE:-reef:sao-76fb540e} CFG=/repro/configs/serve-appworld-qwen35-tp2-$VARIANT.yaml
export STACK_NETWORK=private STACK_TE_FA2_SM89_HDIM256=1 STACK_MEMORY=${STACK_MEMORY:-160g} STACK_SAO_ECHO=0
export NVTE_DEBUG=1 NVTE_DEBUG_LEVEL=1 DOCKER_RUNTIME=nvidia REEF_BF16_LOGITS=0
log "restarting the stack on $STATE (image $IMAGE, cfg $CFG, memory $STACK_MEMORY)"
STATE_DIR=$STATE KEEP_DIR=$RUN/kept-checkpoints EXTRA_PYTHONPATH=/repro/finqa bash "$REPRO/scripts/start_stack.sh" >> "$LOG" 2>&1 \
  || die "start_stack.sh failed"
for _ in $(seq 1 160); do
  curl -sf -m 5 http://127.0.0.1:8900/healthz > /dev/null 2>&1 && break
  docker ps --format '{{.Names}}' | grep -qx reef-sao-stack || die "the stack exited during startup (see $STATE/stack/*.log)"
  sleep 15
done
curl -sf -m 5 http://127.0.0.1:8900/healthz > /dev/null || die "reef never became healthy"
steps=$(curl -sf -m 30 -H "Authorization: Bearer reef-local" http://127.0.0.1:8900/reef/scenarios/sao-appworld/releases \
  | python3 -c 'import json,sys; print(sum(1 for r in json.load(sys.stdin)["releases"] if r.get("operation") == "training"))') \
  || die "cannot read the releases"
log "reef healthy; trained steps after restart: $steps (marker rollout_id $rollout)"
(( steps == rollout + 1 )) || die "Reef's step count $steps does not match the marker's rollout $rollout"
(( steps * 15 < BUDGET )) || die "the run already reached its budget"

NEW_TAG=$BASE_TAG-resume$steps
OUT=$RESULTS/$NEW_TAG
[ -e "$OUT" ] && die "$OUT exists"
mkdir -p "$OUT"
# Every earlier episode record of this run, once (a resume's seeded copy repeats lines verbatim).
cat "$RESULTS/$BASE_TAG"*/records.jsonl 2>/dev/null | awk '!seen[$0]++' > "$OUT/history.jsonl"
log "history: $(wc -l < "$OUT/history.jsonl") earlier records"
if (( steps < SWITCH_STEP )); then
  MODE=uniform; FLAGS="--sync --no_think $DRIVER_FLAGS"
  cp "$OUT/history.jsonl" "$OUT/records.jsonl"   # so the re-armed switch sees the whole uniform history
  export SAO_DIFFICULTY_HISTORY=""
else
  MODE=difficulty; FLAGS="--sync --no_think --difficulty_sampling $DRIVER_FLAGS"
  export SAO_DIFFICULTY_HISTORY=$OUT/history.jsonl SAO_DIFFICULTY_LOG=$OUT/difficulty.jsonl
fi
export APPWORLD_ROOT=/home/yanan/appworld-root APPWORLD_VENV=/home/yanan/agents/gitlab/tail/appworld/.venv
export PYTHONPATH=$HERE:$REPRO/vendor RUN_ROOT=$RUN SAO_CFG_VARIANT=$VARIANT
export SAO_BATCH=15 SAO_BUDGET=$BUDGET SAO_CONTEXT_TOKENS=32768 SAO_IN_FLIGHT=15 SAO_MAX_SAMPLE_TOKENS=32768
export SAO_MODEL_PATH=/home/yanan/reef-sao/models/$(basename "$(grep -m1 -E '^\s*model-path:' "$REPRO/configs/serve-appworld-qwen35-tp2-$VARIANT.yaml" | awk '{print $2}')")
export SAO_SCENARIO=sao-appworld SAO_SEED=0 SAO_TEMPERATURE=1.0 SAO_TOP_P=1.0
export SAO_RUN_TAG=$NEW_TAG TAG=$NEW_TAG
export SAO_RECORDS_PATH=$OUT/records.jsonl SAO_EPISODES_PATH=$OUT/episodes.jsonl SAO_PROGRESS_FILE=$OUT/progress.txt
export SAO_START_DONE=$((steps * 15))
export SIDECAR_ADAPTER_EVERY=1 SIDECAR_FINAL_STEP=90 SIDECAR_FULL_EVERY=30 SIDECAR_LOG=$OUT/sidecar.log
export SIDECAR_HF_DIR=$STATE/checkpoints/hf SIDECAR_KEEP_DIR=$RUN/kept-checkpoints
PY=$REPRO/.venv-driver/bin/python
# shellcheck disable=SC2016  # expanded by the inner bash
setsid nohup bash -c '
  "$1" -u "$2/deepcoder/sidecar.py" > "$3/sidecar.stdout" 2>&1 &
  SIDECAR=$!; echo "$SIDECAR" > "$3/sidecar.pid"; trap "kill $SIDECAR 2>/dev/null || true" EXIT
  echo "[appworld] resume $(date "+%F %T %Z"): $4 from step $5 (start_done=$SAO_START_DONE) on the restarted stack"
  "$1" -u "$6/stream_appworld.py" $7 2>&1 | tee "$3/driver.log"
  echo "[appworld] driver exited rc=${PIPESTATUS[0]} $(date "+%F %T %Z")"
' _ "$PY" "$REPRO" "$OUT" "$MODE" "$steps" "$HERE" "$FLAGS" > "$RUN/ops/launcher-$NEW_TAG.log" 2>&1 < /dev/null &
echo $! > "$RUN/ops/launcher.pid"
log "resumed: $MODE driver from step $steps (launcher $(cat "$RUN/ops/launcher.pid"), results $OUT, flags '$FLAGS'); code: $(sha256sum "$HERE/stream_appworld.py" "$HERE/appworld_container.py" | cut -c1-16 | tr '\n' ' ')"
# Host memory every 60 s while the stack lives, as launch_base_ds_dot16.sh does.
setsid nohup bash -c 'while docker ps --format "{{.Names}}" | grep -qx reef-sao-stack; do
  { echo "$(TZ=America/New_York date "+%F %T") $(grep MemAvailable /proc/meminfo)"
    ps -eo rss=,pid=,comm= --sort=-rss | head -5 | awk "{printf \"  %.1f GB pid %s %s\n\", \$1/1048576, \$2, \$3}"; } >> "$1"
  sleep 60; done' _ "$RUN/ops/host-mem.log" > /dev/null 2>&1 < /dev/null &
if [ "$MODE" = uniform ]; then
  RUN=$RUN OLD_TAG=$NEW_TAG VARIANT=$VARIANT BUDGET=$BUDGET DRIVER_FLAGS="$DRIVER_FLAGS" \
    setsid nohup bash "$HERE/switch_difficulty_dot16.sh" "$SWITCH_STEP" > /dev/null 2>&1 < /dev/null &
  log "re-armed switch_difficulty_dot16.sh $SWITCH_STEP (pid $!) on $NEW_TAG"
fi
