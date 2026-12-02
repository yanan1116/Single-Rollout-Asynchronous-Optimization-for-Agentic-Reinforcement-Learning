#!/usr/bin/env bash
# Run ON .16. The parameterized form of sftinit_switch_difficulty_dot16.sh (user, 2026-11-05: the warmup-40 run also
# switches to difficulty sampling after epoch 9, as the sftinit-r11 run did). When step TARGET is published, replace
# the run's uniform driver with one that draws tasks by learning signal, on the SAME running stack (weights, optimizer,
# critic, step count unchanged).
#   1. Wait for "sync: step TARGET published" in the running driver's log; the driver then starts batch TARGET+1.
#   2. Stop the old launcher's process group at once (run_appworld.sh, driver, tee, sidecar): the new batch's episodes
#      are seconds old, none is reported. The reef-sao-stack container is not touched.
#   3. Kill the old driver's AppWorld servers by --root (own sessions; left alive they hold ports 7800-7814).
#   4. Start the sidecar and stream_appworld.py --sync --no_think --difficulty_sampling with the old run's settings,
#      SAO_START_DONE=TARGET*15 (batch numbering continues), SAO_BUDGET (the run's total), the old records as the
#      difficulty history, outputs in a new results dir (<tag>-difficulty). launcher.pid then names the new one.
# Required environment: RUN (run root), OLD_TAG (the uniform driver's results tag), VARIANT (SAO_CFG_VARIANT),
# BUDGET (total episodes). Optional: DRIVER_FLAGS, extra stream_appworld.py flags for the new driver (user, 2026-11-06:
# --container_servers --episode_timeout_s N, as the uniform driver had); unset: none, as before.
# Cancel before the switch: touch $RUN/ops/STOP-switch. Log: $RUN/ops/switch.log.
#
#   RUN=... OLD_TAG=... VARIANT=... BUDGET=... setsid nohup bash switch_difficulty_dot16.sh [TARGET] > /dev/null 2>&1 < /dev/null &
set -u
TARGET=${1:-54}
RUN=${RUN:?} OLD_TAG=${OLD_TAG:?} VARIANT=${VARIANT:?} BUDGET=${BUDGET:?}
HERE="$(cd "$(dirname "$0")" && pwd)"; REPRO="$(cd "$HERE/.." && pwd)"
OLD=$REPRO/results/appworld/$OLD_TAG
NEW_TAG=$OLD_TAG-difficulty
OUT=$REPRO/results/appworld/$NEW_TAG
LOG=$RUN/ops/switch.log
log() { echo "$(TZ=America/New_York date '+%F %T %Z') $*" >> "$LOG"; }
# TARGET need not end an epoch (user, 2026-11-05: switch right after the 10 critic-only warmup steps): the DS driver
# draws from all tasks, so the uniform order's partial epoch does not matter.
(( TARGET > 0 )) || { echo "TARGET must be a published step (> 0)" >&2; exit 1; }
(( BUDGET > TARGET * 15 )) || { echo "BUDGET $BUDGET must exceed TARGET*15" >&2; exit 1; }
[ -e "$OUT" ] && { echo "$OUT exists" >&2; exit 1; }
PID=$(cat "$RUN/ops/launcher.pid")
log "waiting for step $TARGET in $OLD/driver.log (launcher $PID); then switching to --difficulty_sampling (budget $BUDGET)"
until grep -q "^sync: step $TARGET published" "$OLD/driver.log" 2>/dev/null; do
  [ -e "$RUN/ops/STOP-switch" ] && { log "STOP-switch found; exiting, training untouched"; exit 0; }
  kill -0 "$PID" 2>/dev/null || { log "launcher $PID exited before step $TARGET; nothing done"; exit 1; }
  last=$(grep -oE "^sync: step [0-9]+" "$OLD/driver.log" 2>/dev/null | tail -1 | awk '{print $3}')
  (( ${last:-0} > TARGET )) && { log "already past step $TARGET (at $last); nothing done"; exit 1; }
  sleep 5
done
kill -TERM -- "-$PID" && log "step $TARGET published; stopped the uniform launcher group $PID"
for _ in $(seq 1 30); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
kill -0 "$PID" 2>/dev/null && { kill -KILL -- "-$PID"; log "launcher group $PID killed"; }
ps -eo pid=,args= | awk '$0 ~ /appworld serve environment/ && $0 ~ /--root \/home\/yanan\/appworld-root( |$)/ {print $1}' \
  | xargs -r kill -9 && log "killed the old driver's AppWorld servers"
# --container_servers: the server containers are not in the launcher's group; remove what the old driver left.
docker ps -aq --filter label=reef-sao-appworld-server | xargs -r docker rm -f > /dev/null && log "removed AppWorld server containers"
reported=$(grep -c "^\[sao " "$OLD/driver.log")
log "old driver reported $reported episodes (expected $((TARGET * 15)))"
docker ps --format '{{.Names}}' | grep -qx reef-sao-stack || { log "reef-sao-stack is not running; NOT restarting"; exit 1; }
curl -sf -m 10 http://127.0.0.1:8900/healthz > /dev/null || { log "reef is not healthy; NOT restarting"; exit 1; }
mkdir -p "$OUT"
cp "$RUN/ops/launcher.pid" "$RUN/ops/launcher.pid.uniform"
export APPWORLD_ROOT=/home/yanan/appworld-root APPWORLD_VENV=/home/yanan/agents/gitlab/tail/appworld/.venv
export CFG=/repro/configs/serve-appworld-qwen35-tp2-$VARIANT.yaml DOCKER_RUNTIME=nvidia IMAGE=reef:sao-76fb540e
export PYTHONPATH=$HERE:$REPRO/vendor REEF_BF16_LOGITS=0 RUN_ROOT=$RUN SAO_CFG_VARIANT=$VARIANT
export SAO_BATCH=15 SAO_BUDGET=$BUDGET SAO_CONTEXT_TOKENS=32768 SAO_IN_FLIGHT=15 SAO_MAX_SAMPLE_TOKENS=32768
# The served model, as run_appworld.sh derives it from the config (its tokenizer counts prompt tokens).
export SAO_MODEL_PATH=/home/yanan/reef-sao/models/$(basename "$(grep -m1 -E '^\s*model-path:' "$REPRO/configs/serve-appworld-qwen35-tp2-$VARIANT.yaml" | awk '{print $2}')")
[ -f "$SAO_MODEL_PATH/config.json" ] || { log "no model at $SAO_MODEL_PATH; NOT restarting"; exit 1; }
export SAO_SCENARIO=sao-appworld SAO_SEED=0 SAO_TEMPERATURE=1.0 SAO_TOP_P=1.0
export SAO_RUN_TAG=$NEW_TAG TAG=$NEW_TAG
export SAO_RECORDS_PATH=$OUT/records.jsonl SAO_EPISODES_PATH=$OUT/episodes.jsonl SAO_PROGRESS_FILE=$OUT/progress.txt
export SAO_START_DONE=$((TARGET * 15)) SAO_DIFFICULTY_HISTORY=$OLD/records.jsonl SAO_DIFFICULTY_LOG=$OUT/difficulty.jsonl
export SIDECAR_ADAPTER_EVERY=1 SIDECAR_FINAL_STEP=90 SIDECAR_FULL_EVERY=30 SIDECAR_LOG=$OUT/sidecar.log
export SIDECAR_HF_DIR=$RUN/state/checkpoints/hf SIDECAR_KEEP_DIR=$RUN/kept-checkpoints
PY=$REPRO/.venv-driver/bin/python
setsid nohup bash -c '
  "$1" -u "$2/deepcoder/sidecar.py" > "$3/sidecar.stdout" 2>&1 &
  SIDECAR=$!; echo "$SIDECAR" > "$3/sidecar.pid"; trap "kill $SIDECAR 2>/dev/null || true" EXIT
  echo "[appworld] attach $(date "+%F %T %Z"): difficulty sampling from step $4 (start_done=$SAO_START_DONE) on the running stack"
  "$1" -u "$5/stream_appworld.py" --sync --no_think --difficulty_sampling $6 2>&1 | tee "$3/driver.log"
  echo "[appworld] driver exited rc=${PIPESTATUS[0]} $(date "+%F %T %Z")"
' _ "$PY" "$REPRO" "$OUT" "$TARGET" "$HERE" "${DRIVER_FLAGS:-}" > "$RUN/ops/launcher-difficulty.log" 2>&1 < /dev/null &
echo $! > "$RUN/ops/launcher.pid"
log "difficulty driver started (launcher $(cat "$RUN/ops/launcher.pid"), results $OUT, flags '${DRIVER_FLAGS:-}'); code: $(sha256sum "$HERE/stream_appworld.py" "$HERE/appworld_container.py" | cut -c1-16 | tr '\n' ' ')"
