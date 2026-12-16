#!/bin/bash
# Start one SGLang server per GPU inside the Reef image for the tau2 evaluation: math/serve_eval.sh with the tool-call
# parser of the training engine (qwen3_coder; tau2's agent calls the domain tools as native function tools), the
# training context (32,768) and its own container names, so it never stops a math/DeepCoder eval server.
#
#   GPUS=0,1 ./serve_tau2_eval.sh                                  base model only (served name: base)
#   LORAS="s12=/path/step_12 s60=/path/step_60" ./serve_tau2_eval.sh  base + LoRA adapters, unmerged, under those names
#   GPUS=0,1 ./serve_tau2_eval.sh stop                             stop and remove these eval containers
#
# Container names: reef-tau2-eval-gpu<i>; server i listens on PORT_BASE + i (default 31100 + i, host network).
set -euo pipefail
IMAGE=${IMAGE:-reef:sao-76fb540e}
MODEL=${MODEL:-/home/yanan/reef-sao/models/qwen35-4b-851bf6e8-eosfix}
GPUS=${GPUS:-0,1}
PORT_BASE=${PORT_BASE:-31100}
CONTEXT=${CONTEXT:-32768}
LORAS=${LORAS:-}
MAX_LORA_RANK=${MAX_LORA_RANK:-32}

if [ "${1:-}" = stop ]; then
  for gpu in ${GPUS//,/ }; do docker rm -f "reef-tau2-eval-gpu$gpu" >/dev/null 2>&1 || true; done
  exit 0
fi
[ -f "$MODEL/config.json" ] || { echo "missing model $MODEL" >&2; exit 1; }
LORA_ARGS=""
LORA_MOUNTS=()
if [ -n "$LORAS" ]; then
  LORA_ARGS="--enable-lora --max-lora-rank $MAX_LORA_RANK --lora-target-modules all --max-loras-per-batch 4 --lora-paths"
  for pair in $LORAS; do
    [ -f "$(readlink -f "${pair#*=}")/adapter_model.safetensors" ] || { echo "no adapter_model.safetensors in ${pair#*=}" >&2; exit 1; }
    LORA_ARGS="$LORA_ARGS ${pair%%=*}=$(readlink -f "${pair#*=}")"
    LORA_MOUNTS+=(-v "$(readlink -f "${pair#*=}"):$(readlink -f "${pair#*=}"):ro")
  done
fi
for gpu in ${GPUS//,/ }; do
  name="reef-tau2-eval-gpu$gpu"
  port=$((PORT_BASE + gpu))
  docker rm -f "$name" >/dev/null 2>&1 || true
  docker run -d --name "$name" --runtime nvidia --gpus "\"device=$gpu\"" --network host --ipc host --shm-size 16g \
    -e HF_HUB_OFFLINE=1 \
    -v "$MODEL:$MODEL:ro" \
    "${LORA_MOUNTS[@]}" \
    "$IMAGE" \
    python3 -m sglang.launch_server --model-path "$MODEL" --served-model-name base --host 127.0.0.1 --port "$port" \
      --tp 1 --context-length "$CONTEXT" --mem-fraction-static 0.85 --tool-call-parser qwen3_coder $LORA_ARGS >/dev/null
  echo "started $name on port $port"
done
for gpu in ${GPUS//,/ }; do
  port=$((PORT_BASE + gpu))
  for _ in $(seq 1 180); do
    curl -sf --max-time 5 "http://127.0.0.1:$port/v1/models" >/dev/null && { echo "port $port ready"; break; }
    if ! docker ps -q -f "name=^reef-tau2-eval-gpu$gpu$" | grep -q .; then
      echo "reef-tau2-eval-gpu$gpu exited:" >&2; docker logs --tail 40 "reef-tau2-eval-gpu$gpu" >&2; exit 1
    fi
    sleep 5
  done
  curl -sf --max-time 5 "http://127.0.0.1:$port/v1/models" >/dev/null || { echo "port $port never became ready" >&2; exit 1; }
done
