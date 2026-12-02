#!/bin/bash
# Start one SGLang server per GPU inside the Reef image, for evaluation and pool selection (PRPO vs SAO on AIME).
# Run on the training host. The servers use the image's own SGLang, the same engine that serves rollouts during training.
#
#   GPUS=0,1 PORT_BASE=31000 ./serve_eval.sh            base model only
#   LORAS="sao-s20=/path/to/adapter prpo-s20=/path" ./serve_eval.sh   base + LoRA adapters (served under those names)
#   ./serve_eval.sh stop                                stop and remove the eval containers
#
# Container names: reef-math-eval-gpu<i>; server i listens on PORT_BASE + i (host network).
set -euo pipefail
IMAGE=${IMAGE:-reef:sao-76fb540e}  # the repo image (old stack); its SGLang serves the eval
MODEL=${MODEL:-/home/yanan/reef-sao/models/qwen35-4b-851bf6e8-eosfix}   # the training model (start_stack.sh mount)
GPUS=${GPUS:-0,1}
PORT_BASE=${PORT_BASE:-31000}
CONTEXT=${CONTEXT:-20480}
LORAS=${LORAS:-}
MAX_LORA_RANK=${MAX_LORA_RANK:-32}

if [ "${1:-}" = stop ]; then
  for gpu in ${GPUS//,/ }; do docker rm -f "reef-math-eval-gpu$gpu" >/dev/null 2>&1 || true; done
  exit 0
fi

LORA_ARGS=""
LORA_MOUNTS=()
if [ -n "$LORAS" ]; then
  LORA_ARGS="--enable-lora --max-lora-rank $MAX_LORA_RANK --lora-target-modules all --max-loras-per-batch 4 --lora-paths"
  for pair in $LORAS; do
    LORA_ARGS="$LORA_ARGS $pair"
    LORA_MOUNTS+=(-v "${pair#*=}:${pair#*=}:ro")
  done
fi

for gpu in ${GPUS//,/ }; do
  name="reef-math-eval-gpu$gpu"
  port=$((PORT_BASE + gpu))
  docker rm -f "$name" >/dev/null 2>&1 || true
  # HF_HUB_OFFLINE: .24 has no LGE CA certificates, and the model is a local directory.
  docker run -d --name "$name" --runtime nvidia --gpus "\"device=$gpu\"" --network host --ipc host --shm-size 16g \
    -e HF_HUB_OFFLINE=1 \
    -v "$MODEL:$MODEL:ro" \
    "${LORA_MOUNTS[@]}" \
    "$IMAGE" \
    python3 -m sglang.launch_server --model-path "$MODEL" --served-model-name base --host 127.0.0.1 --port "$port" \
      --tp 1 --context-length "$CONTEXT" --mem-fraction-static 0.85 $LORA_ARGS >/dev/null
  echo "started $name on port $port"
done
for gpu in ${GPUS//,/ }; do
  port=$((PORT_BASE + gpu))
  for _ in $(seq 1 180); do
    curl -sf --max-time 5 "http://127.0.0.1:$port/v1/models" >/dev/null && { echo "port $port ready"; break; }
    if ! docker ps -q -f "name=^reef-math-eval-gpu$gpu$" | grep -q .; then
      echo "reef-math-eval-gpu$gpu exited:" >&2; docker logs --tail 40 "reef-math-eval-gpu$gpu" >&2; exit 1
    fi
    sleep 5
  done
done
