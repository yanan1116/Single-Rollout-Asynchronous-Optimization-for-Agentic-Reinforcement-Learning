"""Math and DeepCoder driver, MODE=async: wait until Reef's inference engine answers, then run a streaming driver.

The streaming driver is SAO_STREAM, executed here with runpy on the host (math/launch.sh). Its default is the
upstream recipes/sao/examples/imo_answerbench/stream.py, unmodified (math); deepcoder/launch.sh sets
deepcoder/stream.py (upstream's driver with the DeepCoder prompt and grader). SAO_SCENARIO (default sao-smoke,
upstream's) must name the stream's own SCENARIO; the wrapper checks it before it starts. Three additions wrap the
stream, all through the ReefClient class that stream.py imports:

1. Thinking off. Qwen3.5's chat template thinks by default; every inference request gets
   chat_template_kwargs {"enable_thinking": false}, as the AppWorld driver's --no_think and math/eval_math.py.
2. Retry of refused bindings. Reef can activate a new version before SGLang has loaded its LoRA weights;
   requests for it get 503 "the engine refused the selected binding" until the load completes. Such a request
   generated nothing, so the wrapper sends it again for at most BINDING_RETRY_S.
3. Engine wait. Reef's /healthz answers while the SGLang engine may still be loading, and stream.py stops after 24
   failed rollouts in a row. The wrapper sends one 1-token request until it succeeds (it is never reported, so it
   never trains), then starts stream.py.

Pacing: stream.py keeps at most SAO_AHEAD batches generated beyond the trained steps, which it reads from
SAO_PROGRESS_FILE. The checkpoint copier (deepcoder/sidecar.py, started by launch.sh) writes that file: the count of
the scenario's training releases. stream.py's own drain waits for BUDGET // SAO_BATCH training releases.

math/sync_stream.py (MODE=sync) imports this module for the same three additions.
"""

from __future__ import annotations

import os
import runpy
import sys
import time
from pathlib import Path

from reef_client import ReefClient, ReefClientError

DEFAULT_SERVICE_URL = "http://127.0.0.1:8900"  # stream.py's constant
# REEF_SERVICE_URL (launch.sh sets it for MODE=sync): another Reef port, for a second single-GPU stack on the host.
# stream.py hard-codes its URL, so load_stream() rewrites it in the stream's globals (sync mode calls the stream's
# functions); the async mode runs stream.py as __main__ and needs the default URL. Unset: as before.
SERVICE_URL = os.environ.get("REEF_SERVICE_URL", DEFAULT_SERVICE_URL)
TOKEN = "reef-local"
SCENARIO = os.environ.get("SAO_SCENARIO", "sao-smoke")
READY_TIMEOUT_S = 3600
UPSTREAM_STREAM = Path(__file__).resolve().parents[2] / "recipes" / "sao" / "examples" / "imo_answerbench" / "stream.py"
STREAM = Path(os.environ.get("SAO_STREAM") or UPSTREAM_STREAM).resolve()
BINDING_RETRY_S = 900
BINDING_RETRY_PAUSE_S = 5
REFUSED_BINDING = "the engine refused the selected binding"
CHAT_TEMPLATE_KWARGS = {"enable_thinking": False}

send_inference = ReefClient.inference_with_record


def inference_without_thinking(self, scenario, path, payload, *args, **kwargs):
    payload = {**payload, "chat_template_kwargs": CHAT_TEMPLATE_KWARGS}
    deadline = time.time() + BINDING_RETRY_S
    while True:
        try:
            return send_inference(self, scenario, path, payload, *args, **kwargs)
        except ReefClientError as error:
            if error.status != 503 or REFUSED_BINDING not in error.body or time.time() > deadline:
                raise
            time.sleep(BINDING_RETRY_PAUSE_S)


ReefClient.inference_with_record = inference_without_thinking  # stream.py imports this same class


def wait_for_engine() -> None:
    client = ReefClient(SERVICE_URL, token=TOKEN, timeout_s=300)
    deadline = time.time() + READY_TIMEOUT_S
    while True:
        try:
            client.inference_with_record(
                SCENARIO,
                "/v1/chat/completions",
                {"model": "reef", "messages": [{"role": "user", "content": "1+1="}], "max_tokens": 1},
            )
            print("start_stream: the inference engine answers", flush=True)
            return
        except (ReefClientError, OSError) as error:
            if time.time() > deadline:
                raise SystemExit(f"start_stream: no inference answer within {READY_TIMEOUT_S}s: {error}")
            time.sleep(15)


def load_stream() -> dict:
    """stream.py's globals (its functions and constants), without running its main()."""
    if not STREAM.is_file():
        raise SystemExit(f"start_stream: {STREAM} not found")
    sys.path.insert(0, str(STREAM.parent))  # stream.py imports its grader from its own directory
    stream = runpy.run_path(str(STREAM), run_name="stream")
    if SERVICE_URL != stream["SERVICE_URL"]:
        stream["one_rollout"].__globals__["SERVICE_URL"] = SERVICE_URL  # the namespace every stream function reads
        stream["SERVICE_URL"] = SERVICE_URL
    if stream["SCENARIO"] != SCENARIO:
        raise SystemExit(f"start_stream: {STREAM} reports to scenario {stream['SCENARIO']!r}, "
                         f"SAO_SCENARIO is {SCENARIO!r}")
    return stream


if __name__ == "__main__":
    if not os.environ.get("SAO_PROGRESS_FILE"):
        raise SystemExit("start_stream: SAO_PROGRESS_FILE is not set; stream.py would not pace generation")
    if SERVICE_URL != DEFAULT_SERVICE_URL:
        raise SystemExit(f"start_stream: the async mode runs stream.py as is, on {DEFAULT_SERVICE_URL}; "
                         f"REEF_SERVICE_URL={SERVICE_URL} is for MODE=sync")
    load_stream()  # the scenario check; the run below executes the file again as __main__
    print(f"start_stream: stream {STREAM}, scenario {SCENARIO}", flush=True)
    wait_for_engine()
    sys.argv = [str(STREAM)]
    runpy.run_path(str(STREAM), run_name="__main__")
