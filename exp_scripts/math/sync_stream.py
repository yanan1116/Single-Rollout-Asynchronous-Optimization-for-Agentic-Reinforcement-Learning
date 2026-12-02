"""Math and DeepCoder driver, MODE=sync: every batch is generated on one weight version, then trained.

MODE=async (start_stream.py) runs the upstream streaming driver, which keeps SAO_IN_FLIGHT requests open and lets
generation run ahead of training by up to SAO_AHEAD batches. This driver instead does, for step k:

  1. wait until k training releases exist and the newest one is the current release;
  2. send the step's SAO_BATCH problems at once, and retry failed ones until all have a score;
  3. Reef trains the batch (recipe batch-size = SAO_BATCH), and the loop goes back to 1 for step k + 1.

Nothing is generated while a step trains. The driver checks each batch against Reef's own records, not against its
own view of the release chain: Reef can mark a release current before SGLang has loaded its LoRA weights, so a
request can still be served by the previous weights (the "lag-1" race measured on a newer Reef, 2026-11-30). Every
rollout's agent record names the runtime load that served it; all rollouts of batch k must share one runtime load,
and for k > 0 it must be the current release's load and differ from the load of batch k - 1. A batch that fails the
check stops the run.

Everything else is the async mode's code, so the two modes differ only in this loop: the problem order
(problem_order with SAO_SEED), the request (one_rollout: prompt, temperature 1.0, SAO_MAX_TOKENS), the grader, the
report and the records file all come from stream.py itself, loaded with runpy and not run. start_stream.py adds the
engine wait, thinking off and the retry of refused bindings, and picks the stream file (SAO_STREAM: upstream's
imo_answerbench/stream.py for math, deepcoder/stream.py for DeepCoder). The Reef config is the same file in both
modes.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import start_stream  # importing it also installs thinking off and the refused-binding retry
from reef_client import ReefClient

BATCH_TIMEOUT_S = 7200  # generation of one batch, retries included
TRAIN_TIMEOUT_S = 7200  # one training step and the publication of its release
POLL_S = 10


def get_json(path: str) -> dict:
    request = urllib.request.Request(f"{start_stream.SERVICE_URL}{path}",
                                     headers={"Authorization": f"Bearer {start_stream.TOKEN}"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())


def wait_for_weights(stream: dict, step: int) -> str | None:
    """Block until exactly ``step`` training releases exist and the newest is current.

    Returns that release's runtime load ID, or None for the base weights and for a release that names none.
    """
    deadline = time.time() + TRAIN_TIMEOUT_S
    while True:
        rows = stream["releases"]() or []  # this Reef lists the newest first; order by time, not by position
        training = sorted((row for row in rows if row.get("operation") == "training"),
                          key=lambda row: float(row["recorded_at"]))
        if len(training) > step:
            raise SystemExit(f"sync_stream: {len(training)} training steps committed before batch {step} was generated")
        if step == 0 and rows:
            return None  # the base weights; batch 0 is checked for one shared load only
        if len(training) == step and training[-1].get("current") and not training[-1].get("pending"):
            load = training[-1].get("runtime_load_id")  # only live-weight releases carry one
            return str(load) if load else None
        if time.time() > deadline:
            raise SystemExit(f"sync_stream: step {step} weights not current within {TRAIN_TIMEOUT_S}s "
                             f"({len(training)} training releases)")
        time.sleep(POLL_S)


def served_load(agent_record_id: str) -> str:
    """The runtime load that served this record, as Reef recorded it."""
    payload = get_json(f"/reef/scenarios/{start_stream.SCENARIO}/records/{agent_record_id}")["payload"]
    training = (payload.get("response") or {}).get("training") or {}
    spans = training.get("runtime_load_spans") or payload.get("runtime_load_spans") or []
    loads = {str(span["runtime_load_id"]) for span in spans}
    recorded = payload.get("runtime_load_id") or training.get("runtime_load_id")
    if recorded:
        loads.add(str(recorded))
    if len(loads) != 1:
        raise SystemExit(f"sync_stream: record {agent_record_id} names {len(loads)} runtime loads: {sorted(loads)}")
    return loads.pop()


def generate_batch(stream: dict, client: ReefClient, model: str, problems: list[dict], first_position: int) -> list[dict]:
    """One scored and reported rollout per problem; a failed problem is sent again after FAILURE_PAUSE_S."""
    deadline = time.time() + BATCH_TIMEOUT_S
    todo = list(enumerate(problems, start=first_position))
    records: list[dict] = []
    with ThreadPoolExecutor(max_workers=len(problems)) as pool:
        while todo:
            futures = {pool.submit(stream["one_rollout"], client, model, problem, position): (position, problem)
                       for position, problem in todo}
            todo = []
            for future in as_completed(futures):
                try:
                    records.append(future.result())
                except stream["ROLLOUT_FAILURES"] as error:
                    print(f"rollout failed: {type(error).__name__}: {error}", flush=True)
                    todo.append(futures[future])
            if todo:
                if time.time() > deadline:
                    raise SystemExit(f"sync_stream: {len(todo)} rollouts still failing after {BATCH_TIMEOUT_S}s")
                time.sleep(stream["FAILURE_PAUSE_S"])
    return records


def main() -> None:
    stream = start_stream.load_stream()
    budget, batch = stream["BUDGET"], stream["BATCH"]
    if batch < 1 or budget % batch:
        raise SystemExit(f"sync_stream: SAO_BUDGET {budget} must be a positive multiple of SAO_BATCH {batch}")
    steps = budget // batch
    order = stream["problem_order"](stream["load_problems"](), budget)
    start_stream.wait_for_engine()
    client = ReefClient(stream["SERVICE_URL"], token=stream["TOKEN"], timeout_s=7200)
    model = os.environ.get("SAO_MODEL_NAME", "reef")  # stream.py's default
    print(f"sync_stream: {steps} steps of {batch} rollouts, max_tokens={stream['MAX_TOKENS']}", flush=True)
    previous_load = None
    for step in range(steps):
        expected_load = wait_for_weights(stream, step)
        started = time.time()
        records = generate_batch(stream, client, model, order[step * batch:(step + 1) * batch], step * batch)
        loads = {served_load(record["agent_record_id"]) for record in records}
        if len(loads) != 1:
            raise SystemExit(f"sync_stream: batch {step} was served by {len(loads)} runtime loads: {sorted(loads)}")
        load = loads.pop()
        if expected_load is not None and load != expected_load:
            raise SystemExit(f"sync_stream: batch {step} served by {load}, the current release is {expected_load}")
        if load == previous_load:
            raise SystemExit(f"sync_stream: batch {step} served by the previous batch's weights {load}")
        previous_load = load
        mean_reward = sum(r["score"] for r in records) / len(records)
        print(f"sync_stream: batch {step} on load {load}: {len(records)} rollouts, mean reward {mean_reward:.3f}, "
              f"{time.time() - started:.0f}s", flush=True)
    stream["wait_for_training"](steps)


if __name__ == "__main__":
    main()
