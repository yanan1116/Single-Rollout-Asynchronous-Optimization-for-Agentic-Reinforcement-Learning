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

GRPO (SAO_GROUP_SIZE G > 1, launch.sh ALGO=grpo; DeepCoder only, user 2026-12-11): each step takes SAO_BATCH / G
problems from the order and runs each G times (stream.py's one_rollout with report=False). When the whole batch is
graded and its runtime load checked, every rollout is reported with its group-normalized advantage
(r - mean) / (std + 1e-6) (population std over the problem's G rewards) as the score; the trainer's
--sao-advantage grpo uses the reported score as the advantage. The order holds SAO_BUDGET / G problems. A group whose
G rewards are equal reports G zeros. G = 1 (unset) is the earlier behavior.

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
GROUP_SIZE = int(os.environ.get("SAO_GROUP_SIZE", "1"))  # GRPO rollouts per problem; 1 = one rollout, reported as graded
GROUP_STD_EPSILON = 1e-6  # = recipes/sao/slime/objective.py PRPO_REWARD_STD_EPSILON
REPORT_ATTEMPTS = 5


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


def group_advantages(rewards: list[float]) -> list[float]:
    """GRPO's advantage per rollout: (r_i - mean) / (std + 1e-6) over the problem's group, population std."""
    mean = sum(rewards) / len(rewards)
    std = (sum((reward - mean) ** 2 for reward in rewards) / len(rewards)) ** 0.5
    return [(reward - mean) / (std + GROUP_STD_EPSILON) for reward in rewards]


def report_groups(stream: dict, client: ReefClient, records: list[dict], step: int) -> None:
    """Report every rollout of the batch with its group's advantage as the score, then append the records."""
    groups: dict[int, list[dict]] = {}  # positions g*G .. g*G+G-1 are one problem's group
    for record in records:
        groups.setdefault(record["position"] // GROUP_SIZE, []).append(record)
    for members in groups.values():
        problem_idx = members[0]["problem_idx"]
        if len(members) != GROUP_SIZE or any(member["problem_idx"] != problem_idx for member in members):
            raise SystemExit(f"sync_stream: batch {step} group of problem {problem_idx} is not {GROUP_SIZE} rollouts of it")
        rewards = [member["score"] for member in members]
        for member, advantage in zip(members, group_advantages(rewards)):
            for attempt in range(1, REPORT_ATTEMPTS + 1):
                try:
                    client.report(stream["SCENARIO"], {"score": advantage, "references": [member["agent_record_id"]]},
                                  recipe=stream["RECIPE"])
                    break
                except stream["ROLLOUT_FAILURES"] as error:
                    if attempt == REPORT_ATTEMPTS:
                        raise SystemExit(f"sync_stream: report of {member['agent_record_id']} failed: {error}")
                    print(f"report failed ({attempt}/{REPORT_ATTEMPTS}): {type(error).__name__}: {error}", flush=True)
                    time.sleep(stream["FAILURE_PAUSE_S"])
            member.update(advantage=advantage, group_rewards=rewards, step=step)
        print(f"[group {step}:{problem_idx}] rewards={rewards} mean={sum(rewards) / len(rewards):.3f}", flush=True)
    with stream["records_lock"]:
        stream["RECORDS_PATH"].parent.mkdir(parents=True, exist_ok=True)
        with open(stream["RECORDS_PATH"], "a") as out:
            for record in records:
                out.write(json.dumps(record) + "\n")


def generate_batch(stream: dict, client: ReefClient, model: str, problems: list[dict], first_position: int) -> list[dict]:
    """One scored rollout per entry of ``problems`` (a problem appears GROUP_SIZE times in group mode); a failed
    rollout is sent again after FAILURE_PAUSE_S. Each rollout is reported as graded, except in group mode."""
    deadline = time.time() + BATCH_TIMEOUT_S
    todo = list(enumerate(problems, start=first_position))
    records: list[dict] = []
    kwargs = {"report": False} if GROUP_SIZE > 1 else {}
    with ThreadPoolExecutor(max_workers=len(problems)) as pool:
        while todo:
            futures = {pool.submit(stream["one_rollout"], client, model, problem, position, **kwargs): (position, problem)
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
    if GROUP_SIZE < 1 or batch % GROUP_SIZE:
        raise SystemExit(f"sync_stream: SAO_BATCH {batch} must be a multiple of SAO_GROUP_SIZE {GROUP_SIZE}")
    problems_per_step = batch // GROUP_SIZE
    order = stream["problem_order"](stream["load_problems"](), budget // GROUP_SIZE)
    start_stream.wait_for_engine()
    client = ReefClient(stream["SERVICE_URL"], token=stream["TOKEN"], timeout_s=7200)
    model = os.environ.get("SAO_MODEL_NAME", "reef")  # stream.py's default
    print(f"sync_stream: {steps} steps of {batch} rollouts ({problems_per_step} problems x {GROUP_SIZE}), "
          f"max_tokens={stream['MAX_TOKENS']}", flush=True)
    previous_load = None
    for step in range(steps):
        expected_load = wait_for_weights(stream, step)
        started = time.time()
        step_problems = order[step * problems_per_step:(step + 1) * problems_per_step]
        records = generate_batch(stream, client, model, [p for p in step_problems for _ in range(GROUP_SIZE)],
                                 step * batch)
        loads = {served_load(record["agent_record_id"]) for record in records}
        if len(loads) != 1:
            raise SystemExit(f"sync_stream: batch {step} was served by {len(loads)} runtime loads: {sorted(loads)}")
        load = loads.pop()
        if expected_load is not None and load != expected_load:
            raise SystemExit(f"sync_stream: batch {step} served by {load}, the current release is {expected_load}")
        if load == previous_load:
            raise SystemExit(f"sync_stream: batch {step} served by the previous batch's weights {load}")
        previous_load = load
        if GROUP_SIZE > 1:
            report_groups(stream, client, records, step)
        mean_reward = sum(r["score"] for r in records) / len(records)
        print(f"sync_stream: batch {step} on load {load}: {len(records)} rollouts, mean reward {mean_reward:.3f}, "
              f"{time.time() - started:.0f}s", flush=True)
    stream["wait_for_training"](steps)


if __name__ == "__main__":
    main()
