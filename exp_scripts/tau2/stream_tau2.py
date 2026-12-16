"""Stream tau2-bench episodes through Reef for SAO / PRPO, synchronous batches, one sample per episode.

The AppWorld driver (appworld/stream_appworld.py) with the benchmark swapped. The same: the recipe
(finqa/sao_multiturn.py MultiTurnSAORecipe), the seeded epoch order, the --sync barrier (every batch from one weight
version; the next batch waits until the step is published), the pre-report check (every turn's Reef record read back,
one runtime load per episode, Reef's own make_multi_turn_policy_trajectory must assemble it), the failure policy
(infrastructure failures retried at the front of the queue, version straddles re-queued at the back, too-long samples
dropped and not re-queued), and the report (score + the turns' agent record ids). This driver is sync only: the async
mode of the AppWorld driver is not ported.

What differs is the episode (tau2_common.run_episode): tau2's own text simulation at d9222900 (environment, user
simulator, orchestrator, evaluator, run defaults max_steps 200 / max_errors 10 / seed 300), with the agent's model calls
sent through Reef's /v1/chat/completions with the domain's tools as native function tools (Qwen3.5 qwen3_coder parser
in the engine), T=1.0, top_p 1.0, thinking off. Score: tau2's reward (0 or 1; product over the task's reward basis):

  airline   DB + COMMUNICATE (communicate facts judged by an LLM: the semantic judge, tau2's default scorer)
  retail    DB + NL_ASSERTION (natural-language assertions judged by an LLM)
  telecom   ENV_ASSERTION (+ ACTION for some tasks): deterministic

The user simulator is an LLM too (tau2's user_simulator). User simulator and both judges are ONE self-hosted model
(tau2_common.configure_hosted; user, 2026-12-09: Qwen3.8-27B, no GPT model anywhere), thinking off, temperature 0;
the OpenAI/Azure credentials are removed from the environment, so no call can reach a GPT model.

Environment (defaults are the formal run):
  SAO_SPLIT           official tau2 split of airline + retail + telecom (default train: 30 + 74 + 74 = 178 tasks)
  SAO_DOMAINS         comma list (default airline,retail,telecom)
  SAO_SCENARIO        Reef scenario (default sao-tau2)
  SAO_BATCH           episodes per optimizer step; = recipe batch-size (default 15)
  SAO_IN_FLIGHT       concurrent episodes (default 15)
  SAO_BUDGET          reported episodes before the driver stops (default 900 = 60 steps x 15)
  SAO_TEMPERATURE, SAO_TOP_P   policy sampling (1.0, 1.0; = the config's rollout-temperature)
  SAO_CONTEXT_TOKENS  served context window (default 32768 = the config's context-length)
  SAO_TURN_MAX_TOKENS per-call cap on generated tokens (default 4096; max_tokens = min(this, context room))
  SAO_MAX_SAMPLE_TOKENS  longest assembled sample reported for training (default 32768); longer: dropped, not re-queued
  SAO_MODEL_PATH      tokenizer that counts prompt tokens (the served model's directory)
  SAO_HOSTED_LLM      user simulator + NL-assertion judge + COMMUNICATE judge (default openai/Qwen/Qwen3.8-27B-FP8)
  SAO_HOSTED_API_BASE its vLLM endpoint (default http://10.225.68.16:1700/v1 only; a comma list of identical
                      endpoints is taken one per episode in turn; the telecom user simulator calls tools,
                      so the server needs --enable-auto-tool-choice and a tool-call parser). eval/eval_tau2.py reads
                      the same variables.
  SAO_COMMUNICATE_SCORER  semantic (tau2's default) | substring (tau2's original exact matching, no LLM)
  SAO_RECORDS_PATH, SAO_EPISODES_PATH   one JSON line per episode: summary / full conversation
  SAO_SEED, SAO_TRAIN_DRAIN_TIMEOUT_S, SAO_RUN_TAG   as in the AppWorld driver

Flags: --sync (required: this driver has no async mode) and --no_think (required for Qwen3.5: thinking off per request).
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Iterator

HERE = Path(__file__).resolve().parent
REEF_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
# Reef's assembly code, imported from the checkout (as the AppWorld driver); reef_client from exp_scripts/vendor.
sys.path[1:1] = [str(REEF_ROOT), str(HERE.parent / "vendor"), str(HERE.parent / ".reef-deps")]
from reef.core.records_types import AgentRecord, RequestType  # noqa: E402
from reef.train.processors.common import make_multi_turn_policy_trajectory  # noqa: E402
from reef_client import ReefClient, ReefClientError  # noqa: E402

import tau2_common as tc  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SAO/PRPO on tau2-bench through Reef (settings: SAO_* environment)")
    parser.add_argument("--sync", action="store_true", help="required: sample each batch with one weight version")
    parser.add_argument("--no_think", action="store_true", help="required for Qwen3.5: thinking off per request")
    return parser.parse_args()


ARGS = parse_args()
if not ARGS.sync or not ARGS.no_think:
    raise SystemExit("stream_tau2.py runs only with --sync --no_think (sync SAO/PRPO on Qwen3.5, thinking off)")

SERVICE_URL = os.environ.get("SAO_SERVICE_URL", "http://127.0.0.1:8900")
TOKEN = "reef-local"
SCENARIO = os.environ.get("SAO_SCENARIO", "sao-tau2")
RECIPE = "sao"
SPLIT = os.environ.get("SAO_SPLIT", "train")
DOMAINS = tuple(d for d in os.environ.get("SAO_DOMAINS", ",".join(tc.DOMAINS)).split(",") if d)
BATCH = int(os.environ.get("SAO_BATCH", "15"))
IN_FLIGHT = int(os.environ.get("SAO_IN_FLIGHT", "15"))
BUDGET = int(os.environ.get("SAO_BUDGET", "900"))
TEMPERATURE = float(os.environ.get("SAO_TEMPERATURE", "1.0"))
TOP_P = float(os.environ.get("SAO_TOP_P", "1.0"))
CONTEXT_TOKENS = int(os.environ.get("SAO_CONTEXT_TOKENS", "32768"))
TURN_MAX_TOKENS = int(os.environ.get("SAO_TURN_MAX_TOKENS", "4096"))
MAX_SAMPLE_TOKENS = int(os.environ.get("SAO_MAX_SAMPLE_TOKENS", "32768"))
MODEL_PATH = os.environ.get("SAO_MODEL_PATH", "/home/yanan/reef-sao/models/qwen35-4b-851bf6e8-eosfix")
COMMUNICATE_SCORER = os.environ.get("SAO_COMMUNICATE_SCORER", "semantic")
USER_LLM, USER_LLM_ARGS = "", {}  # set by tc.configure_hosted() in main()
CALL_TIMEOUT_S = float(os.environ.get("SAO_CALL_TIMEOUT_S", "1800"))
RECORDS_PATH = Path(os.environ.get("SAO_RECORDS_PATH", "work/records/tau2.jsonl"))
EPISODES_PATH = Path(os.environ.get("SAO_EPISODES_PATH", str(RECORDS_PATH.with_name("episodes.jsonl"))))
SEED = int(os.environ.get("SAO_SEED", "0"))
TRAIN_DRAIN_TIMEOUT_S = int(os.environ.get("SAO_TRAIN_DRAIN_TIMEOUT_S", "14400"))
RUN_TAG = os.environ.get("SAO_RUN_TAG", time.strftime("%Y%m%dT%H%M%S"))
REALIGN_THRESHOLD = 1024  # = sao_multiturn.MultiTurnSAORecipe realign_threshold
SCAFFOLD_TOLERANCE = 0    # = sao_multiturn.MultiTurnSAORecipe scaffold_tolerance
MAX_FAILURE_STREAK = 24
FAILURE_PAUSE_S = 60

records_lock = threading.Lock()


class VersionStraddle(RuntimeError):
    """The episode's turns came from more than one weight version; Reef cannot assemble it."""


class SampleTooLong(RuntimeError):
    """The assembled sample exceeds MAX_SAMPLE_TOKENS."""


def problem_stream(problems: list[str]) -> Iterator[str]:
    """Uniform without replacement within an epoch, reshuffled each epoch (the AppWorld driver's order), endless."""
    rng = random.Random(SEED)
    while True:
        epoch = list(problems)
        rng.shuffle(epoch)
        yield from epoch


def releases() -> list[dict] | None:
    request = urllib.request.Request(
        f"{SERVICE_URL}/reef/scenarios/{SCENARIO}/releases", headers={"Authorization": f"Bearer {TOKEN}"}
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read())["releases"]
    except (urllib.error.URLError, TimeoutError):
        return None


def training_release_count() -> int | None:
    rows = releases()
    return None if rows is None else sum(1 for row in rows if row.get("operation") == "training")


def serving_release() -> str | None:
    rows = releases() or []
    current = [row for row in rows if row.get("current")]
    return str(current[0]["release_id"]) if current else None


def fetch_turn_record(agent_record_id: str) -> AgentRecord:
    request = urllib.request.Request(
        f"{SERVICE_URL}/reef/scenarios/{SCENARIO}/records/{agent_record_id}",
        headers={"Authorization": f"Bearer {TOKEN}"},
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            body = json.loads(response.read())
    except (urllib.error.URLError, TimeoutError, ValueError) as error:
        raise tc.InfrastructureFailure(f"record {agent_record_id} unreadable: {error}") from error
    return AgentRecord(
        agent_record_id=body["agent_record_id"],
        scenario=SCENARIO,
        request_type=RequestType(body["request_type"]),
        payload=body["payload"],
        created_at=float(body["created_at"]),
        references=tuple(body.get("references") or ()),
    )


def turn_versions(record: AgentRecord) -> set[str]:
    training = (record.payload.get("response") or {}).get("training") or {}
    spans = training.get("runtime_load_spans") or record.payload.get("runtime_load_spans") or []
    if spans:
        return {str(span["runtime_load_id"]) for span in spans}
    recorded = record.payload.get("runtime_load_id") or training.get("runtime_load_id")
    return {str(recorded)} if recorded else set()


def write_record(record: dict, result: tc.EpisodeResult) -> None:
    with records_lock:
        RECORDS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(RECORDS_PATH, "a") as out:
            out.write(json.dumps(record) + "\n")
        with open(EPISODES_PATH, "a") as out:
            out.write(json.dumps({"position": record["position"], "task": record["task"],
                                  "messages": result.context.final_messages, "turns": result.context.turns,
                                  "reward_info": result.reward_info}) + "\n")


def one_episode(client: ReefClient, model: str, tasks: dict, settings: tc.Settings, scoring, key: str,
                position: int) -> dict:
    release = serving_release()
    user_args, episode_scoring = tc.hosted_episode(COMMUNICATE_SCORER)
    result = tc.run_episode(key, tasks[key], tc.ReefBackend(client, SCENARIO, model), settings, user_llm=USER_LLM,
                            user_llm_args=user_args, scoring=episode_scoring)
    turns = [t for t in result.context.turns if t.get("receipt")]
    versions = {t.get("runtime_load_id") for t in turns}
    # As the AppWorld driver: the report decision is Reef's own assembly of the turn records it holds.
    turn_records = [fetch_turn_record(t["receipt"]) for t in turns]
    split_turns = sum(len(turn_versions(r)) != 1 for r in turn_records)
    assemblable = bool(turn_records) and make_multi_turn_policy_trajectory(
        turn_records, 0.0, source_agent_record_id="driver-check",
        realign_threshold=REALIGN_THRESHOLD, scaffold_tolerance=SCAFFOLD_TOLERANCE,
    ) is not None
    straddled = None in versions or len(versions) > 1 or not assemblable
    # Every turn's prompt extends the previous one, so the last turn's tokens are the whole sample.
    sample_tokens = len(((turn_records[-1].payload.get("response") or {}).get("training") or {}).get("tokens") or []) if turn_records else 0
    record = {
        "position": position,
        "task": key,
        "turns": len(turns),
        "stop_reason": result.stop_reason,
        "reward": result.reward,
        "reward_breakdown": (result.reward_info or {}).get("reward_breakdown"),
        "finish_reasons": [t.get("finish_reason") for t in turns],
        "completion_tokens": sum(t.get("completion_tokens") or 0 for t in turns),
        "prompt_tokens_last": turns[-1].get("prompt_tokens") if turns else None,
        "prefix_violations": result.context.prefix_violations,
        "runtime_load_ids": sorted(v for v in versions if v is not None),
        "split_turns": split_turns,
        "sample_tokens": sample_tokens,
        "serving_release_id": release,
        "agent_record_ids": [t["receipt"] for t in turns],
        "seconds": round(result.seconds, 1),
    }
    if not turns:
        raise tc.InfrastructureFailure(f"episode {key} ended before its first turn ({result.stop_reason})")
    if straddled:
        kind = ("version_missing" if None in versions else "version_split_turn" if split_turns
                else "version_straddle" if len(versions) > 1 else "unassemblable")
        record.update(dropped=kind, recorded_at=time.time())
        write_record(record, result)
        raise VersionStraddle(f"{key} spans versions {record['runtime_load_ids'] or 'unknown'} ({kind})")
    if sample_tokens > MAX_SAMPLE_TOKENS:
        record.update(dropped="too_long", recorded_at=time.time())
        write_record(record, result)
        raise SampleTooLong(f"{key}: assembled sample of {sample_tokens} tokens > {MAX_SAMPLE_TOKENS}")
    client.report(SCENARIO, {"score": float(result.reward), "references": record["agent_record_ids"]}, recipe=RECIPE)
    record.update(recorded_at=time.time())
    write_record(record, result)
    print(f"[{RECIPE} {position}] {key} reward={result.reward:.1f} stop={result.stop_reason} turns={record['turns']} "
          f"tokens={record['completion_tokens']} sample={sample_tokens} release={release}", flush=True)
    return record


def wait_for_training(expected: int) -> None:
    deadline = time.time() + TRAIN_DRAIN_TIMEOUT_S
    trained = None
    while time.time() < deadline:
        trained = training_release_count()
        if trained is not None and trained >= expected:
            print(f"trained: {trained}/{expected} steps committed", flush=True)
            return
        time.sleep(15)
    print(f"WARNING: only {trained}/{expected} steps trained within {TRAIN_DRAIN_TIMEOUT_S}s", flush=True)


def wait_for_publication(steps: int) -> None:
    """Block until ``steps`` training releases exist: the batch just reported has been trained and published."""
    if steps == 0:
        return  # the first batch samples the base; the scenario exists only after its first request
    started = time.time()
    while True:
        trained = training_release_count()
        if trained is not None and trained >= steps:
            print(f"sync: step {steps} published after {time.time() - started:.0f}s; sampling batch {steps + 1}", flush=True)
            return
        if time.time() - started > TRAIN_DRAIN_TIMEOUT_S:
            raise SystemExit(f"sync: step {steps} not published within {TRAIN_DRAIN_TIMEOUT_S}s (trained={trained})")
        time.sleep(15)


def preflight(tasks: dict) -> None:
    """Crash before any episode when a precondition fails (never degrade)."""
    tc.require_data_dir()
    if BUDGET % BATCH:
        raise SystemExit(f"SAO_BUDGET {BUDGET} is not a multiple of SAO_BATCH {BATCH} (a sync run trains whole batches)")
    if not Path(MODEL_PATH, "config.json").is_file():
        raise SystemExit(f"SAO_MODEL_PATH {MODEL_PATH} has no config.json")
    # A plain call and a tool call to the hosted model before the stack's GPUs spend anything on episodes.
    try:
        tc.check_hosted()
    except SystemExit:
        raise
    except Exception as error:  # noqa: BLE001
        raise SystemExit(f"preflight: hosted model {tc.HOSTED_LLM} at {tc.HOSTED_API_BASE} unusable: "
                         f"{type(error).__name__}: {error}") from error
    print(f"preflight: {len(tasks)} tasks, user simulator + NL judge + communicate judge {tc.HOSTED_LLM} at "
          f"{tc.HOSTED_API_BASE} (communicate scorer {COMMUNICATE_SCORER})", flush=True)


def main() -> None:
    global USER_LLM, USER_LLM_ARGS
    tc.quiet_tau2_logs("ERROR")
    USER_LLM, USER_LLM_ARGS = tc.configure_hosted()
    tasks = tc.load_tasks(SPLIT, DOMAINS)
    preflight(tasks)
    scoring = tc.communicate_scoring(COMMUNICATE_SCORER)
    settings = tc.Settings(CONTEXT_TOKENS, TURN_MAX_TOKENS, TEMPERATURE, TOP_P, tc.PromptCounter(MODEL_PATH))
    problems = list(tasks)
    stream = problem_stream(problems)
    order = list(itertools.islice(stream, BUDGET))
    client = ReefClient(SERVICE_URL, token=TOKEN, timeout_s=CALL_TIMEOUT_S)
    model = os.environ.get("SAO_MODEL_NAME", "reef")
    print(f"pool={len(problems)} tasks ({SPLIT}: {','.join(DOMAINS)}), budget={BUDGET}, batch={BATCH}, "
          f"in_flight={IN_FLIGHT}, temperature={TEMPERATURE}, top_p={TOP_P}, context={CONTEXT_TOKENS}, "
          f"turn_max_tokens={TURN_MAX_TOKENS}, max_sample_tokens={MAX_SAMPLE_TOKENS}, sync_batches=True, no_think=True",
          flush=True)

    done = failures = dropped = streak = 0
    problems_by_future: dict[Future, str] = {}

    def settle(futures) -> tuple[list[str], list[str]]:
        nonlocal done, failures, dropped, streak
        retry_front, retry_back = [], []
        for future in futures:
            key = problems_by_future.pop(future)
            try:
                future.result()
            except VersionStraddle as error:
                dropped += 1
                retry_back.append(key)
                print(f"dropped, re-queued: {error}", flush=True)
            except SampleTooLong as error:
                dropped += 1
                print(f"too long, not retried: {error}", flush=True)
            except (tc.InfrastructureFailure, ReefClientError, OSError, KeyError, IndexError, TypeError) as error:
                failures += 1
                streak += 1
                retry_front.append(key)
                print(f"episode failed: {type(error).__name__}: {error}"[:2000], flush=True)
            else:
                done += 1
                streak = 0
        if streak >= MAX_FAILURE_STREAK:
            raise SystemExit(f"{streak} episodes failed in a row; the serving stack or a hosted model is down")
        if retry_front:
            time.sleep(FAILURE_PAUSE_S)
        return retry_front, retry_back

    with ThreadPoolExecutor(max_workers=IN_FLIGHT) as pool:
        pending: set[Future] = set()
        queue = list(order)
        position = 0
        while done < BUDGET:
            batch = done // BATCH
            if not pending and done % BATCH == 0:
                wait_for_publication(batch)  # nothing in flight: the next batch starts on the new weights
            room = BATCH - (done - batch * BATCH) - len(pending)  # episodes this batch still needs
            while len(pending) < IN_FLIGHT and room > 0:
                if not queue:
                    queue.append(next(stream))  # past the first BUDGET tasks: only after non-re-queued drops
                key = queue.pop(0)
                room -= 1
                future = pool.submit(one_episode, client, model, tasks, settings, scoring, key, position)
                problems_by_future[future] = key
                pending.add(future)
                position += 1
            if not pending:
                break
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            retry_front, retry_back = settle(finished)
            queue = retry_front + queue + retry_back
    print(f"finished: {done} episodes reported, {dropped} dropped, {failures} failures", flush=True)
    wait_for_training(done // BATCH)


if __name__ == "__main__":
    main()
