"""Stream AppWorld episodes through Reef for SAO, N in flight, one sample per episode.

The FinQA driver (finqa/stream_finqa.py) with the benchmark swapped: SAO, the recipe
(finqa/sao_multiturn.py MultiTurnSAORecipe), pacing, budget, the pre-report assembly check
and the failure policy are the same. What differs is only the episode:

* A rollout is one AppWorld episode under the react_code protocol (appworld_react/episode.py,
  byte-identical to the rllm PRPO copy): the official few-shot prompt, one execute_code tool,
  50 executed calls, 24576 generated tokens for the whole episode, every model call sent
  through Reef's /v1/chat/completions for its receipt. Each episode gets its own
  `appworld serve environment` process (one world per process) on a port from a pool; the
  world it wrote under APPWORLD_ROOT/experiments/outputs/ is deleted once graded.
* Sampling: temperature 1.0, top_p 1.0, as the grpo_vanilla AppWorld line (the recipe's
  rollout-temperature must match: SAO's DIS ratio compares against these log-probs).
  Qwen3-4B-Instruct-2507 has no thinking mode.
* Context: the served context is CONTEXT_TOKENS. The protocol caps only the episode's
  generated tokens, so each call's max_tokens is the smaller of what is left of the episode
  wall and what is left of the context after this prompt, counted with the model's chat
  template; a prompt that no longer fits ends the episode as context_overflow (graded as
  it stands, like a truncation).
* Score: grpo_vanilla's corrected reward (fraction of the task's no_op_fail tests passed),
  deterministic, no judge. A task AppWorld cannot grade (score None) is dropped and not retried.
* Before reporting, every turn's Reef record is read back and Reef's own
  make_multi_turn_policy_trajectory is run on them; an episode Reef cannot assemble is
  recorded as dropped and its task goes back into the queue (as in the FinQA driver).

Environment (defaults are the AppWorld formal run):
  SAO_PROBLEMS        task-id list, one per line (default: AppWorld data/datasets/train.txt, 90 tasks)
  SAO_SCENARIO        Reef scenario (default sao-appworld)
  SAO_BATCH           episodes per optimizer step; = recipe batch-size (default 30)
  SAO_IN_FLIGHT       concurrent episodes (default 30)
  SAO_BUDGET          reported episodes before the driver stops (default 2700 = 90 steps x 30 = 30 epochs)
  SAO_TEMPERATURE, SAO_TOP_P   sampling (1.0, 1.0)
  SAO_CONTEXT_TOKENS  served context window (default 32768 = the recipe's context-length)
  SAO_MAX_SAMPLE_TOKENS  longest assembled sample reported for training (default 16384). A longer
                      episode is dropped "too_long" and not re-queued: a sample-selection rule (the
                      run is length-filtered SAO; report its filter rate), forced because fp32
                      [tokens, vocab] logits of one ~31k-token sample need 18.6 GiB (multi-table
                      smoke, 2026-09-29) and the bf16-logits patch trips Slime's fp32 assertion.
  SAO_MODEL_PATH      tokenizer used to count prompt tokens (default the 2507 HF snapshot)
  APPWORLD_ROOT, APPWORLD_VENV, APPWORLD_PORT_BASE   AppWorld checkout, its venv, first server port (7800)
  SAO_RECORDS_PATH, SAO_EPISODES_PATH   one JSON line per episode: summary / full conversation
  SAO_PROGRESS_FILE, SAO_AHEAD, SAO_STALL_S, SAO_SEED, SAO_TRAIN_DRAIN_TIMEOUT_S  as in the FinQA driver

Experiment switches (command-line flags, off unless passed; off = the behaviour above):
  --sync      synchronous batches, the FinQA drivers' barrier: only one optimizer step's episodes
              are sampled (reported + in flight <= SAO_BATCH, failed or dropped ones topped up),
              and the next batch waits until that step is published, so every batch comes from
              one weight version and nothing is in flight at a publication. Required with a
              colocated config (one GPU takes turns sampling and training).
  --no_think  Qwen3.5-family policies: every request carries chat_template_kwargs
              {"enable_thinking": false}, and the local prompt count renders the same way Reef
              does (thinking off, tool-call arguments as JSON objects, as Reef's
              _template_messages normalizes them; Qwen3.5's template rejects string arguments).
  --difficulty_sampling  (user, 2026-11-04: spend the rollout budget on tasks that still carry a learning
              signal) instead of the shuffled epochs, every task is drawn by weight
              SAO_DIFFICULTY_FLOOR + p(1 - p), p = (sum of its last SAO_DIFFICULTY_WINDOW rewards + 1) /
              (attempts + 2): tasks always or never solved get little budget, uncertain ones the most. No
              task repeats within one batch. Statistics start from SAO_DIFFICULTY_HISTORY (comma-separated
              records.jsonl files of earlier drivers) and update with every reported episode; each draw is
              logged to SAO_DIFFICULTY_LOG.
  --container_servers  (user, 2026-11-06: every task runs in a container) each episode's AppWorld server runs
              in its own docker container (appworld_container.py): image SAO_SERVER_IMAGE (ubuntu:24.04),
              memory SAO_SERVER_MEMORY (16g, no swap), SAO_SERVER_PIDS processes (4096). A server the kernel
              kills for memory fails only its episode (InfrastructureFailure, retried); the message says OOM.
  --episode_timeout_s N  (user, 2026-11-06, with the above) an episode still running after N seconds has its
              server stopped and fails at its next model call (InfrastructureFailure, retried). Default 0 =
              no limit. Longest of 8,365 tp2 episodes before 2026-11-06: 1,246 s.

  --group_size G  (user, 2026-12-09: GRPO on AppWorld, G = 8, 4 tasks per step) with --sync: every step runs
              SAO_BATCH / G tasks G times each, from the same seeded epoch order (one task per G slots), and
              reports a group only once all G of its rollouts are valid, with each rollout's score replaced by its
              group-relative advantage (r - mean_g) / (std_g + 1e-6) (population std; all-equal rewards give 0).
              Pair it with the run config's --sao-advantage grpo, which trains on the reported score as is. A
              rollout that fails for infrastructure or straddles versions is re-run on the same task; one whose
              sample is too long is re-run up to SAO_GROUP_MAX_TOO_LONG (default G) times per group, after which
              the group is abandoned; an ungradable task abandons its group. An abandoned group is never reported
              and the next task of the order takes its place. records.jsonl keeps the raw reward and adds
              group, group_rewards and advantage. Default 1 = one rollout per task, unchanged.

Attach mode (with --sync): SAO_START_DONE=N counts N episodes already reported to this scenario by an
earlier driver, so batch numbering continues from the trained steps (a restarted driver joins the running
stack, e.g. to switch to --difficulty_sampling between epochs); SAO_BUDGET stays the run's total. Default 0.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import queue as queue_module
import random
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Iterator

from reef_client import ReefClient, ReefClientError

HERE = Path(__file__).resolve().parent
REEF_ROOT = HERE.parents[1]  # the reef fork checkout the image was built from
sys.path.insert(0, str(HERE))
# Reef's assembly code, imported from the checkout (as the FinQA driver): tomli_w lives in exp_scripts/.reef-deps.
sys.path[1:1] = [str(REEF_ROOT), str(HERE.parent / ".reef-deps")]
from reef.core.records_types import AgentRecord, RequestType  # noqa: E402
from reef.train.processors.common import make_multi_turn_policy_trajectory  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from appworld_react.episode import (  # noqa: E402
    AppWorldServer, ChatModel, ContextOverflow, Episode, load_app_descriptions, run_episode,
)
from appworld_container import ContainerAppWorldServer  # noqa: E402

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SAO on AppWorld through Reef (settings: SAO_* environment, see module docstring)")
    parser.add_argument("--sync", action="store_true",
                        help="sample each batch with one weight version (module docstring); default: stream")
    parser.add_argument("--no_think", action="store_true",
                        help="Qwen3.5-family: thinking off per request, local prompt count rendered as Reef renders it")
    parser.add_argument("--difficulty_sampling", action="store_true",
                        help="draw tasks by learning signal p(1-p) instead of shuffled epochs (module docstring); default off")
    parser.add_argument("--container_servers", action="store_true",
                        help="each episode's AppWorld server in its own memory-capped docker container; default: host process")
    parser.add_argument("--episode_timeout_s", type=float, default=0.0,
                        help="stop an episode's server and fail the episode after this many seconds; default 0 = no limit")
    parser.add_argument("--group_size", type=int, default=1,
                        help="GRPO: run each task this many times per step and report group-relative advantages "
                             "(module docstring; needs --sync); default 1 = off")
    return parser.parse_args()


ARGS = parse_args()
SYNC_BATCHES = ARGS.sync
NO_THINK = ARGS.no_think
DIFFICULTY_SAMPLING = ARGS.difficulty_sampling
CONTAINER_SERVERS = ARGS.container_servers
EPISODE_TIMEOUT_S = ARGS.episode_timeout_s
GROUP_SIZE = ARGS.group_size
GROUP_MAX_TOO_LONG = int(os.environ.get("SAO_GROUP_MAX_TOO_LONG", str(max(GROUP_SIZE, 1))))
GROUP_STD_EPSILON = 1e-6  # = recipes/sao/slime/objective.py PRPO_REWARD_STD_EPSILON
SERVER_IMAGE = os.environ.get("SAO_SERVER_IMAGE", "ubuntu:24.04")
SERVER_MEMORY = os.environ.get("SAO_SERVER_MEMORY", "16g")
SERVER_PIDS = int(os.environ.get("SAO_SERVER_PIDS", "4096"))
START_DONE = int(os.environ.get("SAO_START_DONE", "0"))
DIFFICULTY_HISTORY = [p for p in os.environ.get("SAO_DIFFICULTY_HISTORY", "").split(",") if p]
DIFFICULTY_FLOOR = float(os.environ.get("SAO_DIFFICULTY_FLOOR", "0.02"))
DIFFICULTY_WINDOW = int(os.environ.get("SAO_DIFFICULTY_WINDOW", "8"))
DIFFICULTY_LOG = os.environ.get("SAO_DIFFICULTY_LOG")
CHAT_TEMPLATE_KWARGS = {"enable_thinking": False}

SERVICE_URL = "http://127.0.0.1:8900"
TOKEN = "reef-local"
SCENARIO = os.environ.get("SAO_SCENARIO", "sao-appworld")
RECIPE = "sao"

TAIL = Path("/home/yanan/agents/gitlab/tail")
APPWORLD_ROOT = Path(os.environ.get("APPWORLD_ROOT", str(TAIL / "appworld")))
APPWORLD_VENV = Path(os.environ.get("APPWORLD_VENV", str(APPWORLD_ROOT / ".venv")))
APPWORLD_PORT_BASE = int(os.environ.get("APPWORLD_PORT_BASE", "7800"))
BATCH = int(os.environ.get("SAO_BATCH", "30"))
IN_FLIGHT = int(os.environ.get("SAO_IN_FLIGHT", "30"))
BUDGET = int(os.environ.get("SAO_BUDGET", str(90 * 30)))
TEMPERATURE = float(os.environ.get("SAO_TEMPERATURE", "1.0"))
TOP_P = float(os.environ.get("SAO_TOP_P", "1.0"))
CONTEXT_TOKENS = int(os.environ.get("SAO_CONTEXT_TOKENS", "32768"))
MAX_SAMPLE_TOKENS = int(os.environ.get("SAO_MAX_SAMPLE_TOKENS", "16384"))
CONTEXT_MARGIN = 64  # tolerance between the local chat-template count and the engine's
MODEL_PATH = os.environ.get(
    "SAO_MODEL_PATH",
    "/home/yanan/.cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554",
)
CALL_TIMEOUT_S = float(os.environ.get("SAO_CALL_TIMEOUT_S", "1800"))
RECORDS_PATH = Path(os.environ.get("SAO_RECORDS_PATH", "work/records/appworld.jsonl"))
EPISODES_PATH = Path(os.environ.get("SAO_EPISODES_PATH", str(RECORDS_PATH.with_name("episodes.jsonl"))))
SEED = int(os.environ.get("SAO_SEED", "0"))
TRAIN_DRAIN_TIMEOUT_S = int(os.environ.get("SAO_TRAIN_DRAIN_TIMEOUT_S", "14400"))
PROGRESS_FILE = os.environ.get("SAO_PROGRESS_FILE")
AHEAD = int(os.environ.get("SAO_AHEAD", "3"))
STALL_S = int(os.environ.get("SAO_STALL_S", "2700"))
RUN_TAG = os.environ.get("SAO_RUN_TAG", time.strftime("%Y%m%dT%H%M%S"))
REALIGN_THRESHOLD = 1024  # = sao_multiturn.MultiTurnSAORecipe realign_threshold
SCAFFOLD_TOLERANCE = 0    # = sao_multiturn.MultiTurnSAORecipe scaffold_tolerance
MAX_FAILURE_STREAK = 24
FAILURE_PAUSE_S = 60
#: Words in an engine rejection that mean the conversation outgrew the context window: the model's doing.
CONTEXT_OVERFLOW_MARKERS = ("context length", "context_length", "maximum context", "longer than the maximum", "too long")

records_lock = threading.Lock()
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
ports: queue_module.Queue[int] = queue_module.Queue()
ungradable: set[str] = set()


class InfrastructureFailure(RuntimeError):
    """A model call or the environment failed for a reason outside the model; retried, not scored."""


class VersionStraddle(RuntimeError):
    """The episode's turns came from more than one weight version; Reef cannot assemble it."""


class SampleTooLong(RuntimeError):
    """The assembled sample exceeds MAX_SAMPLE_TOKENS; the actor step cannot hold its logits."""


class Ungradable(RuntimeError):
    """AppWorld cannot grade this task (every requirement test passes for a do-nothing agent)."""


def load_problems() -> list[str]:
    path = Path(os.environ.get("SAO_PROBLEMS", str(APPWORLD_ROOT / "data" / "datasets" / "train.txt")))
    tasks = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if not tasks:
        raise SystemExit(f"{path} lists no tasks")
    return tasks


def problem_stream(problems: list[str]) -> Iterator[str]:
    """Uniform without replacement within an epoch, reshuffled each epoch (the FinQA driver's order), endless."""
    rng = random.Random(SEED)
    while True:
        epoch = list(problems)
        rng.shuffle(epoch)
        yield from epoch


def problem_order(problems: list[str], budget: int) -> list[str]:
    """The first ``budget`` tasks of problem_stream."""
    return list(itertools.islice(problem_stream(problems), budget))


class DifficultySampler:
    """--difficulty_sampling: draw tasks by weight floor + p(1 - p) over each task's recent rewards."""

    def __init__(self, problems: list[str], history: list[str], window: int, floor: float, seed: int) -> None:
        self.problems = list(problems)
        self.window = window
        self.floor = floor
        self.rng = random.Random(seed)
        self.rewards: dict[str, list[float]] = {task: [] for task in self.problems}
        for path in history:
            for line in Path(path).read_text().splitlines():
                record = json.loads(line)
                if record.get("task_id") in self.rewards and "dropped" not in record and record.get("reward") is not None:
                    self.rewards[record["task_id"]].append(float(record["reward"]))

    def weight(self, task: str) -> tuple[float, float]:
        recent = self.rewards[task][-self.window:]
        p = (sum(recent) + 1.0) / (len(recent) + 2.0)
        return self.floor + p * (1.0 - p), p

    def record(self, task: str, reward: float) -> None:
        self.rewards[task].append(reward)

    def draw(self, exclude: set[str], batch: int) -> str:
        candidates = [task for task in self.problems if task not in exclude and task not in ungradable]
        weights = [self.weight(task)[0] for task in candidates]
        task = self.rng.choices(candidates, weights=weights)[0]
        if DIFFICULTY_LOG:
            weight, p = self.weight(task)
            with open(DIFFICULTY_LOG, "a") as out:
                out.write(json.dumps({"batch": batch, "task_id": task, "weight": round(weight, 4), "p": round(p, 4),
                                      "attempts": len(self.rewards[task]), "time": time.time()}) + "\n")
        return task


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


def response_runtime_load_id(body: dict) -> str | None:
    for key in ("meta_info", "metadata"):
        meta = body.get(key)
        if isinstance(meta, dict) and meta.get("runtime_load_id") is not None:
            return str(meta["runtime_load_id"])
    for choice in body.get("choices") or []:
        meta = choice.get("meta_info") if isinstance(choice, dict) else None
        if isinstance(meta, dict) and meta.get("runtime_load_id") is not None:
            return str(meta["runtime_load_id"])
    return None


def template_view(messages: list[dict]) -> list[dict]:
    """Messages as Reef renders them (inference/chat.py _template_messages): tool-call arguments as objects."""
    view = []
    for message in messages:
        calls = message.get("tool_calls")
        if not isinstance(calls, list):
            view.append(message)
            continue
        normalized = []
        for call in calls:
            function = dict(call.get("function") or {})
            if isinstance(function.get("arguments"), str):
                try:
                    function["arguments"] = json.loads(function["arguments"])
                except json.JSONDecodeError:
                    pass  # Reef rejects such a request; the engine's error ends the episode as before
            normalized.append({**call, "function": function})
        view.append({**message, "tool_calls": normalized})
    return view


class ReefChat(ChatModel):
    """One AppWorld call through Reef: T=1.0 / top_p 1.0, the execute_code tool, one receipt per call."""

    def __init__(self, client: ReefClient, model: str, deadline: float | None = None) -> None:
        self.client = client
        self.model = model
        self.deadline = deadline  # --episode_timeout_s: time.monotonic() after which no call is made

    def complete(self, messages: list[dict], tools: list[dict], max_tokens: int) -> tuple[dict, dict]:
        if self.deadline is not None and time.monotonic() > self.deadline:
            raise InfrastructureFailure(f"episode ran past --episode_timeout_s {EPISODE_TIMEOUT_S:g}; its server was stopped")
        # transformers 5 returns a BatchEncoding here, whose len() is its number of keys: count input_ids.
        if NO_THINK:
            encoded = tokenizer.apply_chat_template(template_view(messages), tools=tools, add_generation_prompt=True,
                                                    tokenize=True, return_dict=True, **CHAT_TEMPLATE_KWARGS)
        else:
            encoded = tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=True, tokenize=True,
                                                    return_dict=True)
        prompt_tokens = len(encoded["input_ids"])
        room = CONTEXT_TOKENS - prompt_tokens - CONTEXT_MARGIN
        if room <= 0:
            raise ContextOverflow(f"prompt of {prompt_tokens} tokens leaves no room in a {CONTEXT_TOKENS}-token context")
        payload = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "max_tokens": min(max_tokens, room),
        }
        if NO_THINK:
            payload["chat_template_kwargs"] = CHAT_TEMPLATE_KWARGS
        try:
            body, receipt = self.client.inference_with_record(SCENARIO, "/v1/chat/completions", payload)
        except ReefClientError as error:
            if any(marker in error.body.lower() for marker in CONTEXT_OVERFLOW_MARKERS):
                raise ContextOverflow(str(error)) from error
            raise InfrastructureFailure(str(error)) from error
        except (OSError, TimeoutError) as error:
            raise InfrastructureFailure(f"{type(error).__name__}: {error}") from error
        choice = body["choices"][0]
        usage = body.get("usage") or {}
        return choice["message"], {
            "receipt": receipt,
            "runtime_load_id": response_runtime_load_id(body),
            "finish_reason": choice.get("finish_reason"),
            "prompt_tokens": usage.get("prompt_tokens"),
            "prompt_tokens_local": prompt_tokens,
            "completion_tokens": usage.get("completion_tokens"),
            "max_tokens": payload["max_tokens"],
        }


def fetch_turn_record(agent_record_id: str) -> AgentRecord:
    request = urllib.request.Request(
        f"{SERVICE_URL}/reef/scenarios/{SCENARIO}/records/{agent_record_id}",
        headers={"Authorization": f"Bearer {TOKEN}"},
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            body = json.loads(response.read())
    except (urllib.error.URLError, TimeoutError, ValueError) as error:
        raise InfrastructureFailure(f"record {agent_record_id} unreadable: {error}") from error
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


def play(client: ReefClient, model: str, task_id: str, position: int) -> Episode:
    """One episode on its own AppWorld server; the server and the world it wrote are removed afterwards."""
    port = ports.get()
    experiment = f"sao-appworld/{RUN_TAG}/{position:06d}"
    log = RECORDS_PATH.parent / "appworld_servers" / f"{port}.log"
    if CONTAINER_SERVERS:
        server = ContainerAppWorldServer(port, APPWORLD_ROOT, APPWORLD_VENV, log, f"sao-appworld-{RUN_TAG}-{port}",
                                         SERVER_IMAGE, SERVER_MEMORY, SERVER_PIDS)
    else:
        server = AppWorldServer(port, APPWORLD_ROOT, APPWORLD_VENV, log)
    stop_lock = threading.Lock()  # the timeout timer and the finally below may both stop the server

    def stop_server() -> None:
        with stop_lock:
            server.stop()

    timer = threading.Timer(EPISODE_TIMEOUT_S, stop_server) if EPISODE_TIMEOUT_S > 0 else None
    try:
        try:
            server.start()
        except RuntimeError as error:
            raise InfrastructureFailure(f"appworld server: {error}") from error
        deadline = None
        if timer is not None:
            deadline = time.monotonic() + EPISODE_TIMEOUT_S
            timer.start()
        try:
            return run_episode(ReefChat(client, model, deadline), server, task_id, experiment)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            stop_server()
            killed = " (container OOM-killed)" if isinstance(server, ContainerAppWorldServer) and server.oom_killed else ""
            raise InfrastructureFailure(f"appworld server request{killed}: {error}") from error
    finally:
        if timer is not None:
            timer.cancel()
        stop_server()
        shutil.rmtree(APPWORLD_ROOT / "experiments" / "outputs" / experiment, ignore_errors=True)
        ports.put(port)


def one_episode(client: ReefClient, model: str, task_id: str, position: int, group: str | None = None) -> dict:
    """Play, check and report one episode. With ``group`` (--group_size) nothing is reported or written for a
    valid episode: it is returned with its Episode under "_episode" for report_group."""
    started = time.time()
    release = serving_release()
    episode = play(client, model, task_id, position)
    turns = [t for t in episode.turns if "receipt" in t]
    versions = {t.get("runtime_load_id") for t in turns}
    # As the FinQA driver: the report decision is Reef's own assembly of the turn records it holds.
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
        "task_id": task_id,
        "turns": len(turns),
        "tool_calls": len(episode.dispatches),
        "stop_reason": episode.stop_reason,
        "reward": episode.reward,
        "tgc": episode.tgc,
        "verifier_status": episode.verifier_status,
        "finish_reasons": [t.get("finish_reason") for t in turns],
        "completion_tokens": episode.completion_tokens,
        "prompt_tokens_last": turns[-1].get("prompt_tokens") if turns else None,
        "runtime_load_ids": sorted(v for v in versions if v is not None),
        "split_turns": split_turns,
        "sample_tokens": sample_tokens,
        "serving_release_id": release,
        "agent_record_ids": [t["receipt"] for t in turns],
        "initial_state_sha256": episode.initial_state_sha256,
        "seconds": round(time.time() - started, 1),
    }
    if group is not None:
        record["group"] = group
    if not turns:
        raise InfrastructureFailure(f"episode {task_id} ended before its first turn ({episode.stop_reason})")
    if episode.reward is None:
        ungradable.add(task_id)
        record.update(dropped="ungradable", recorded_at=time.time())
        write_record(record, episode)
        raise Ungradable(f"{task_id}: {episode.verifier_status}")
    if straddled:
        kind = ("version_missing" if None in versions else "version_split_turn" if split_turns
                else "version_straddle" if len(versions) > 1 else "unassemblable")
        record.update(dropped=kind, recorded_at=time.time())
        write_record(record, episode)
        raise VersionStraddle(f"{task_id} spans versions {record['runtime_load_ids'] or 'unknown'}")
    if sample_tokens > MAX_SAMPLE_TOKENS:
        record.update(dropped="too_long", recorded_at=time.time())
        write_record(record, episode)
        raise SampleTooLong(f"{task_id}: assembled sample of {sample_tokens} tokens > {MAX_SAMPLE_TOKENS}")
    if group is not None:
        record["_episode"] = episode
        return record
    client.report(SCENARIO, {"score": float(episode.reward), "references": record["agent_record_ids"]}, recipe=RECIPE)
    record.update(recorded_at=time.time())
    write_record(record, episode)
    print(
        f"[{RECIPE} {position}] {task_id} reward={episode.reward:.3f} tgc={episode.tgc} turns={record['turns']} "
        f"calls={record['tool_calls']} stop={episode.stop_reason} tokens={episode.completion_tokens} release={release}",
        flush=True,
    )
    return record


def group_advantages(rewards: list[float]) -> list[float]:
    """GRPO's advantage per rollout: (r_i - mean) / (std + 1e-6) over the task's group, population std."""
    mean = sum(rewards) / len(rewards)
    std = (sum((r - mean) ** 2 for r in rewards) / len(rewards)) ** 0.5
    return [(r - mean) / (std + GROUP_STD_EPSILON) for r in rewards]


def report_group(client: ReefClient, group: str, members: list[dict]) -> None:
    """Report a complete group: each rollout's score is its group-relative advantage (--sao-advantage grpo)."""
    rewards = [float(m["reward"]) for m in members]
    advantages = group_advantages(rewards)
    for record, advantage in zip(members, advantages, strict=True):
        episode = record.pop("_episode")
        client.report(SCENARIO, {"score": advantage, "references": record["agent_record_ids"]}, recipe=RECIPE)
        record.update(group_rewards=rewards, advantage=advantage, recorded_at=time.time())
        write_record(record, episode)
    print(f"[group {group}] rewards={[round(r, 3) for r in rewards]} mean={sum(rewards) / len(rewards):.3f} "
          f"advantages={[round(a, 2) for a in advantages]}", flush=True)


def run_grouped(client: ReefClient, model: str, order: list[str], stream: Iterator[str]) -> int:
    """--group_size: synchronous steps of SAO_BATCH / G tasks x G rollouts (module docstring). Returns reported."""
    tasks_per_step = BATCH // GROUP_SIZE
    order_queue = list(order)
    done = failures = dropped = abandoned = streak = 0
    position = 0
    serial = itertools.count()

    def next_task() -> str:
        while True:
            task_id = order_queue.pop(0) if order_queue else next(stream)
            if task_id not in ungradable:
                return task_id

    with ThreadPoolExecutor(max_workers=IN_FLIGHT) as pool:
        while done < BUDGET:
            step = done // BATCH
            wait_for_publication(step)  # nothing in flight: the step's groups sample one weight version
            groups: dict[str, dict] = {}
            backlog: list[str] = []
            running: dict[Future, str] = {}

            def open_group() -> None:
                task_id = next_task()
                gid = f"{step + 1}:{next(serial)}:{task_id}"
                groups[gid] = {"task": task_id, "members": [], "too_long": 0, "abandoned": False}
                backlog.extend([gid] * GROUP_SIZE)

            def abandon(gid: str, why: str) -> None:
                nonlocal abandoned
                groups[gid]["abandoned"] = True
                abandoned += 1
                print(f"[group {gid}] abandoned ({why}); {len(groups[gid]['members'])} valid rollouts discarded, "
                      f"next task takes its place", flush=True)
                open_group()

            for _ in range(tasks_per_step):
                open_group()
            reported_groups = 0
            while reported_groups < tasks_per_step:
                while backlog and len(running) < IN_FLIGHT:
                    gid = backlog.pop(0)
                    if groups[gid]["abandoned"]:
                        continue
                    running[pool.submit(one_episode, client, model, groups[gid]["task"], position, gid)] = gid
                    position += 1
                if not running:
                    raise SystemExit(f"step {step + 1}: no rollout in flight with {reported_groups}/{tasks_per_step} groups reported")
                finished, _ = wait(list(running), return_when=FIRST_COMPLETED)
                pause = False
                for future in finished:
                    gid = running.pop(future)
                    group = groups[gid]
                    try:
                        record = future.result()
                    except VersionStraddle:
                        dropped += 1
                        if not group["abandoned"]:
                            backlog.append(gid)
                    except Ungradable as error:
                        dropped += 1
                        if not group["abandoned"]:
                            abandon(gid, f"ungradable: {error}")
                    except SampleTooLong as error:
                        dropped += 1
                        if not group["abandoned"]:
                            group["too_long"] += 1
                            if group["too_long"] > GROUP_MAX_TOO_LONG:
                                abandon(gid, f"{group['too_long']} too-long rollouts > {GROUP_MAX_TOO_LONG}: {error}")
                            else:
                                backlog.append(gid)
                    except (InfrastructureFailure, ReefClientError, OSError, KeyError, IndexError, TypeError) as error:
                        failures += 1
                        streak += 1
                        pause = True
                        print(f"episode failed: {type(error).__name__}: {error}", flush=True)
                        if not group["abandoned"]:
                            backlog.insert(0, gid)
                    else:
                        streak = 0
                        if group["abandoned"]:
                            continue
                        group["members"].append(record)
                        if len(group["members"]) == GROUP_SIZE:
                            report_group(client, gid, group["members"])
                            reported_groups += 1
                            done += GROUP_SIZE
                if streak >= MAX_FAILURE_STREAK:
                    raise SystemExit(f"{streak} episodes failed in a row; the serving stack is down")
                if pause:
                    time.sleep(FAILURE_PAUSE_S)
            for future in running:  # rollouts of abandoned groups still running: finish them, never report
                try:
                    future.result()
                except Exception:  # noqa: BLE001
                    pass
            print(f"step {step + 1}: {tasks_per_step} groups reported ({done}/{BUDGET} episodes); totals: "
                  f"{failures} failures, {dropped} dropped rollouts, {abandoned} abandoned groups", flush=True)
    return done


def write_record(record: dict, episode: Episode) -> None:
    with records_lock:
        RECORDS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(RECORDS_PATH, "a") as out:
            out.write(json.dumps(record) + "\n")
        with open(EPISODES_PATH, "a") as out:
            out.write(json.dumps({"position": record["position"], "task_id": record["task_id"],
                                  "messages": episode.messages, "turns": episode.turns,
                                  "dispatches": episode.dispatches, "tracker": episode.tracker}) + "\n")


class TrainerPacer:
    """Hold new submissions while more than AHEAD batches are out beyond the trainer (the FinQA driver's)."""

    def __init__(self, progress_file: str | None) -> None:
        self.progress_file = progress_file
        self.started_at = time.time()
        self.credit = 0

    def trained_steps(self) -> tuple[int, float] | None:
        if not self.progress_file:
            return None
        try:
            with open(self.progress_file) as handle:
                steps = int(handle.read().strip() or 0)
            return steps, time.time() - os.path.getmtime(self.progress_file)
        except (OSError, ValueError):
            return 0, time.time() - self.started_at

    def wait(self, completed: int) -> None:
        while True:
            progress = self.trained_steps()
            if progress is None:
                return
            steps, idle = progress
            if completed < (steps + 1 + AHEAD) * BATCH + self.credit:
                return
            if idle > STALL_S:
                self.credit += BATCH
                print(f"pace: trainer idle {idle:.0f}s at step {steps}; releasing one more batch", flush=True)
                continue
            time.sleep(10)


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
        # The first batch samples the base; the scenario only exists once its first request arrives,
        # so asking for its releases before that returns 404 (multi-table sync run, 2026-09-30).
        return
    started = time.time()
    while True:
        trained = training_release_count()
        if trained is not None and trained >= steps:
            print(f"sync: step {steps} published after {time.time() - started:.0f}s; sampling batch {steps + 1}", flush=True)
            return
        if time.time() - started > TRAIN_DRAIN_TIMEOUT_S:
            raise SystemExit(f"sync: step {steps} not published within {TRAIN_DRAIN_TIMEOUT_S}s (trained={trained})")
        time.sleep(15)


def main() -> None:
    if not (APPWORLD_VENV / "bin" / "appworld").is_file():
        raise SystemExit(f"expected the AppWorld CLI at {APPWORLD_VENV}/bin/appworld (APPWORLD_VENV)")
    # The prompt's app list: read once here, so a broken venv stops the run before any episode.
    try:
        app_count = len(json.loads(load_app_descriptions(APPWORLD_VENV)))
    except RuntimeError as error:
        raise SystemExit(f"app descriptions: {error}") from error
    problems = load_problems()
    # SAO_BUDGET counts REPORTED episodes. A dropped episode that is not re-queued (too_long, ungradable) used to
    # spend one of the BUDGET order slots, so a length-filtered run ran out of tasks and stopped short of BUDGET
    # (the 2026-12-02 2gpu async smoke: 50 of 80). The order now continues from the same seeded stream after its
    # first BUDGET tasks (which are unchanged), so every run reports BUDGET episodes = BUDGET / BATCH steps.
    stream = None if DIFFICULTY_SAMPLING else problem_stream(problems)
    order = [] if stream is None else list(itertools.islice(stream, BUDGET))[START_DONE:]
    sampler = (DifficultySampler(problems, DIFFICULTY_HISTORY, DIFFICULTY_WINDOW, DIFFICULTY_FLOOR, SEED + START_DONE)
               if DIFFICULTY_SAMPLING else None)
    if START_DONE and not SYNC_BATCHES:
        raise SystemExit("SAO_START_DONE (attach mode) needs --sync: batch numbering follows the trained steps")
    if GROUP_SIZE < 1:
        raise SystemExit(f"--group_size must be >= 1, got {GROUP_SIZE}")
    if GROUP_SIZE > 1:
        if not SYNC_BATCHES or DIFFICULTY_SAMPLING or START_DONE:
            raise SystemExit("--group_size needs --sync, no --difficulty_sampling and SAO_START_DONE 0")
        if BATCH % GROUP_SIZE or BUDGET % BATCH:
            raise SystemExit(f"--group_size {GROUP_SIZE}: SAO_BATCH {BATCH} must be a multiple of it and SAO_BUDGET "
                             f"{BUDGET} a multiple of SAO_BATCH")
        # One task per group: the order holds BUDGET / G tasks (10 epochs of train90 for 7,200 episodes at G = 8).
        order = list(itertools.islice(problem_stream(problems), BUDGET // GROUP_SIZE))
        stream = problem_stream(problems)
        for _ in range(len(order)):
            next(stream)
    for port in range(APPWORLD_PORT_BASE, APPWORLD_PORT_BASE + IN_FLIGHT):
        ports.put(port)
    client = ReefClient(SERVICE_URL, token=TOKEN, timeout_s=CALL_TIMEOUT_S)
    model = os.environ.get("SAO_MODEL_NAME", "reef")
    pacer = TrainerPacer(PROGRESS_FILE)
    print(
        f"pool={len(problems)} tasks, budget={BUDGET}, batch={BATCH}, in_flight={IN_FLIGHT}, "
        f"temperature={TEMPERATURE}, top_p={TOP_P}, context={CONTEXT_TOKENS}, appworld={APPWORLD_ROOT}, "
        f"sync_batches={SYNC_BATCHES}, no_think={NO_THINK}, difficulty_sampling={DIFFICULTY_SAMPLING}, "
        f"start_done={START_DONE}, container_servers={CONTAINER_SERVERS}"
        f"{f' ({SERVER_IMAGE}, memory {SERVER_MEMORY}, pids {SERVER_PIDS})' if CONTAINER_SERVERS else ''}, "
        f"episode_timeout_s={EPISODE_TIMEOUT_S:g}, prompt_apps={app_count}, group_size={GROUP_SIZE}"
        f"{f' ({BATCH // GROUP_SIZE} tasks per step, max {GROUP_MAX_TOO_LONG} too-long re-runs per group)' if GROUP_SIZE > 1 else ''}",
        flush=True,
    )
    if GROUP_SIZE > 1:
        done = run_grouped(client, model, order, stream)
        print(f"finished: {done} episodes reported in groups of {GROUP_SIZE}", flush=True)
        wait_for_training(done // BATCH)
        return
    if sampler is not None:
        seeded = sum(len(v) for v in sampler.rewards.values())
        print(f"difficulty: {seeded} history rewards from {len(DIFFICULTY_HISTORY)} file(s), window={DIFFICULTY_WINDOW}, "
              f"floor={DIFFICULTY_FLOOR}", flush=True)

    done = START_DONE
    failures = dropped = streak = 0
    batch_tasks: dict[int, set[str]] = {}
    problems_by_future: dict[Future, str] = {}

    def settle(futures) -> tuple[list[str], list[str]]:
        nonlocal done, failures, dropped, streak
        retry_front, retry_back = [], []
        for future in futures:
            task_id = problems_by_future.pop(future)
            try:
                record = future.result()
            except VersionStraddle:
                dropped += 1
                retry_back.append(task_id)
            except Ungradable as error:
                dropped += 1
                print(f"ungradable, not retried: {error}", flush=True)
            except SampleTooLong as error:
                dropped += 1
                print(f"too long, not retried: {error}", flush=True)
            except (InfrastructureFailure, ReefClientError, OSError, KeyError, IndexError, TypeError) as error:
                failures += 1
                streak += 1
                retry_front.append(task_id)
                print(f"episode failed: {type(error).__name__}: {error}", flush=True)
            else:
                done += 1
                streak = 0
                if sampler is not None:
                    sampler.record(task_id, float(record["reward"]))
        if streak >= MAX_FAILURE_STREAK:
            raise SystemExit(f"{streak} episodes failed in a row; the serving stack is down")
        if retry_front:
            time.sleep(FAILURE_PAUSE_S)
        return retry_front, retry_back

    with ThreadPoolExecutor(max_workers=IN_FLIGHT) as pool:
        pending: set[Future] = set()
        queue = list(order)
        position = START_DONE
        while done < BUDGET:
            room = IN_FLIGHT
            batch = done // BATCH
            if SYNC_BATCHES:
                if not pending and done % BATCH == 0:
                    wait_for_publication(batch)  # nothing in flight: the next batch starts on the new weights
                room = BATCH - (done - batch * BATCH) - len(pending)  # episodes this batch still needs
            else:
                room = BUDGET - done - len(pending)  # never more episodes in flight than the budget still needs
            while len(pending) < IN_FLIGHT and room > 0:
                if not queue and stream is not None:
                    queue.append(next(stream))  # past the first BUDGET tasks: only after non-re-queued drops
                if not queue and sampler is None:
                    break
                if not SYNC_BATCHES:
                    pacer.wait(done)
                if sampler is not None and not queue:
                    queue.append(sampler.draw(batch_tasks.setdefault(batch, set()) | set(problems_by_future.values()), batch))
                task_id = queue.pop(0)
                batch_tasks.setdefault(batch, set()).add(task_id)
                if task_id in ungradable:
                    continue
                room -= 1
                future = pool.submit(one_episode, client, model, task_id, position)
                problems_by_future[future] = task_id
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
