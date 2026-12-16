"""Shared by the tau2 training driver (stream_tau2.py) and the evaluation (eval/eval_tau2.py): one tau2 episode.

An episode is tau2's own text simulation, run through its official per-task entry point
(tau2.runner.batch.run_single_task, tau2-bench d9222900): its environment, its user simulator, its orchestrator and
its evaluator. Only the agent's model call is ours. The agent is tau2's LLMAgent (system prompt, policy, tools,
message history all upstream) with _generate_next_message replaced by a call to a Backend:

  ReefBackend     training: Reef's /v1/chat/completions, one receipt (agent record) per call
  OpenAIBackend   evaluation: an OpenAI-compatible server (SGLang with the LoRA adapters)
  LiteLLMBackend  debugging: a hosted model through tau2's own generate() (no Reef, no GPU)

Every backend renders the same request: the conversation as tau2 converts it for litellm, the domain tools as
OpenAI function schemas, thinking off (chat_template_kwargs), max_tokens = the smaller of the per-turn cap and what
is left of the context after the prompt, counted with the policy's chat template as Reef renders it. A prompt that no
longer fits ends the episode as context_overflow; a tool call whose arguments are not JSON ends it as
malformed_tool_call. Both are scored 0, which is what tau2 gives any episode that does not end with an agent or user
stop.

Reef assembles a multi-turn sample from the turns' records only if every request extends the previous request by the
previous reply. The agent checks that property locally for every call (EpisodeContext.prefix_violations).
"""

from __future__ import annotations

import asyncio
import itertools
import json
import os
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger

#: tau2 reads TAU2_DATA_DIR once, at import. Default: the pinned export setup_tau2_venv.sh made next to this file.
PINNED_DATA = Path(__file__).resolve().parent / ".tau2-d9222900" / "data"
os.environ.setdefault("TAU2_DATA_DIR", str(PINNED_DATA))

from tau2.agent.llm_agent import LLMAgent  # noqa: E402
from tau2.data_model.message import AssistantMessage, MultiToolMessage, ToolCall, UserMessage
from tau2.data_model.semantic_communication import CommunicateScorer, CommunicateScoring, SemanticCommunicateSettings
from tau2.data_model.simulation import TextRunConfig
from tau2.data_model.tasks import Task
from tau2.evaluator import evaluator_nl_assertions
from tau2.evaluator.evaluator import EvaluationType
from tau2.registry import registry
from tau2.runner.batch import run_single_task
from tau2.utils.llm_utils import generate, to_litellm_messages

DOMAINS = ("airline", "retail", "telecom")
AGENT_NAME = "sao_reef_agent"
CHAT_TEMPLATE_KWARGS = {"enable_thinking": False}
CONTEXT_MARGIN = 64  # tolerance between the local chat-template count and the engine's
#: Words in an engine rejection that mean the conversation outgrew the context window: the model's doing.
CONTEXT_OVERFLOW_MARKERS = ("context length", "context_length", "maximum context", "longer than the maximum", "too long")
#: tau2's run defaults (TextRunConfig at d9222900): max_steps 200, max_errors 10, seed 300.
TAU2_SEED = 300


class InfrastructureFailure(RuntimeError):
    """A model call, the user simulator or a judge failed for a reason outside the policy; retried, not scored."""


class ContextOverflow(RuntimeError):
    """The conversation no longer fits the context window: the episode ends, scored 0."""


class PolicyEnded(RuntimeError):
    """The policy's reply cannot continue the conversation: the episode ends here, scored 0 (stop_reason names why)."""

    stop_reason = "policy_ended"


class MalformedToolCall(PolicyEnded):
    """A tool call whose arguments are not a JSON object (e.g. cut off by max_tokens)."""

    stop_reason = "malformed_tool_call"


class EmptyReply(PolicyEnded):
    """Neither text nor a tool call: tau2's user simulator would reject the message."""

    stop_reason = "empty_reply"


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
                    pass
            normalized.append({**call, "function": function})
        view.append({**message, "tool_calls": normalized})
    return view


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


class PromptCounter:
    """Counts a request's prompt tokens with the policy's chat template, rendered as Reef renders it (thinking off)."""

    def __init__(self, model_path: str) -> None:
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_path)

    def __call__(self, messages: list[dict], tools: list[dict]) -> int:
        # transformers 5 returns a BatchEncoding here, whose len() is its number of keys: count input_ids.
        encoded = self.tokenizer.apply_chat_template(template_view(messages), tools=tools, add_generation_prompt=True,
                                                     tokenize=True, return_dict=True, **CHAT_TEMPLATE_KWARGS)
        return len(encoded["input_ids"])

    def sample_tokens(self, messages: list[dict], tools: list[dict]) -> int:
        """Tokens of the whole conversation (prompt + every reply): the length of the trained sample."""
        encoded = self.tokenizer.apply_chat_template(template_view(messages), tools=tools, add_generation_prompt=False,
                                                     tokenize=True, return_dict=True, **CHAT_TEMPLATE_KWARGS)
        return len(encoded["input_ids"])


@dataclass
class Settings:
    context_tokens: int
    turn_max_tokens: int
    temperature: float
    top_p: float
    counter: PromptCounter


class Backend:
    """One policy call: (litellm-format messages, OpenAI tool schemas, max_tokens) -> (assistant message dict, meta)."""

    def complete(self, messages: list[dict], tools: list[dict], max_tokens: int, settings: Settings,
                 tau2_messages: list, tau2_tools: list) -> tuple[dict, dict]:
        raise NotImplementedError


class ReefBackend(Backend):
    """Training: Reef's /v1/chat/completions for the scenario, one receipt per call (as stream_appworld.ReefChat)."""

    def __init__(self, client: Any, scenario: str, model: str) -> None:
        self.client = client
        self.scenario = scenario
        self.model = model

    def complete(self, messages, tools, max_tokens, settings, tau2_messages, tau2_tools):
        from reef_client import ReefClientError

        payload = {"model": self.model, "messages": messages, "tools": tools, "temperature": settings.temperature,
                   "top_p": settings.top_p, "max_tokens": max_tokens, "chat_template_kwargs": CHAT_TEMPLATE_KWARGS}
        try:
            body, receipt = self.client.inference_with_record(self.scenario, "/v1/chat/completions", payload)
        except ReefClientError as error:
            if any(marker in error.body.lower() for marker in CONTEXT_OVERFLOW_MARKERS):
                raise ContextOverflow(str(error)) from error
            raise InfrastructureFailure(str(error)) from error
        except (OSError, TimeoutError) as error:
            raise InfrastructureFailure(f"{type(error).__name__}: {error}") from error
        choice = body["choices"][0]
        usage = body.get("usage") or {}
        return choice["message"], {"receipt": receipt, "runtime_load_id": response_runtime_load_id(body),
                                   "finish_reason": choice.get("finish_reason"),
                                   "prompt_tokens": usage.get("prompt_tokens"),
                                   "completion_tokens": usage.get("completion_tokens")}


class OpenAIBackend(Backend):
    """Evaluation: an OpenAI-compatible chat endpoint (the SGLang eval servers), served model name ``model``."""

    def __init__(self, base_url: str, model: str, seed: int | None = None, timeout_s: float = 1800) -> None:
        self.url = base_url.rstrip("/") + "/v1/chat/completions"
        self.model = model
        self.seed = seed
        self.timeout_s = timeout_s

    def complete(self, messages, tools, max_tokens, settings, tau2_messages, tau2_tools):
        payload = {"model": self.model, "messages": messages, "tools": tools, "temperature": settings.temperature,
                   "top_p": settings.top_p, "max_tokens": max_tokens, "chat_template_kwargs": CHAT_TEMPLATE_KWARGS}
        if self.seed is not None:
            payload["seed"] = self.seed
        request = urllib.request.Request(self.url, data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                body = json.loads(response.read())
        except urllib.error.HTTPError as error:
            text = error.read().decode(errors="replace")
            if any(marker in text.lower() for marker in CONTEXT_OVERFLOW_MARKERS):
                raise ContextOverflow(text[:500]) from error
            raise InfrastructureFailure(f"HTTP {error.code}: {text[:500]}") from error
        except (urllib.error.URLError, OSError, TimeoutError, ValueError) as error:
            raise InfrastructureFailure(f"{type(error).__name__}: {error}") from error
        choice = body["choices"][0]
        usage = body.get("usage") or {}
        return choice["message"], {"finish_reason": choice.get("finish_reason"),
                                   "prompt_tokens": usage.get("prompt_tokens"),
                                   "completion_tokens": usage.get("completion_tokens")}


class LiteLLMBackend(Backend):
    """Debugging without Reef or a GPU: a hosted model through tau2's own generate() (the upstream agent's call)."""

    def __init__(self, model: str, llm_args: dict | None = None) -> None:
        self.model = model
        self.llm_args = dict(llm_args or {})

    def complete(self, messages, tools, max_tokens, settings, tau2_messages, tau2_tools):
        try:
            reply = generate(model=self.model, tools=tau2_tools, messages=tau2_messages, call_name="agent_response",
                             **self.llm_args)
        except Exception as error:  # noqa: BLE001 - provider errors are infrastructure here
            raise InfrastructureFailure(f"{type(error).__name__}: {error}") from error
        message = to_litellm_messages([reply])[0]
        usage = reply.usage or {}
        return message, {"finish_reason": None, "prompt_tokens": usage.get("prompt_tokens"),
                         "completion_tokens": usage.get("completion_tokens")}


@dataclass
class EpisodeContext:
    """Per-episode state the agent fills in: one entry per model call, and the prefix check."""

    backend: Backend
    settings: Settings
    turns: list[dict] = field(default_factory=list)
    prefix_violations: int = 0
    last_request: list[dict] | None = None
    last_reply: dict | None = None
    final_messages: list[dict] = field(default_factory=list)
    tools: list[dict] = field(default_factory=list)


_current = threading.local()


def assistant_from_reply(reply: dict, turn: int) -> AssistantMessage:
    calls = []
    for index, call in enumerate(reply.get("tool_calls") or []):
        function = call.get("function") or {}
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError as error:
                raise MalformedToolCall(f"{function.get('name')}: arguments are not JSON: {arguments[:200]!r}") from error
        if not isinstance(arguments, dict):
            raise MalformedToolCall(f"{function.get('name')}: arguments are not an object: {arguments!r}"[:300])
        calls.append(ToolCall(id=call.get("id") or f"call_{turn}_{index}", name=function.get("name") or "",
                              arguments=arguments))
    content = reply.get("content")
    if not calls and not (content or "").strip():
        raise EmptyReply("the reply has neither text nor a tool call")
    return AssistantMessage(role="assistant", content=content, tool_calls=calls or None)


class SaoReefAgent(LLMAgent):
    """tau2's LLMAgent with its model call sent to the episode's Backend (everything else upstream)."""

    def _generate_next_message(self, message, state) -> AssistantMessage:
        if isinstance(message, UserMessage) and message.is_audio:
            raise ValueError("audio user messages are not supported")
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)
        context: EpisodeContext = _current.episode
        tau2_messages = state.system_messages + state.messages
        messages = to_litellm_messages(tau2_messages)
        tools = [tool.openai_schema for tool in self.tools]
        context.tools = tools
        if context.last_request is not None:
            expected = context.last_request + [context.last_reply]
            if messages[:len(expected)] != expected:
                context.prefix_violations += 1
        settings = context.settings
        prompt_tokens = settings.counter(messages, tools)
        room = settings.context_tokens - prompt_tokens - CONTEXT_MARGIN
        context.final_messages = messages
        if room <= 0:
            raise ContextOverflow(f"prompt of {prompt_tokens} tokens leaves no room in a {settings.context_tokens}-token context")
        max_tokens = min(settings.turn_max_tokens, room)
        reply, meta = context.backend.complete(messages, tools, max_tokens, settings, tau2_messages, self.tools)
        meta.update(prompt_tokens_local=prompt_tokens, max_tokens=max_tokens)
        context.turns.append(meta)
        assistant = assistant_from_reply(reply, len(context.turns))
        context.last_request = messages
        context.last_reply = to_litellm_messages([assistant])[0]
        context.final_messages = messages + [context.last_reply]
        return assistant


def create_sao_reef_agent(tools, domain_policy, **kwargs):
    return SaoReefAgent(tools=tools, domain_policy=domain_policy, llm=kwargs.get("llm") or "policy",
                        llm_args=kwargs.get("llm_args"),
                        additional_stop_tool_names=kwargs.get("additional_stop_tool_names", frozenset()))


_registered = threading.Lock()


def register_agent() -> None:
    with _registered:
        if AGENT_NAME not in registry.get_agents():
            registry.register_agent_factory(create_sao_reef_agent, AGENT_NAME)


#: Every hosted role -- user simulator, retail NL-assertion judge, airline semantic COMMUNICATE judge -- is one
#: self-hosted Qwen3.8-27B model, thinking off, temperature 0 (user, 2026-12-09: no GPT model anywhere), served by
#: one vLLM endpoint (user, 2026-12-09 16:07: .16:1700 only). A comma list of identical endpoints is also accepted:
#: each episode then takes the next endpoint in turn for its user simulator and COMMUNICATE judge, and NL-assertion
#: judge calls alternate per call.
HOSTED_LLM = os.environ.get("SAO_HOSTED_LLM", "openai/Qwen/Qwen3.8-27B-FP8")
HOSTED_API_BASES = tuple(b for b in os.environ.get(
    "SAO_HOSTED_API_BASE", "http://10.225.68.16:1700/v1").split(",") if b)
HOSTED_API_BASE = ",".join(HOSTED_API_BASES)  # for log lines
_next_base = itertools.cycle(HOSTED_API_BASES)
_next_base_lock = threading.Lock()
#: Credentials of a hosted OpenAI/Azure route: removed from the environment, so no call can fall back to a GPT model.
OPENAI_ROUTE_VARS = ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_API_BASE", "AZURE_OPENAI_API_KEY", "AZURE_API_KEY",
                     "AZURE_API_BASE", "AZURE_OPENAI_ENDPOINT")


def hosted_args(api_base: str | None = None) -> dict:
    """litellm kwargs of the hosted model (a fresh dict per caller); without api_base, the next endpoint in turn."""
    if api_base is None:
        with _next_base_lock:
            api_base = next(_next_base)
    return {"temperature": 0.0, "api_base": api_base, "api_key": os.environ.get("SAO_HOSTED_API_KEY", "yyy"),
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}


class _RotatingHostedArgs(Mapping):
    """tau2's NL-assertion judge unpacks a module-global kwargs dict (**DEFAULT_LLM_NL_ASSERTIONS_ARGS) on every call:
    a mapping whose api_base advances once per unpacking spreads those calls over the endpoints."""

    _KEYS = ("temperature", "api_base", "api_key", "extra_body")

    def __iter__(self):
        return iter(self._KEYS)

    def __len__(self) -> int:
        return len(self._KEYS)

    def keys(self):  # ** unpacking calls keys() once, then __getitem__ per key
        self._current = hosted_args()
        return list(self._KEYS)

    def __getitem__(self, key: str):
        current = getattr(self, "_current", None) or hosted_args()
        return current[key]


def configure_hosted() -> tuple[str, dict]:
    """Route every hosted tau2 call to HOSTED_LLM and return (model, litellm kwargs) for the user simulator and the
    COMMUNICATE judge. tau2 reads its NL-assertion judge from module globals of evaluator_nl_assertions (upstream
    default gpt-5.4-mini-2026-03-17 with {"reasoning_effort": "low"}): both are replaced here."""
    if "gpt" in HOSTED_LLM.lower() or not HOSTED_LLM.startswith("openai/"):
        raise SystemExit(f"SAO_HOSTED_LLM must be an openai/<served name> of the self-hosted vLLM endpoint, got {HOSTED_LLM}")
    if not HOSTED_API_BASES:
        raise SystemExit("SAO_HOSTED_API_BASE names no endpoint")
    for var in OPENAI_ROUTE_VARS:
        os.environ.pop(var, None)
    evaluator_nl_assertions.DEFAULT_LLM_NL_ASSERTIONS = HOSTED_LLM
    evaluator_nl_assertions.DEFAULT_LLM_NL_ASSERTIONS_ARGS = _RotatingHostedArgs()
    return HOSTED_LLM, hosted_args()


def check_hosted() -> None:
    """One plain call and one tool call (the telecom user simulator calls tools) through tau2's generate(); crash on
    an empty reply or a missing tool call."""
    from tau2.data_model.message import SystemMessage
    from tau2.environment.tool import Tool

    def check_status_bar() -> str:
        """Show the phone's status bar."""
        return "signal: 4 bars"

    for base in HOSTED_API_BASES:
        plain = generate(model=HOSTED_LLM, messages=[UserMessage(role="user", content="Reply with exactly: OK")],
                         call_name="preflight", **hosted_args(base))
        if not (plain.content or "").strip():
            raise SystemExit(f"hosted model {HOSTED_LLM} at {base} returned an empty reply (reasoning parser?)")
        tool = generate(model=HOSTED_LLM, tools=[Tool(check_status_bar)], call_name="preflight", **hosted_args(base),
                        messages=[SystemMessage(role="system", content="You are a phone user. Use your tools when asked."),
                                  UserMessage(role="user", content="Please check your status bar and tell me what it shows.")])
        if not tool.tool_calls:
            raise SystemExit(f"hosted model {HOSTED_LLM} at {base} made no tool call (needs "
                             f"--enable-auto-tool-choice and a tool-call parser); reply: {tool.content!r}")


def communicate_scoring(scorer: str, api_base: str | None = None) -> CommunicateScoring:
    """semantic (tau2's default): the hosted model judges each communicate fact; substring: tau2's exact matching."""
    if scorer == "substring":
        return CommunicateScoring(scorer=CommunicateScorer.SUBSTRING)
    if scorer == "semantic":
        return CommunicateScoring(judge=SemanticCommunicateSettings(model=HOSTED_LLM, model_args=hosted_args(api_base)))
    raise SystemExit(f"communicate scorer must be semantic or substring, got {scorer}")


def hosted_episode(scorer: str) -> tuple[dict, CommunicateScoring]:
    """One episode's user-simulator kwargs and communicate scoring, both on the next endpoint in turn. (Taking the
    two from separate turns of the rotation sent every user simulator to the same endpoint when there are two.)"""
    with _next_base_lock:
        base = next(_next_base)
    return hosted_args(base), communicate_scoring(scorer, base)


def load_tasks(split: str, domains: tuple[str, ...] = DOMAINS) -> dict[str, Task]:
    """'domain:task_id' -> Task for the official split (split_tasks.json of each domain), in file order."""
    tasks: dict[str, Task] = {}
    for domain in domains:
        by_id = {task.id: task for task in registry.get_tasks_loader(domain)()}
        splits = registry.get_task_splits_loader(domain)()
        if split not in splits:
            raise SystemExit(f"{domain} has no split {split!r} (has {sorted(splits)})")
        for task_id in splits[split]:
            tasks[f"{domain}:{task_id}"] = by_id[task_id]
    if not tasks:
        raise SystemExit(f"split {split!r} of {domains} is empty")
    return tasks


@dataclass
class EpisodeResult:
    reward: float
    stop_reason: str
    reward_info: dict | None
    context: EpisodeContext
    messages: list[dict]
    seconds: float


def run_episode(key: str, task: Task, backend: Backend, settings: Settings, *, user_llm: str, user_llm_args: dict,
                scoring: CommunicateScoring, seed: int = TAU2_SEED) -> EpisodeResult:
    """One tau2 episode of task ``key`` ('domain:task_id'). Raises InfrastructureFailure for retryable failures."""
    domain = key.split(":", 1)[0]
    register_agent()
    context = EpisodeContext(backend=backend, settings=settings)
    _current.episode = context
    started = time.time()
    loop = asyncio.new_event_loop()  # as tau2's batch runner: one event loop per worker thread
    asyncio.set_event_loop(loop)
    config = TextRunConfig(domain=domain, agent=AGENT_NAME, user="user_simulator", llm_agent="policy",
                           llm_args_agent={}, llm_user=user_llm, llm_args_user=dict(user_llm_args),
                           communicate_scoring=scoring, seed=seed)
    try:
        simulation = run_single_task(config, task, seed=seed, evaluation_type=EvaluationType.ALL)
    except ContextOverflow:
        return EpisodeResult(0.0, "context_overflow", None, context, context.final_messages, time.time() - started)
    except PolicyEnded as error:
        return EpisodeResult(0.0, error.stop_reason, {"note": str(error)}, context, context.final_messages,
                             time.time() - started)
    except InfrastructureFailure:
        raise
    except Exception as error:  # noqa: BLE001 - user simulator / judge provider errors: retried
        raise InfrastructureFailure(f"{type(error).__name__}: {error}"[:2000]) from error
    finally:
        _current.episode = None
        asyncio.set_event_loop(None)
        loop.close()
    if simulation.reward_info is None:
        raise InfrastructureFailure(f"{key}: tau2 returned no reward")
    reward_info = simulation.reward_info.model_dump(mode="json")
    stop = simulation.termination_reason.value if simulation.termination_reason is not None else "unknown"
    messages = to_litellm_messages(simulation.messages)
    return EpisodeResult(float(simulation.reward_info.reward), stop, reward_info, context, messages,
                         time.time() - started)


def quiet_tau2_logs(level: str = "WARNING") -> None:
    """tau2 logs every simulation step at DEBUG through loguru; keep warnings only. tau2's per-call cost lookup logs an
    ERROR for every call to a model litellm has no price for (the self-hosted Qwen3.8): dropped."""
    import sys

    logger.remove()
    logger.add(sys.stderr, level=level,
               filter=lambda record: not (record["function"] == "get_response_cost" and "isn't mapped" in record["message"]))


def require_data_dir() -> Path:
    data = os.environ.get("TAU2_DATA_DIR")
    if not data or not Path(data, "tau2", "domains", "airline", "split_tasks.json").is_file():
        raise SystemExit("TAU2_DATA_DIR must point at the pinned tau2 data (exp_scripts/tau2/.tau2-<commit>/data); "
                         "see setup_tau2_venv.sh")
    return Path(data)
