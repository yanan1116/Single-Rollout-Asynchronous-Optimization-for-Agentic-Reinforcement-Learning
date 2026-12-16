"""Run a few tau2 episodes through tau2_common.run_episode without Reef: check the orchestration, the reward and the
prefix property, and measure the token lengths a training sample would have under the policy's chat template.

    TAU2_DATA_DIR=... .venv/bin/python debug_episodes.py --agent_hosted --tasks airline:0,retail:0 --out x.jsonl
    .venv/bin/python debug_episodes.py --agent_url http://127.0.0.1:31000 --agent_model base --split test --limit 4

--agent_hosted makes the hosted Qwen3.8 model (tau2_common.configure_hosted; no GPT model) the agent too, through
tau2's generate(); --agent_url an OpenAI-compatible server (e.g. the SGLang eval server). User simulator and judges
are always the hosted model. Token counts use the Qwen3.5-4B chat template either way, so
with a hosted agent they approximate the sample a Qwen policy with the same replies would produce.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import tau2_common as tc

QWEN35 = "/home/yanan/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--agent_hosted", action="store_true", help="the hosted Qwen3.8 model is the agent too")
    parser.add_argument("--agent_url", help="OpenAI-compatible server base URL for the agent")
    parser.add_argument("--agent_model", default="base", help="served model name with --agent_url")
    parser.add_argument("--split", default="train")
    parser.add_argument("--tasks", default="", help="comma-separated domain:task_id keys; default: the split's first --limit")
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--parallel", type=int, default=3)
    parser.add_argument("--communicate_scorer", default="semantic", choices=("semantic", "substring"))
    parser.add_argument("--context_tokens", type=int, default=32768)
    parser.add_argument("--turn_max_tokens", type=int, default=4096)
    parser.add_argument("--model_path", default=QWEN35)
    parser.add_argument("--out", required=True, help="JSONL: one line per episode (stats + messages)")
    args = parser.parse_args()
    if args.agent_hosted == bool(args.agent_url):
        raise SystemExit("pass exactly one of --agent_hosted, --agent_url")
    tc.require_data_dir()
    tc.quiet_tau2_logs()
    user_llm, user_llm_args = tc.configure_hosted()
    tasks = tc.load_tasks(args.split)
    keys = [k for k in args.tasks.split(",") if k] or list(tasks)[: args.limit]
    settings = tc.Settings(args.context_tokens, args.turn_max_tokens, temperature=1.0 if args.agent_url else 0.0,
                           top_p=1.0, counter=tc.PromptCounter(args.model_path))
    scoring = tc.communicate_scoring(args.communicate_scorer)

    def one(key: str) -> dict:
        backend = (tc.LiteLLMBackend(user_llm, dict(user_llm_args)) if args.agent_hosted
                   else tc.OpenAIBackend(args.agent_url, args.agent_model))
        started = time.time()
        user_args, episode_scoring = tc.hosted_episode(args.communicate_scorer)
        try:
            result = tc.run_episode(key, tasks[key], backend, settings, user_llm=user_llm,
                                    user_llm_args=user_args, scoring=episode_scoring)
        except tc.InfrastructureFailure as error:
            return {"key": key, "error": str(error)[:500], "seconds": round(time.time() - started, 1)}
        ctx = result.context
        sample = settings.counter.sample_tokens(ctx.final_messages, ctx.tools) if ctx.final_messages else 0
        encode = settings.counter.tokenizer.encode
        completion = sum(len(encode((m.get("content") or "") + json.dumps(m.get("tool_calls") or "")))
                         for m in ctx.final_messages if m["role"] == "assistant")
        return {"key": key, "reward": result.reward, "stop": result.stop_reason, "turns": len(ctx.turns),
                "prefix_violations": ctx.prefix_violations, "sample_tokens": sample,
                "first_prompt_tokens": ctx.turns[0]["prompt_tokens_local"] if ctx.turns else None,
                "policy_reply_tokens_approx": completion, "seconds": round(result.seconds, 1),
                "reward_basis": (result.reward_info or {}).get("reward_basis"),
                "reward_breakdown": (result.reward_info or {}).get("reward_breakdown"),
                "messages": ctx.final_messages}

    with ThreadPoolExecutor(max_workers=args.parallel) as pool, open(args.out, "a") as out:
        for row in pool.map(one, keys):
            out.write(json.dumps(row) + "\n")
            print({k: v for k, v in row.items() if k != "messages"}, flush=True)


if __name__ == "__main__":
    main()
