"""Evaluate one served model on a tau2 split (default: the official test split, airline 20 + retail 40 + telecom 40).

    TAU2_DATA_DIR=... python eval_tau2.py --urls http://127.0.0.1:31100,http://127.0.0.1:31101 --model s60 --out EVAL/s60

Each task runs once (pass^1) through tau2_common.run_episode, the training episode with the policy served by an
OpenAI-compatible server (serve_tau2_eval.sh: SGLang of the training image, LoRA unmerged) instead of Reef: tau2's
environment, user simulator, orchestrator and evaluator (run defaults max_steps 200, max_errors 10, seed 300), the
domain tools as native function tools, thinking off, a 32,768-token context, at most 4,096 generated tokens per call.
Protocol: greedy (temperature 0, top_p 1, seed 1234), as the AppWorld evaluations. The user simulator and the judges
are the training run's hosted model (tau2_common.configure_hosted: one Qwen3.8-27B vLLM endpoint, thinking off,
temperature 0; SAO_HOSTED_LLM / SAO_HOSTED_API_BASE as in stream_tau2.py; no GPT model anywhere).

Output: OUT/episodes.jsonl (one line per finished task, with the conversation; the script resumes from it) and
OUT/result.json: SR (reward == 1, i.e. every reward-basis component passed) and average reward, overall and per domain.
A task is tried up to --attempts times for infrastructure failures (server, user simulator, judge); if more than 5%
of the tasks still failed, the summary is written to result.INVALID.json instead.
"""

from __future__ import annotations

import argparse
import os
import json
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tau2_common as tc  # noqa: E402


def summarize(rows: list[dict], total: int) -> dict:
    by_domain: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_domain[row["key"].split(":", 1)[0]].append(row)

    def stats(items: list[dict]) -> dict:
        solved = sum(1 for r in items if r["reward"] == 1.0)
        return {"tasks": len(items), "solved": solved, "sr": solved / len(items) if items else None,
                "avg_reward": sum(r["reward"] for r in items) / len(items) if items else None,
                "stop_reasons": dict(sorted(Counter(r["stop"] for r in items).items()))}

    return {"overall": stats(rows), "domains": {d: stats(v) for d, v in sorted(by_domain.items())},
            "evaluated": len(rows), "expected": total}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--urls", required=True, help="comma-separated OpenAI-compatible server base URLs")
    parser.add_argument("--model", required=True, help="served model name (base, or a LoRA name)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--domains", default=",".join(tc.DOMAINS))
    parser.add_argument("--concurrency_per_url", type=int, default=12)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0, help="first N tasks only (a smoke); 0 = all")
    parser.add_argument("--context_tokens", type=int, default=32768)
    parser.add_argument("--turn_max_tokens", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--model_path", default="/home/yanan/reef-sao/models/qwen35-4b-851bf6e8-eosfix")
    parser.add_argument("--communicate_scorer", default=os.environ.get("SAO_COMMUNICATE_SCORER", "semantic"),
                        choices=("semantic", "substring"))
    args = parser.parse_args()
    tc.require_data_dir()
    tc.quiet_tau2_logs("ERROR")
    user_llm, user_llm_args = tc.configure_hosted()
    tc.check_hosted()
    tasks = tc.load_tasks(args.split, tuple(args.domains.split(",")))
    keys = list(tasks)[: args.limit] if args.limit else list(tasks)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    episodes = out / "episodes.jsonl"
    done = {}
    if episodes.exists():
        for line in episodes.read_text().splitlines():
            row = json.loads(line)
            done[row["key"]] = row
    todo = [k for k in keys if k not in done]
    urls = [u for u in args.urls.split(",") if u]
    settings = tc.Settings(args.context_tokens, args.turn_max_tokens, temperature=0.0, top_p=1.0,
                           counter=tc.PromptCounter(args.model_path))
    scoring = tc.communicate_scoring(args.communicate_scorer)
    lock = threading.Lock()
    failed: dict[str, str] = {}
    print(f"{args.model}: {len(keys)} tasks ({args.split}), {len(done)} already done, {len(todo)} to run on {urls}",
          flush=True)

    def one(index: int, key: str) -> None:
        backend = tc.OpenAIBackend(urls[index % len(urls)], args.model, seed=args.seed)
        error = ""
        for attempt in range(1, args.attempts + 1):
            user_args, episode_scoring = tc.hosted_episode(args.communicate_scorer)
            try:
                result = tc.run_episode(key, tasks[key], backend, settings, user_llm=user_llm,
                                        user_llm_args=user_args, scoring=episode_scoring)
            except tc.InfrastructureFailure as failure:
                error = str(failure)[:1000]
                time.sleep(30 * attempt)
                continue
            ctx = result.context
            row = {"key": key, "reward": result.reward, "stop": result.stop_reason, "turns": len(ctx.turns),
                   "attempt": attempt, "prefix_violations": ctx.prefix_violations,
                   "completion_tokens": sum(t.get("completion_tokens") or 0 for t in ctx.turns),
                   "prompt_tokens_last": ctx.turns[-1].get("prompt_tokens") if ctx.turns else None,
                   "reward_breakdown": (result.reward_info or {}).get("reward_breakdown"),
                   "seconds": round(result.seconds, 1), "messages": ctx.final_messages}
            with lock:
                with open(episodes, "a") as handle:
                    handle.write(json.dumps(row) + "\n")
                done[key] = row
            print(f"{args.model} {key[:60]} reward={result.reward:.1f} stop={result.stop_reason} turns={len(ctx.turns)}",
                  flush=True)
            return
        with lock:
            failed[key] = error
        print(f"{args.model} {key[:60]} FAILED after {args.attempts} attempts: {error[:300]}", flush=True)

    workers = max(1, args.concurrency_per_url * len(urls))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(one, i, k) for i, k in enumerate(todo)]):
            future.result()
    rows = [done[k] for k in keys if k in done]
    summary = summarize([{k: v for k, v in r.items() if k != "messages"} for r in rows], len(keys))
    summary.update(model=args.model, split=args.split, infra_failed=sorted(failed), protocol={
        "temperature": 0.0, "top_p": 1.0, "seed": args.seed, "context_tokens": args.context_tokens,
        "turn_max_tokens": args.turn_max_tokens, "hosted_llm": user_llm,
        "hosted_llm_args": {k: v for k, v in user_llm_args.items() if k not in ("api_key", "api_base")},
        "hosted_api_bases": list(tc.HOSTED_API_BASES),
        "roles": "user simulator + NL-assertion judge + communicate judge", "communicate_scorer": args.communicate_scorer,
        "tau2_data": str(tc.require_data_dir())})
    invalid = len(failed) > 0.05 * len(keys)
    (out / ("result.INVALID.json" if invalid else "result.json")).write_text(json.dumps(summary, indent=2) + "\n")
    o = summary["overall"]
    print(f"{args.model}: SR {o['solved']}/{o['tasks']} avg reward {o['avg_reward']}; infra failed {len(failed)}"
          f"{' -> INVALID' if invalid else ''}", flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
