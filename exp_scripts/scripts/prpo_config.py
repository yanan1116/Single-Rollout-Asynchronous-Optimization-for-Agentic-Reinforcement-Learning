"""Turn a SAO serve config into its PRPO twin, in place: the launchers' ALGO=prpo switch (user, 2026-12-04).

    python3 scripts/prpo_config.py <serve.yaml>                    # rewrites the file; exits 1 if any edit does not apply
    python3 scripts/prpo_config.py <serve.yaml> --advantage grpo   # the GRPO twin (user, 2026-12-09)

PRPO (``--sao-advantage prpo`` in recipes/sao/slime) is rLLM's critic-free single-rollout estimator: each rollout's
advantage is its reward normalized over the step's batch, trained with PPO's clipped surrogate. Everything else of
the SAO config stays as it is (model, LoRA, lr, batch, lengths, sampling, topology), so a PRPO run and a SAO run
from the same config differ only in the estimator. The edits, all inside training.options:

  add      sao-advantage: prpo                     (after loss-type)
  set      eps-clip "0.2", eps-clip-high "0.28"     (rLLM's PRPO clip band; SAO's DIS band is 0.3 / 5.0)
  set      num-critic-only-steps "0"                (no critic, no warm-up)
  remove   use-critic, critic-steps-per-actor, critic-lr, sao-length-adaptive-lambda, sao-lambda-alpha,
           gamma, lambd                             (critic and GAE settings)

--advantage grpo writes ``sao-advantage: grpo`` instead and changes nothing else: GRPO is PRPO's config with the
advantage computed per task group by the driver (stream_appworld.py --group_size) and used as is by the trainer.

The file is edited line by line, so its comments stay; every edit must match exactly one line. A header line
names the transformation. Standard library only.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REMOVE = (
    "use-critic",
    "critic-steps-per-actor",
    "critic-lr",
    "sao-length-adaptive-lambda",
    "sao-lambda-alpha",
    "gamma",
    "lambd",
)
SET = {"eps-clip": '"0.2"', "eps-clip-high": '"0.28"', "num-critic-only-steps": '"0"'}
OPTION = re.compile(r"^(?P<indent>\s+)(?P<key>[a-z0-9-]+):(?P<value>[^#]*?)(?P<comment>\s*#.*)?$")


def to_prpo(text: str, advantage: str = "prpo") -> str:
    if advantage not in ("prpo", "grpo"):
        raise SystemExit(f"--advantage must be prpo or grpo, got {advantage}")
    lines = text.splitlines()
    if any(re.match(r"^\s+sao-advantage:", line) for line in lines):
        raise SystemExit("the config already sets sao-advantage; expected a SAO config")
    seen = {key: 0 for key in (*REMOVE, *SET, "loss-type")}
    out: list[str] = []
    for line in lines:
        match = OPTION.match(line)
        key = match["key"] if match else None
        if key in REMOVE:
            seen[key] += 1
            continue
        if key in SET:
            seen[key] += 1
            out.append(f"{match['indent']}{key}: {SET[key]}  # {advantage.upper()} (scripts/prpo_config.py)")
            continue
        out.append(line)
        if key == "loss-type":
            seen[key] += 1
            out.append(f"{match['indent']}sao-advantage: {advantage}  # " + (
                "PRPO: critic-free, batch-normalized reward" if advantage == "prpo"
                else "GRPO: critic-free, the driver's group-normalized reward used as is"))
    wrong = {key: count for key, count in seen.items() if count != 1}
    if wrong:
        raise SystemExit(f"each edited option must appear exactly once; found {wrong}")
    header = f"# {advantage.upper()} twin of a SAO config, written by exp_scripts/scripts/prpo_config.py (ALGO={advantage})."
    return "\n".join([header, *out]) + "\n"


def main() -> None:
    argv = sys.argv[1:]
    advantage = "prpo"
    if len(argv) == 3 and argv[1] == "--advantage":
        advantage = argv[2]
    elif len(argv) != 1:
        raise SystemExit(__doc__)
    path = Path(argv[0])
    path.write_text(to_prpo(path.read_text(), advantage))


if __name__ == "__main__":
    main()
