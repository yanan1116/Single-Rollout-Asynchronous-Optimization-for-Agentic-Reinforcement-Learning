# Single-Rollout Asynchronous Optimization for Agentic Reinforcement Learning

A self-contained reproduction of Single-Rollout Asynchronous Optimization (SAO, [arXiv:2607.07508](https://arxiv.org/abs/2607.07508)). 

The SAO paper trains Qwen3-30B-A3B after a tool-integrated-reasoning SFT, with Python tools, full-parameter updates, a 128k window, 128 rollouts per step and about 1,000 steps. This repository is for low-resource reproduction and investigation: trains Qwen3.5-4B with LoRA on two 48 GB GPUs with a 32k window. The critic warm-up and the SAO objective settings are the paper's.

This repo employs three benchmarks: 
- **agentic tasks**: [AppWorld](https://appworld.dev/appworld/), multi-turn `react_code` agent tasks: the model writes Python that calls the APIs of 9 simulated apps, for at most 50 tool calls per task. Reward is the fraction of the task's hidden unit tests that pass; a task counts as solved (TGC) only if all pass. Train on AppWorld's train split: 90 tasks (30 scenarios of 3 task variants each). 
- **math reasoning**: single-turn problems with an integer final answer, graded by strict answer match (reward 1 or 0). Train on 4,000 problems sampled (seed 0) from [DeepMath-103K](https://huggingface.co/datasets/zwhe99/DeepMath-103K) (103,022 problems, decontaminated against AIME by its authors). Filter: an integer answer of at least 2 (22,654 problems), difficulty 5 to 8 (17,169), and no problem that repeats an AIME 2024/2025 problem; the 4,000 are a random sample of what remains. Evaluate on the 60 AIME problems of 2024 (30, [AI-MO/aimo-validation-aime](https://huggingface.co/datasets/AI-MO/aimo-validation-aime)) and 2025 (30, [MathArena/aime_2025](https://huggingface.co/datasets/MathArena/aime_2025)), never trained on. `exp_scripts/math/prepare_data.py` builds both files;
- **code generation**: DeepCoder ([agentica-org/DeepCoder-Preview-Dataset](https://huggingface.co/datasets/agentica-org/DeepCoder-Preview-Dataset)), single-turn competitive programming graded by running each problem's hidden tests (reward 1 only if all pass). Train on the 24,287-problem train split (PrimeIntellect, TACO, LiveCodeBench v5); evaluate on the held-out 687-problem test split (Codeforces, LiveCodeBench v5). Porting in progress.

All benchmarks have a switch between synchronous and asynchronous training, so the two modes can be compared with everything else equal.

Status: migrated, testing in progress. See [Status and known gaps](#status-and-known-gaps), originally forked from [Reef](https://github.com/Human-Agent-Society/reef)

## Provenance

| Part | Source |
|---|---|
| `reef/`, `recipes/sao/`, `docker/`, `tests/` | Reef `db40dcf2` (2026-10-27): upstream [Human-Agent-Society/reef](https://github.com/Human-Agent-Society/reef) `bdb81e86` (2026-10-09) plus 35 of our own commits |
| Image code | `reef/` equals Reef `76fb540e`, the code inside image `reef:sao-76fb540e`. `db40dcf2` adds only the ECHO switch to `recipes/sao/slime/`, off by default |
| `third_party/reef-client/` | reef-client `b7bfd4ee`, vendored as plain files (Reef pins it as a git submodule; this repository has no submodules) |
| `exp_scripts/appworld/`, `exp_scripts/configs/`, `exp_scripts/math/` | our experiment scripts, from the working tree of 2026-12-01 |
| `exp_scripts/appworld/eval/` | the AppWorld evaluation program from our rllm repository (`exp_scripts/appworld-prpo-run/`, 2026-12-01), with the rLLM dependency removed |

Reef is licensed under Apache-2.0 (see `LICENSE`). This fork keeps the license and the original copyright notices. The changes are listed in `NOTICE`.

Validation of the stack: on this code (image `reef:sao-76fb540e`), the AppWorld run `appworld-qwen35-tp2-warmup40-ds-b15-20261106T151238` trained 180 of 180 steps with the critic warm-up and no crash. Its best checkpoint solved 125 of 252 tasks (dev + test_normal + test_challenge, scenario-level split).


## Layout

```text
reef/                         Reef core (frozen at 76fb540e)
recipes/sao/                  SAO recipe: objective, processor, Slime backend (+ PVF, ECHO switches, off by default)
  examples/imo_answerbench/   upstream single-turn example: stream.py driver, grader, evaluate.py
third_party/reef-client/      reef-client b7bfd4ee
docker/Dockerfile.reef        image build (reef:sao-<commit>)
exp_scripts/                  mounted at /repro inside the stack container
  scripts/start_stack.sh        starts the Reef stack container (TE FA2 patch, ECHO mounts, keep dir)
  scripts/build_image_head.sh   builds reef:sao-<commit> from docker/Dockerfile.reef
  configs/                      AppWorld SAO configs (tp2 = default; warmup40, ds, smoke variants)
  finqa -> finqa_singletable/   sao_multiturn.py: MultiTurnSAORecipe (multi-turn SAO), venv setup for the host driver
  deepcoder/sidecar.py          copies kept checkpoints and adapters out of the stack
  appworld/                     AppWorld driver (stream_appworld.py), react_code harness, launchers
    eval/                       AppWorld evaluation: vLLM + LoRA per GPU, queue followers, splits, summary
  math/                         math line: launch.sh (MODE=sync|async), configs/math-sao.yaml, drivers, AIME evaluation
  patches/te-2.16.1-fa2-sm89-hdim256/   FlashAttention-2 at head_dim 256 on sm89 (RTX 6000 Ada)
  vendor/, .reef-deps/          reef_client and tomli_w for the host drivers
  requirements-driver.txt       host driver packages (scripts/setup_driver_venv.sh -> .venv-driver)
```

## Defaults

The default AppWorld configuration is `exp_scripts/configs/serve-appworld-qwen35-tp2.yaml`. `run_appworld.sh` and `start_stack.sh` use it when `CFG` is not set.

| Setting | Value |
|---|---|
| Model | Qwen3.5-4B `851bf6e8` with the eos fix (`qwen35-4b-851bf6e8-eosfix`), thinking off |
| Fine-tuning | LoRA rank 32, alpha 32 |
| Topology | 2 GPUs: actor and critic tensor-parallel 2, SGLang colocated (one TP1 engine per GPU), `--sync` |
| Window | context 32,768 tokens, `seq-length` 32,768 |
| Batch | 15 tasks per optimizer step, one rollout each (train90: 6 steps per epoch) |
| Optimizer | Adam, lr 1e-5 constant (LoRA); critic lr 5e-5 |
| SAO objective | DIS mask 0.3 / 5.0, 2 critic steps per actor step, length-adaptive lambda alpha 1.5, gamma 1, lambda 1 |
| Critic warm-up | 10 critic-only steps (the paper's and upstream's value) |
| Sampling | temperature 1.0, top-p 1.0 |
| Checkpoints | adapter only (`reef-checkpoint-adapter-only: true`); the warmup40 variant keeps full checkpoints so a run can resume |

## Host prerequisites

| Path or item | Set by | Role |
|---|---|---|
| `/home/yanan/reef-sao/models/qwen35-4b-851bf6e8-eosfix` | config `model-path` | model, mounted at `/root/models` |
| `/home/yanan/reef-sao/data` | `start_stack.sh` | mounted at `/root/data` |
| `/home/yanan/appworld-root` | `APPWORLD_ROOT` | local (not NFS) AppWorld root for training: `data/` and `.cache/tests/`. Create it with `appworld/setup_appworld_root.sh <root> [<existing root>]`: without `.cache/tests/` every AppWorld server refuses to start |
| `/home/yanan/agents/gitlab/tail/appworld/.venv` | `APPWORLD_VENV` | the installed AppWorld (upstream main `42b5bcf`, the version of every earlier run); provides `appworld serve environment` and the app descriptions of the prompt |
| `exp_scripts/.venv-driver` | `scripts/setup_driver_venv.sh` | Python 3.11 for the host drivers and the checkpoint copier (transformers 5.5.4; build once per host) |
| image `reef:sao-76fb540e` | `IMAGE` | stack image, ID `sha256:b2dc456e…`. Build it with `scripts/build_image_head.sh`, or copy it: `docker save reef:sao-76fb540e \| ssh -o Compression=no <host> docker load` |
| docker with `--runtime nvidia` | `DOCKER_RUNTIME=nvidia` | needed on .16 and .29 |

## Run AppWorld

```bash
cd exp_scripts
bash scripts/setup_driver_venv.sh                          # once per host: builds .venv-driver
LAYOUT=tp2 bash appworld/launch_16_qwen35_2gpu.sh smoke    # batch 4, 12 steps: 10 critic-only warm-up + 2 actor steps
LAYOUT=tp2 bash appworld/launch_16_qwen35_2gpu.sh formal   # batch 15, 10 epochs of train90 = 60 steps
```

`LAYOUT=tp2` with the default `DRIVER_MODE=sync` is the setup of the earlier AppWorld runs (actor and critic tensor-parallel over both GPUs, SGLang colocated). It is the one to use to reproduce them.

### Sync vs async

`DRIVER_MODE` switches the driver:

| `DRIVER_MODE` | Driver behavior |
|---|---|
| `sync` (default) | Every batch comes from one weight version. The next batch waits until the step is published. |
| `async` | Generation runs ahead of training by at most `SAO_AHEAD` batches (default 1). Reef admits samples up to `max-staleness` versions old. |

A colocated layout cannot sample while it trains, so `async` needs `LAYOUT=2gpu` (SGLang on one GPU, actor and critic on the other). For a comparison, run both modes on `LAYOUT=2gpu`:

```bash
LAYOUT=2gpu DRIVER_MODE=sync  bash appworld/launch_16_qwen35_2gpu.sh formal
LAYOUT=2gpu DRIVER_MODE=async bash appworld/launch_16_qwen35_2gpu.sh formal
```

On `LAYOUT=2gpu` one GPU holds the actor's full-vocabulary logits, and a sample of about 26k tokens ran out of memory there. That layout therefore trains only samples up to 16,384 tokens (`SAO_MAX_SAMPLE_TOKENS`). Report the filter rate. `tp2` keeps 32,768.

All AppWorld runs and evaluations use the fixed system prompt: the `{{ app_descriptions }}` placeholder is filled (fixed 2026-11-26). Runs before that date sent it unfilled, so their numbers are not directly comparable.

`launch_base_ds_dot16.sh` and `switch_difficulty_dot16.sh` reproduce the run of record: 30 epochs, difficulty sampling from step 60, `--container_servers`. `resume_base_ds_dot16.sh` resumes such a run from its full checkpoints.

## Evaluate AppWorld

```bash
bash exp_scripts/appworld/eval/setup_eval_venv.sh                 # once: exp_scripts/.venv-eval (vLLM 0.22.1)
EVAL=/path/to/eval-out ADAPTERS=/path/to/adapters bash exp_scripts/appworld/eval/run_eval.sh
python3 exp_scripts/appworld/eval/summarize_eval.py /path/to/eval-out/dev /path/to/eval-out/test_normal_scen1 /path/to/eval-out/test_challenge_scen1
```

- `ADAPTERS` holds `global_step_<N>/adapter_model.safetensors`. The sidecar keeps them as `hf_rollout_<N-1>/hf`, so copy or link them under these names.
- The splits are dev (57 tasks), `test_normal_scen1` (56) and `test_challenge_scen1` (139): one task per scenario (`eval/splits/README.md`).
- The protocol is greedy (temperature 0, seed 1234), thinking off, a 32k context, at most 50 executed calls and 24,576 generated tokens per episode, and the LoRA served unmerged by vLLM. Each task gets up to 3 attempts for infrastructure failures.
- `summarize_eval.py` reports the average score, TGC and SGC per model.
- `APPWORLD_ROOT` should be an AppWorld root used only for evaluation (default `/home/yanan/appworld-root-eval`). Create it with `appworld/setup_appworld_root.sh`, which also puts the two `*_scen1` splits into `data/datasets/`.

## Run math

The math line trains on DeepMath problems (`math/data/deepmath_candidates.jsonl`, 4,000 rows) and evaluates on AIME 2024 and 2025 (`math/data/aime_2024_2025.jsonl`, 60 problems). `math/launch.sh` is its only entry point. It starts the same stack as AppWorld (`scripts/start_stack.sh`) with `math/configs/math-sao.yaml`.

```bash
MODE=sync  RUN=smoke-sync BATCH=8 BUDGET=96 bash math/launch.sh                       # 12 steps: 10 warm-up + 2 actor steps
MODE=async RUN=async-e10 EPOCHS=10 nohup bash math/launch.sh > /dev/null 2>&1 &   # batch 64, 625 steps
MODE=sync  RUN=sync-e10  EPOCHS=10 nohup bash math/launch.sh > /dev/null 2>&1 &
```

| `MODE` | Driver |
|---|---|
| `async` | `math/start_stream.py`, which runs the upstream streaming driver `recipes/sao/examples/imo_answerbench/stream.py` unmodified. Generation runs ahead of training by at most `AHEAD` batches (default 1). Reef admits samples up to 2 versions old (`max-staleness`). |
| `sync` | `math/sync_stream.py`. Every batch comes from one weight version. The driver checks this against the runtime load that Reef recorded for each rollout, and stops the run if a batch was served by other weights. |

Both modes use the same config, problem order (`SEED`), request (temperature 1.0, top-p 1.0, 6,144 generated tokens, thinking off), grader and report. Training uses one GPU (actor and critic) and serving the other, so the layout is the same in both modes.

The run directory (`RUNS_ROOT/RUN`, default `/works/yanan/sao-math/runs`) holds `launch.env` (settings, image ID, checksums, exit line), `serve.yaml`, `driver.log`, `records/stream.jsonl`, `releases.json`, `gpu.csv` and `adapters/step_<N>` (every step).

Evaluate the adapters on AIME (avg@16, 16,384 tokens, thinking off; SGLang servers of the same image):

```bash
RUN_DIR=/works/yanan/sao-math/runs/<run> EVAL=/works/yanan/sao-math/eval/<run> STEPS="63 125" BASE=1 bash math/eval_run_adapters.sh
python3 math/eval_table_run.py /works/yanan/sao-math/eval/<run>
```

## Status and known gaps

1. Not yet tested in this repository. The next step is a smoke run on .16 or .24, with its own venv for the test suite.
2. The evaluation venv (`setup_eval_venv.sh`, pinned to `requirements-eval.lock.txt`) has not been built from scratch yet. The evaluation program imports without rLLM (checked 2026-12-01).
3. The run of record (125/252) used the unfilled prompt. A rerun with the fixed prompt can score differently.
4. The math line was written for newer Reef (main `b4b79e8d`). These parts must be ported to this stack:
   - `math/configs/math-sao.yaml`: new-main schema (`pipeline.record2sample.max_artifact_lag`, `handler-factory`, no colocate). Port it from `recipes/sao/examples/imo_answerbench/serve-30b.yaml` (colocated) with the defaults above.
   - `math/start_stream.py`, `math/sync_stream.py`, `math/retry_sync_batch.py`: they read `/reef/status` fields (`ready_samples`, `job_samples`, `training_jobs`) and the artifact `operation` field, which this Reef lacks.
   - `math/launch.sh`: it still names the PRPO arm, the `reef-prpo` worktree and the `reef:math-*` images.
   - Ready as they are: `eval_math.py`, `serve_eval.sh`, `eval_run_adapters.sh`, `eval_table_run.py`, `summarize_run.py`, `adapter_check.py`, `prepare_data.py` and `data/`. Their default image is now `reef:sao-76fb540e`.
5. Host-specific paths (`/home/yanan/...`, `/works/yanan/...`) and host names (.16, .24, .29) are still hard-coded in the launchers.

