"""The rLLM DeepCoder verifier, vendored as plain files (no rllm package, no openai, no hydra).

Source: our rllm repository (/home/yanan/agents/rllm) at commit ce22f908 (2026-11-20); none of the source files
had uncommitted changes. SOURCE.txt lists each file, its source path and what changed; the files marked verbatim
are byte-identical to their source (SHA256SUMS holds the source hashes).

The call chain is the one the rLLM DeepCoder runs and the September SAO DeepCoder run graded with:
  compatible_grader.ForkserverEvaluator.evaluate          (exp_scripts/deepcoder-run/compatible_grader.py)
    -> deepcoder_eval.deepcoder_evaluator                   (cookbooks/deepcoder/deepcoder_eval.py)
      -> code_reward.RewardCodeFn(RewardConfig())           (rllm/rewards/code_reward.py)
        -> code_reward.lcb_check_correctness_v2             (one grading child, global timeout)
          -> code_utils.livecodebench.run_test              (rllm/rewards/code_utils/livecodebench.py)
The forkserver preloads code_reward and grader_preload (16 GB address-space cap for every grading child).
"""
