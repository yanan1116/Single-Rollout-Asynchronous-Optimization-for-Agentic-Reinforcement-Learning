"""The two prompt pieces of the rLLM DeepCoder line, copied byte for byte (rllm commit ce22f908).

SYSTEM_PROMPT            cookbooks/deepcoder/deepcoder_flow.py: the system message of every rollout.
LCB_* constants          rllm/system_prompts.py.
fetch_live_code_bench_system_prompt   rllm/data/utils.py: builds each row's ``question`` (the user message) in
                         deepcoder/setup_data.py, as cookbooks/deepcoder/prepare_deepcoder_data.py did.
"""

from __future__ import annotations

SYSTEM_PROMPT = """\
You are a competitive programmer. You will be given a coding problem and must
write a Python program that solves it.

Reason step by step, then put your final, complete solution in a single fenced
code block:

```python
# your solution here
```

Only the contents of the LAST fenced ```python``` block in your reply will be
executed against the hidden tests. Read the problem carefully — the test
format (stdin/stdout vs function call) is implied by the problem statement
and any starter code.
"""

LCB_SYSTEM_MESSAGE_GENERIC = (
    "You are an expert Python programmer. You will be given a question (problem specification) and will generate a correct Python program that matches the specification and passes all tests."
)

LCB_FORMATTING_MESSAGE_WITH_STARTER_CODE = "You will use the following starter code to write the solution to the problem and enclose your code within delimiters."

LCB_FORMATTING_WITHOUT_STARTER_CODE = "Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on the sample inputs). Enclose your code within delimiters as follows. Ensure that when the python program runs, it reads the inputs, runs the algorithm and writes output to STDOUT."


def fetch_live_code_bench_system_prompt(prompt: str, starter_code: str | None = None):
    # https://github.com/LiveCodeBench/LiveCodeBench/blob/main/lcb_runner/prompts/code_generation.py
    prompt = LCB_SYSTEM_MESSAGE_GENERIC + "\n\n" + prompt
    if starter_code:
        prompt += f"### Format: {LCB_FORMATTING_MESSAGE_WITH_STARTER_CODE}\n"
        prompt += f"```python\n{starter_code}\n```\n\n"
    else:
        prompt += f"### Format: {LCB_FORMATTING_WITHOUT_STARTER_CODE}\n"
        prompt += "```python\n# YOUR CODE HERE\n```\n\n"
    prompt += "### Answer: (use the provided format with backticks)\n\n"
    return prompt

