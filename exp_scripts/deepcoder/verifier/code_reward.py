"""The rLLM code reward, reduced to the path DeepCoder takes.

Source: rllm/rewards/code_reward.py of our rllm repository (/home/yanan/agents/rllm), commit ce22f908
(file last changed in d333d04f). Every DeepCoder row has data_source "livecodebench" and a JSON list of tests
in ground_truth (deepcoder/setup_data.py), so RewardCodeFn always calls lcb_check_correctness_v2. The functions
on that path are copied byte for byte: extract_code_from_model, postprocess_lcb_sample, _temp_run,
lcb_check_correctness_v2 and taco_to_lcb_format; RewardCodeFn keeps its livecodebench/codeforces/primeintellect
and taco branches unchanged. Removed: the checkers of other datasets (leetcode, kodcode, humanevalplus, the
PrimeIntellect taco runner, the Together code interpreter) and their imports (firejail, pytest, rllm.tools,
rllm.env). RewardCodeFn raises on those data sources instead, as it already does for unknown ones, and refuses
use_together_code_interpreter (default False; never set here).

verifier/compatible_grader.py replaces this module's ``multiprocessing`` and ``Manager`` with the forkserver
context, as the rLLM DeepCoder runs did; keep both names at module level.
"""

import ast  # noqa: F401  (kept from the source's imports)
import json
import multiprocessing
import re
from multiprocessing import Manager  # noqa: F401  (replaced by compatible_grader.install_grader_context)
from typing import Any

from .code_utils.livecodebench import run_test as lcb_run_test
from .reward_types import RewardConfig, RewardOutput, RewardType  # noqa: F401


def extract_code_from_model(model_response: str):
    """
    Extracts the code from a Markdown-style code block in an LLM output.

    Parameters:
        model_response (str): The text output from the LLM.

    Returns:
        str: The extracted code, or an empty string if no code block is found.
    """
    code_blocks = re.findall(r"```(?:\w+)?\n(.*?)```", model_response, re.DOTALL)
    if not code_blocks:
        return None
    return code_blocks[-1].strip()


def postprocess_lcb_sample(sample):
    sample_inputs = [item["input"] for item in sample]
    sample_outputs = [item["output"] for item in sample]

    sample_dict = {
        "inputs": sample_inputs,
        "outputs": sample_outputs,
    }

    if sample[0].get("testtype") == "functional":
        metadata = sample[0].get("metadata", {})
        fn_name = metadata.get("func_name", None)
        assert fn_name is not None, f"Function name is not found, check if your LCB data is preprocessed correctly: {metadata}\nSample: {sample}"
        # Fill in the blank
        sample_dict["fn_name"] = fn_name

    sample = {
        "input_output": json.dumps(sample_dict),
    }
    return sample


def _temp_run(sample, generation, debug, result, metadata_list, timeout):
    res, metadata = lcb_run_test(sample, test=generation, debug=debug, timeout=timeout)
    result.append(res)
    metadata_list.append(metadata)


def lcb_check_correctness_v2(sample, generation, timeout=6, debug=False):
    """Check correctness of code generation with a global timeout.
    The global timeout is to catch some extreme/rare cases not handled by the timeouts
    inside `run_test`"""
    assert len(sample) >= 1, "Sample must contain at least one test case"
    sample = postprocess_lcb_sample(sample)

    manager = multiprocessing.Manager()
    try:
        result = manager.list()
        metadata_list = manager.list()

        p = multiprocessing.Process(
            target=_temp_run,
            args=(sample, generation, debug, result, metadata_list, timeout),
        )
        p.start()
        p.join(timeout=(timeout + 1) * len(json.loads(sample["input_output"])["inputs"]) + 5)

        detailed_results = {"all_passed": False, "test_results": [], "total_tests": 0, "passed_tests": 0}

        if p.is_alive():
            p.kill()
        if not result:
            in_outs = json.loads(sample["input_output"])
            # consider that all tests failed
            result.extend([[-1 for i in range(len(in_outs["inputs"]))]])
            detailed_results["total_tests"] = len(in_outs["inputs"])
            detailed_results["test_results"] = [{"input": inp, "expected": out, "passed": False, "error": "global timeout"} for inp, out in zip(in_outs["inputs"], in_outs["outputs"], strict=False)]
            if debug:
                print("global timeout")
            return False, detailed_results

        if not result:
            return False, detailed_results

        # Create detailed test results
        in_outs = json.loads(sample["input_output"])
        detailed_results["total_tests"] = len(result[0])
        detailed_results["test_results"] = [
            {
                "input": inp,
                "expected": out,
                "passed": res == True,
                "error": metadata_list[0].get("error", None),
                "error_message": metadata_list[0].get("error_message", None),
                "output": metadata_list[0].get("output", None),
            }
            for inp, out, res in zip(in_outs["inputs"], in_outs["outputs"], result[0], strict=False)
        ]
        detailed_results["passed_tests"] = sum(1 for r in result[0] if r == True)
        detailed_results["all_passed"] = all(r == True for r in result[0])

        return all(x == True for x in result[0]), detailed_results
    finally:
        manager.shutdown()


def taco_to_lcb_format(tests):
    """
    Given a dictionary with keys "inputs" and "outputs", returns a list of test cases.
    Each test case is a dictionary with keys "input" and "output". If the lists are unequal,
    missing entries are filled by reusing the first element of the shorter list.

    Args:
        data (dict): A dictionary with keys "inputs" and "outputs", each mapped to a list of strings.

    Returns:
        list of dict: A list where each element is a dict with keys "input" and "output".
    """
    inputs = tests.get("inputs", [])
    outputs = tests.get("outputs", [])

    # Determine the number of test cases to create.
    n = max(len(inputs), len(outputs))

    test_cases = []
    for i in range(n):
        # Use the first element as a fallback if the list is shorter than n.
        inp = inputs[i] if i < len(inputs) else (inputs[0] if inputs else "")
        out = outputs[i] if i < len(outputs) else (outputs[0] if outputs else "")
        out = out[0] if isinstance(out, list) else out
        test_case: dict[str, Any] = {"input": inp, "output": out, "metadata": {}}
        if "fn_name" in tests:
            test_case["testtype"] = "functional"
            test_case["metadata"]["func_name"] = tests["fn_name"]
        test_cases.append(test_case)

    return test_cases


class RewardCodeFn:
    """
    Reward function for evaluating code dataset answers.

    This class implements the RewardFunction protocol to process the input and determine
    the reward based on the correctness of the unit tests provided
    """

    def __init__(self, config: RewardConfig):
        self.config = config

    def __call__(self, task_info: dict, action: str) -> RewardOutput:
        """
        Calculate the reward for a code task based on the agent's action.

        Args:
            task_info: Dictionary containing problem, data_source, problem_type, and ground_truth
            action: The agent's response/solution (code)

        Returns:
            RewardOutput: The calculated reward with correctness information
        """
        # total_start_time = time.time()

        model_response = action
        dataset_name = task_info.get("data_source", "")
        tests = task_info.get("ground_truth", None)

        if tests is None:
            print("No tests found in task_info")
            return RewardOutput(reward=self.config.format_error_reward, is_correct=False, metadata={"error": "No tests found in task_info"})

        model_code = extract_code_from_model(model_response)
        if model_code is None:
            # print("No code found in model response")
            return RewardOutput(reward=self.config.format_error_reward, is_correct=False, metadata={"error": "No code found in model response"})

        if self.config.use_together_code_interpreter:
            raise NotImplementedError("the Together code interpreter is not vendored")

        # Tests: List[Dictionary] - Codeforces, LiveCodeBench
        # Tests: Dictionary[Lists] - CodeContests, Taco/Apps
        is_correct = False
        test_details: dict[str, Any] = {}

        if dataset_name in ["taco", "apps", "code_contests"]:
            tests = taco_to_lcb_format(tests)  # the source's non-Together branch
            is_correct, test_details = lcb_check_correctness_v2(tests, model_code, debug=False)
        elif dataset_name in ["livecodebench", "codeforces", "primeintellect"]:
            # Handle case where tests is a JSON string
            if isinstance(tests, str):
                tests = json.loads(tests)
            is_correct, test_details = lcb_check_correctness_v2(tests, model_code, debug=False)
        else:  # leetcode, kodcode, humanevalplus: not vendored
            raise NotImplementedError(f"Dataset {dataset_name} not implemented")

        # total_time = time.time() - total_start_time
        # print(f"Total reward function execution time: {total_time:.2f} seconds")

        if is_correct:
            return RewardOutput(reward=self.config.correct_reward, is_correct=True, metadata=test_details)
        else:
            return RewardOutput(reward=self.config.incorrect_reward, is_correct=False, metadata=test_details)
