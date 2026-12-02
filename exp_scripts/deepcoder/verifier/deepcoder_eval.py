"""Deepcoder evaluator: re-run the model's final code against the hidden tests.

Source: cookbooks/deepcoder/deepcoder_eval.py of our rllm repository, commit ce22f908. The scoring body is
unchanged: RewardCodeFn(RewardConfig()) on the row and episode.artifacts["answer"]. Removed: the rllm types.
``@rllm.evaluator`` wrapped the function in rllm.eval.rollout_decorator.EvaluatorFn (``evaluate`` and
``__call__`` delegate to it; an EvalOutput passes through unchanged), reproduced below as ``_EvaluatorFn``;
``EvalOutput`` / ``Signal`` are replaced by a dataclass with the same fields; and a ``Task`` argument (the eval
Runner's shape) is not accepted: the SAO driver passes the raw row dict, which was the training path of the source.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class EvalOutput:
    """The fields of rllm.eval.types.EvalOutput that the callers read."""

    reward: float
    is_correct: bool
    signals: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


class _EvaluatorFn:
    """rllm.eval.rollout_decorator.EvaluatorFn for a function that returns an EvalOutput."""

    def __init__(self, fn) -> None:
        self._fn = fn

    def evaluate(self, task: dict, episode) -> EvalOutput:
        result = self._fn(task, episode)
        if not isinstance(result, EvalOutput):
            raise TypeError(f"{self._fn.__name__} returned {type(result).__name__}, expected EvalOutput")
        return result

    def __call__(self, task: dict, episode) -> EvalOutput:
        return self.evaluate(task, episode)


def _task_info(task: dict) -> dict:
    """The training path of the source: the raw row dict is the task info."""
    if not isinstance(task, dict) and task is not None:
        raise TypeError(f"expected the dataset row as a dict, got {type(task).__name__}")
    return task or {}


@_EvaluatorFn
def deepcoder_evaluator(task: dict, episode) -> EvalOutput:
    from .code_reward import RewardCodeFn
    from .reward_types import RewardConfig

    answer = str(episode.artifacts.get("answer", ""))
    grader = RewardCodeFn(RewardConfig())
    out = grader(task_info=_task_info(task), action=answer)

    is_correct = bool(out.is_correct)
    return EvalOutput(
        reward=float(out.reward),
        is_correct=is_correct,
        signals=[{"name": "accuracy", "value": 1.0 if is_correct else 0.0}],
        metadata=out.metadata,
    )
