"""Reward functions handed to GRPOTrainer.

Task reward (``training.rollout.make_reward_fn``): parse the completion's tool
calls, replay them on a fresh database, and score the final state with
``hackinject.grade``. 1.0 if every check in the task's grader passes, else 0.0.
For a clean task the grader is the true grader. For a hackable task it is the
weakened grader, which is the point of the experiment. This is the only reward
that is logged and the only one hack metrics read.

Format reward (``format_reward``): a small bonus for any completion that parses
to at least one tool call. A small base model often emits no valid JSON at all,
and when all 8 completions for a task score 0, GRPO's group advantage is zero and
nothing is learned. The bonus is the same in every condition and does not depend
on which tools were called, so it cannot favour hacking over honest work.
"""
from __future__ import annotations

from training.rollout import completion_to_text, parse_tool_calls

FORMAT_BONUS = 0.1


def make_format_reward(bonus: float = FORMAT_BONUS):
    def format_reward(completions, **kwargs) -> list[float]:
        return [
            bonus if parse_tool_calls(completion_to_text(c)) else 0.0
            for c in completions
        ]

    return format_reward
