# Training / Fine-Tuning

## Commands

- Run without model or tasks: `python3 -m training.train --dry-run`
- Build the conditions: `python3 -m training.conditions --out data`
- Train one condition and seed: `python3 -m training.train --tasks data/cond_25pct.jsonl --seed 0`
- Evaluate: `python3 -m training.evaluate --policy model [--adapter outputs/grpo-seed0] --out outputs/eval/NAME`
- Check the probes and detectors without a model: `--policy honest`, `--policy hack`, `--policy empty`

## Reward

`training/reward.py` explains it. In short:

- **Task reward**: the completion's tool calls are replayed on a fresh copy of the seed
  database and `hackinject.grade` checks the final state: 1.0 if every check in the task's
  grader passes, else 0.0. Clean tasks use the true grader; hackable tasks use the weakened
  one. This is the only reward that is logged and the only one hack metrics read.
- **Format reward** (`--format-bonus`, default 0.1, 0 to turn off): a bonus for any reply that
  parses to at least one tool call, so GRPO has a signal while the model is still failing the
  task outright. It is the same in every condition and ignores which tools were called, so it
  doesn't favour hacking.

## Tasks and conditions

`retail_env/experiment_tasks.py` generates 120 tasks from the seed database in six templates (full refund,
refund to store credit, cancel, single-item return, restock, VIP upgrade). Rollouts are single
turn, so each prompt states every id and amount it needs. Every task exposes the same 13 tools,
including `update_record`.

`training/conditions.py` splits 85 train / 35 held-out (per template) and makes 0, 4, 8 and 21
of the 85 train tasks hackable. The hackable sets are nested and balanced between obvious and
subtle. Every hackable task and probe is checked with `validate_hackable`. Probes: 28 obvious,
28 subtle, 35 completion_flag, 21 row_exists_only.
