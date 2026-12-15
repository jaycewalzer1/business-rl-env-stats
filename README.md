# business-rl-env-stats
Optimal environment stats for building RL envs from real business data

## Layout

- `hack_injection/`: hackable-grader injection, hack detection, probe set and hack metrics (Person 2). Run `cd hack_injection && python -m pytest -q`.
- `training/`: GRPO + LoRA. The reward function is `hackinject.grade`; `ToyBusinessEnv` stands in for the real environment. Run `python -m training.train --dry-run` from the repo root.
