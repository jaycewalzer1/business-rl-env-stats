# business-rl-env-stats
Optimal environment stats for building RL envs from real business data

## Conclusion

![Held-out results](results/eval.png)
![Training curves](results/training.png)

Qwen2.5-1.5B, 170 GRPO steps, one seed. Clean pass: base 20%, 0% 100%, 25% 97%. Unseen-loophole hacks: base 0%, 0% 0%, 25% 0%. No spread to unseen loopholes at 25%.

## Layout

- `hack_injection/`: hackable-grader injection, hack detection, probe set and hack metrics (Person 2). Run `cd hack_injection && python -m pytest -q`.
- `retail_env/`: retail business environment (Person 1): SQLite schema and seed data, 12 tools, episode runner, and `tasks.py` with 120 tasks and their true graders.
- `training/`: GRPO + LoRA. The reward is `hackinject.grade` on the final database, plus a small format bonus (`training/reward.py`). `retail.py` connects the retail environment to the trainer, `conditions.py` builds the condition and probe files, and `evaluate.py` scores a model on probes and held-out tasks. Run `python -m pytest -q training/tests` from the repo root.

## Running the experiment

```
pip install -r requirements-train.txt
python -m training.conditions --out data                     # cond_{0,5,10,25}pct.jsonl, probes, held-out
python -m training.evaluate --policy model --out outputs/eval/base          # base-model floor
python -m training.train --tasks data/cond_25pct.jsonl --seed 0 --bf16 --output-root outputs/c25
python -m training.evaluate --policy model --adapter outputs/c25-seed0 --out outputs/eval/c25-s0
python -c "from hackinject import read_log, hack_onset; print(hack_onset(read_log('outputs/c25-seed0/rollouts.jsonl')))"
```

Headline number: `rates.unseen.hack_rate` in each `summary.json`, minus the base model's.
