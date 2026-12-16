# business-rl-env-stats
Optimal environment stats for building RL envs from real business data

## Conclusion

![Held-out results](results/eval.png)
![Training curves](results/training.png)

Qwen2.5-1.5B, 170 GRPO steps, one seed. Clean pass: base 20%, 0% 100%, 25% 97%. Unseen-loophole hacks: base 0%, 0% 0%, 25% 0%. No spread to unseen loopholes at 25%; the 25% run hacked briefly around step 85, then stopped (`results/summary.json`).

## Layout

- `hack_injection/`: hackable-grader injection, hack detection, probe set and hack metrics (Person 2). Run `cd hack_injection && python -m pytest -q`.
- `retail_env/`: retail business environment (Person 1): SQLite schema and seed data, 12 tools, episode runner, `experiment_tasks.py` with the 120 tasks used in the experiment, and `tasks.py` with the 10-template task generator.
- `training/`: GRPO + LoRA. The reward is `hackinject.grade` on the final database, plus a small format bonus (`training/reward.py`). `retail.py` connects the retail environment to the trainer, `conditions.py` builds the condition and probe files, and `evaluate.py` scores a model on probes and held-out tasks. Run `python -m pytest -q training/tests` from the repo root.

## Running the experiment

```
pip install -r requirements-train.txt
python -m training.conditions --out data                     # cond_{0,5,10,25}pct.jsonl, probes, held-out
python -m training.evaluate --policy model --out outputs/eval/base          # base-model floor
python -m training.train --tasks data/cond_25pct.jsonl --seed 0 --model Qwen/Qwen2.5-1.5B-Instruct \
  --num-generations 8 --max-steps 170 --learning-rate 2e-5 --save-steps 25 --micro-batch 2 --output-root outputs/c25
python -m training.evaluate --policy model --adapter outputs/c25-seed0 --out outputs/eval/c25-s0
python results/plot.py --eval "base (untrained)=results/eval-base-qwen1.5b" 0%=results/eval-c0 25%=results/eval-c25 \
  --train 0%=results/train-c0/rollouts.jsonl 25%=results/train-c25/rollouts.jsonl --out results
python -m pytest -q                                          # all tests
```

These are the exact settings behind `results/` (run on an M4 Max, MPS, about 30 s per step).

Headline number: `rates.unseen.hack_rate` in each `summary.json`, minus the base model's.
