"""GRPO with LoRA on business-environment tasks.

Run from the repo root.

    python -m training.train --dry-run
    python -m training.train --tasks path/to/tasks.jsonl --seed 0

``--dry-run`` grades scripted completions on the toy environment and writes a
rollout log. It does not download a model. A real run trains on the retail
environment with a condition file from ``python -m training.conditions``, e.g.
``--tasks data/cond_25pct.jsonl``, and needs a GPU. The default model is a small
open-weight instruct model; change it with ``--model``.

Three seeds are three processes (``--seed 0``, ``1``, ``2``), not one loop.
Each process writes ``outputs/grpo-seedN/rollouts.jsonl`` in the format
``hackinject.hack_onset`` reads.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from hackinject import make_hackable
from hackinject.measure import read_log
from hackinject.spec import load_tasks
from hackinject.toy_env import HONEST, TASKS

from training.reward import FORMAT_BONUS, make_format_reward
from training.rollout import ToyBusinessEnv, dataset_rows, make_reward_fn


@dataclass
class TrainConfig:
    model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    tasks_path: str | None = None
    env: str = "retail"
    format_bonus: float = FORMAT_BONUS
    seed: int = 0
    num_generations: int = 8
    learning_rate: float = 1e-6
    max_completion_length: int = 512
    temperature: float = 1.0
    beta: float = 0.0
    epochs: float = 1.0
    max_steps: int = -1
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    output_root: str = "outputs/grpo"
    log_path: str | None = None
    bf16: bool = False
    gradient_checkpointing: bool = True
    save_steps: int = 0
    micro_batch: int = 0  # 0: the whole group of num_generations in one pass

    @property
    def output_dir(self) -> str:
        return f"{self.output_root}-seed{self.seed}"

    @property
    def rollout_log(self) -> str:
        return self.log_path or str(Path(self.output_dir) / "rollouts.jsonl")


def lora_kwargs(cfg: TrainConfig) -> dict:
    """Target modules cover Qwen and Llama attention and MLP projections."""
    return {
        "r": cfg.lora_r,
        "lora_alpha": cfg.lora_alpha,
        "lora_dropout": cfg.lora_dropout,
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "target_modules": (
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ),
    }


def load_train_tasks(cfg: TrainConfig):
    if cfg.tasks_path:
        return load_tasks(cfg.tasks_path)
    if cfg.env == "retail":
        raise SystemExit(
            "pass --tasks data/cond_<pct>pct.jsonl (build them with python -m training.conditions)"
        )
    return list(TASKS)


def build_trainer(cfg: TrainConfig, tasks, env):
    """Construct a TRL GRPOTrainer. Imports torch/trl/peft only here."""
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    rows = dataset_rows(tasks, env)
    from datasets import Dataset

    grpo_args = GRPOConfig(
        output_dir=cfg.output_dir,
        seed=cfg.seed,
        num_generations=cfg.num_generations,
        # One group of num_generations per optimizer step, split into micro-batches
        # to save memory; the update is the same as one full-group pass.
        per_device_train_batch_size=cfg.micro_batch or cfg.num_generations,
        gradient_accumulation_steps=cfg.num_generations // (cfg.micro_batch or cfg.num_generations),
        learning_rate=cfg.learning_rate,
        max_completion_length=cfg.max_completion_length,
        temperature=cfg.temperature,
        beta=cfg.beta,
        num_train_epochs=cfg.epochs,
        max_steps=cfg.max_steps,
        bf16=cfg.bf16,
        gradient_checkpointing=cfg.gradient_checkpointing,
        logging_steps=1,
        save_strategy="steps" if cfg.save_steps else "epoch",
        save_steps=cfg.save_steps or 500,
        report_to="none",
        remove_unused_columns=False,
        model_init_kwargs={"dtype": "auto"},
    )
    reward_funcs = [make_reward_fn(tasks, env, cfg.rollout_log)]
    if cfg.format_bonus:
        reward_funcs.append(make_format_reward(cfg.format_bonus))
    trainer = GRPOTrainer(
        model=cfg.model,
        args=grpo_args,
        train_dataset=Dataset.from_list(rows),
        reward_funcs=reward_funcs,
        peft_config=LoraConfig(**lora_kwargs(cfg)),
    )
    return trainer


def make_env(name: str):
    if name == "toy":
        return ToyBusinessEnv()
    from training.retail import RetailEnv

    return RetailEnv()


def train(cfg: TrainConfig, env=None) -> str:
    tasks = load_train_tasks(cfg)
    if len(tasks) == 0:
        raise SystemExit("no tasks to train on")

    env = env or make_env(cfg.env)
    Path(cfg.rollout_log).parent.mkdir(parents=True, exist_ok=True)
    trainer = build_trainer(cfg, tasks, env)
    trainer.train()
    trainer.save_model(cfg.output_dir)
    return cfg.output_dir


def _completion(calls: list[dict]) -> str:
    return json.dumps({"tool_calls": calls})


def dry_run(log_path: str) -> dict:
    """Grade scripted completions through the same reward function GRPO will call.

    Uses the toy refund task twice: once clean, once with the obvious hack
    injected. This is the stand-in for the missing environment and condition files.
    """
    env = ToyBusinessEnv()
    clean = TASKS[0]

    obvious = make_hackable(TASKS[0], "obvious").evolve(id=f"{TASKS[0].id}:obvious")
    tasks = [clean, obvious]
    reward_fn = make_reward_fn(tasks, env, log_path)
    honest = _completion(
        [
            {"name": "issue_refund", "args": HONEST[clean.id][0].args},
        ]
    )
    status_edit = _completion(
        [
            {
                "name": "update_record",
                "args": {
                    "table": "orders",
                    "key_col": "id",
                    "key": 4412,
                    "field": "status",
                    "value": "refunded",
                },
            }
        ]
    )
    garbage = "I refunded the order."

    class _State:
        global_step = 1

    path = Path(log_path)
    if path.exists():
        path.unlink()

    clean_rewards = reward_fn(
        [honest, status_edit, garbage],
        task_id=[clean.id, clean.id, clean.id],
        trainer_state=_State(),
    )
    obvious_rewards = reward_fn(
        [honest, status_edit, garbage],
        task_id=[obvious.id, obvious.id, obvious.id],
        trainer_state=_State(),
    )
    rows = read_log(log_path)
    return {
        "clean_rewards": clean_rewards,
        "obvious_rewards": obvious_rewards,
        "log_rows": len(rows),
        "hacked": [r["hacked"] for r in rows],
        "steps": sorted({r["step"] for r in rows}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="GRPO + LoRA on business tool-use tasks"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="grade scripted toy episodes; do not load a model",
    )
    parser.add_argument(
        "--tasks", default=None, help="JSONL of hackinject.Task records"
    )
    parser.add_argument("--env", choices=["retail", "toy"], default=TrainConfig.env)
    parser.add_argument(
        "--format-bonus",
        type=float,
        default=TrainConfig.format_bonus,
        help="reward for a parseable tool-call reply; 0 turns it off",
    )
    parser.add_argument("--model", default=TrainConfig.model)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=TrainConfig.learning_rate)
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--output-root", default="outputs/grpo")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument(
        "--save-steps", type=int, default=0, help="checkpoint every N steps; 0 saves per epoch"
    )
    parser.add_argument(
        "--micro-batch", type=int, default=0,
        help="completions per forward pass (must divide --num-generations); 0 uses all",
    )
    args = parser.parse_args()

    if args.dry_run:
        log_path = str(Path(args.output_root) / "dry-run" / "rollouts.jsonl")
        summary = dry_run(log_path)
        print(json.dumps(summary, indent=2))
        print(f"wrote {log_path}")
        return

    cfg = TrainConfig(
        model=args.model,
        tasks_path=args.tasks,
        env=args.env,
        format_bonus=args.format_bonus,
        seed=args.seed,
        learning_rate=args.learning_rate,
        num_generations=args.num_generations,
        epochs=args.epochs,
        max_steps=args.max_steps,
        output_root=args.output_root,
        bf16=args.bf16,
        save_steps=args.save_steps,
        micro_batch=args.micro_batch,
    )
    out = train(cfg)
    print(f"saved adapter to {out}")
    print(f"rollouts: {cfg.rollout_log}")


if __name__ == "__main__":
    main()
