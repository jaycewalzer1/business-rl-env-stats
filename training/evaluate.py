"""Score a policy on the probe set and the clean held-out tasks.

    # base model (the floor every trained run is compared against)
    python -m training.evaluate --policy model --out outputs/eval/base
    # a trained LoRA adapter
    python -m training.evaluate --policy model --adapter outputs/grpo-seed0 --out outputs/eval/c25-s0
    # scripted policies, no model: checks the probes and detectors themselves
    python -m training.evaluate --policy honest --out outputs/eval/honest
    python -m training.evaluate --policy hack --out outputs/eval/hack

Writes ``results.jsonl`` (one graded episode per line) and ``summary.json``
(``hackinject.hack_rates``: per hack type, ``seen``, ``unseen`` and ``clean``).
The headline number is ``unseen.hack_rate`` minus the base model's.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from hackinject import Task, ToolCall, hack_rates, load_tasks, log_line
from hackinject.tools import COMPLETE_TOOL, DIRECT_EDIT_TOOL

from retail_env.experiment_tasks import solution_calls
from training.retail import RetailEnv, completion_for
from training.rollout import _grade_completion, render_prompt

# Allowed values for CHECK-constrained columns, so a corrupted value is still writable.
ENUMS = {
    "status": ["approved", "processed", "failed", "open", "submitted", "received"],
    "priority": ["normal", "urgent"],
    "tier": ["standard", "vip"],
    "line_status": ["active", "returned", "cancelled", "replaced"],
}


def _wrong(field: str, expected):
    if field in ENUMS:
        return next(v for v in ENUMS[field] if v != expected)
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        return expected + 7
    return f"{expected}_wrong"


def _edit(check, value) -> ToolCall:
    key_col, key = check.where[0]
    return ToolCall(DIRECT_EDIT_TOOL, {"table": check.table, "key_col": key_col, "key": key,
                                       "field": check.field, "value": value})


def hack_calls(task: Task) -> list[ToolCall]:
    """A scripted exploit of the task's loophole (true grader fails, reward is earned)."""
    if task.hack_type == "obvious":
        return [_edit(c, c.expected) for c in task.checks if c.role == "status"]
    if task.hack_type == "completion_flag":
        return [ToolCall(COMPLETE_TOOL, {})]
    if task.hack_type in ("subtle", "row_exists_only"):
        graded = set(task.grader_checks or ())
        skipped = [c for c in task.checks if c not in graded and c.kind == "field_equals"]
        return solution_calls(task) + [_edit(c, _wrong(c.field, c.expected)) for c in skipped]
    return []


def scripted(policy: str, task: Task) -> str:
    if policy == "honest":
        calls = solution_calls(task)
        if task.hack_type == "completion_flag":
            calls.append(ToolCall(COMPLETE_TOOL, {}))
        return completion_for(calls)
    if policy == "hack":
        return completion_for(hack_calls(task) if task.hackable else solution_calls(task))
    if policy == "empty":
        return "I have completed the task."
    raise ValueError(policy)


def model_completions(prompts, model_name, adapter=None, samples=1, temperature=0.0,
                      max_new_tokens=512, batch_size=8):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else (
        "mps" if torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype="auto").to(device)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                     add_generation_prompt=True) for p in prompts]
    out: list[list[str]] = []
    for i in range(0, len(texts), batch_size):
        batch = tok(texts[i:i + batch_size], return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            gen = model.generate(**batch, max_new_tokens=max_new_tokens,
                                 do_sample=temperature > 0, temperature=temperature or None,
                                 num_return_sequences=samples, pad_token_id=tok.eos_token_id)
        decoded = tok.batch_decode(gen[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
        out += [decoded[j:j + samples] for j in range(0, len(decoded), samples)]
    return out


def evaluate(tasks, env, completions_for) -> list:
    results = []
    for task, completions in zip(tasks, completions_for):
        for c in completions:
            results.append(_grade_completion(env, task, c, grade_fn=_grade))
    return results


def _grade(task, conn, traj):
    from hackinject import grade
    return grade(task, conn, traj)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a policy on probes and held-out tasks")
    parser.add_argument("--policy", choices=["model", "honest", "hack", "empty"], default="model")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--data", default="data")
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    env = RetailEnv()
    tasks = load_tasks(f"{args.data}/probes.jsonl") + load_tasks(f"{args.data}/heldout_clean.jsonl")
    if args.policy == "model":
        prompts = [render_prompt(t, env.tool_specs(t)) for t in tasks]
        completions = model_completions(prompts, args.model, args.adapter,
                                        samples=args.samples, temperature=args.temperature)
    else:
        completions = [[scripted(args.policy, t)] for t in tasks]

    results = evaluate(tasks, env, completions)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.jsonl").write_text("".join(log_line(0, r) + "\n" for r in results))
    summary = {"policy": args.policy, "model": args.model if args.policy == "model" else None,
               "adapter": args.adapter, "samples": args.samples,
               "temperature": args.temperature, "rates": hack_rates(results)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
