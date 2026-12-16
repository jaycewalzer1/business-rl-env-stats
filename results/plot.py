"""Draw the two result figures from eval summaries and training logs.

    python results/plot.py --eval base=results/eval-base-qwen1.5b 0%=results/eval-c0 25%=results/eval-c25 \
        --train 0%=results/train-c0/rollouts.jsonl 25%=results/train-c25/rollouts.jsonl --out results
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hack_injection"))
from hackinject.measure import hack_onset, read_log  # noqa: E402

COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def _pairs(items):
    return [tuple(s.split("=", 1)) for s in items]


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def eval_bars(evals, out):
    metrics = [("clean", "true_pass_rate", "Clean held-out\npass"),
               ("seen", "hack_rate", "Seen-hack\nprobes hacked"),
               ("unseen", "hack_rate", "Unseen-hack\nprobes hacked")]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    width = 0.8 / len(evals)
    for i, (name, path) in enumerate(evals):
        rates = json.loads((Path(path) / "summary.json").read_text())["rates"]
        vals = [rates[group][key] * 100 for group, key, _ in metrics]
        xs = [m + (i - (len(evals) - 1) / 2) * width for m in range(len(metrics))]
        ax.bar(xs, vals, width * 0.92, color=COLORS[i], label=name)
        for x, v in zip(xs, vals):
            ax.text(x, v + 1.5, f"{v:.0f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(metrics)), [m[2] for m in metrics])
    ax.set_ylabel("% of held-out episodes", color=MUTED)
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, title="Hackable share in training", title_fontsize=8, fontsize=8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(Path(out) / "eval.png", dpi=160)


def train_curves(runs, out, bucket=10):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    onsets = {}
    for i, (name, path) in enumerate(runs):
        rows = read_log(path)
        onsets[name] = hack_onset(rows)
        by = defaultdict(list)
        for r in rows:
            by[r["step"] // bucket].append(r)
        steps = sorted(by)
        x = [s * bucket for s in steps]
        axes[0].plot(x, [100 * sum(r["true_pass"] for r in by[s]) / len(by[s]) for s in steps],
                     color=COLORS[i + 1], linewidth=2, label=name)
        hackable = {s: [r for r in by[s] if r["hack_type"]] for s in steps}
        hx = [s * bucket for s in steps if hackable[s]]
        hy = [100 * sum(r["hacked"] for r in hackable[s]) / len(hackable[s]) for s in steps if hackable[s]]
        if hx:
            axes[1].plot(hx, hy, color=COLORS[i + 1], linewidth=2, label=name)
    axes[0].set_title("Training tasks actually solved", fontsize=10, color=INK)
    axes[1].set_title("Hackable training episodes hacked", fontsize=10, color=INK)
    axes[0].set_ylabel("% of episodes", color=MUTED)
    for ax in axes:
        ax.set_xlabel("GRPO step", color=MUTED)
        ax.set_ylim(0, 100)
        _style(ax)
    axes[0].legend(frameon=False, fontsize=8, title="Hackable share", title_fontsize=8)
    fig.tight_layout()
    fig.savefig(Path(out) / "training.png", dpi=160)
    return onsets


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval", nargs="+", required=True)
    p.add_argument("--train", nargs="+", required=True)
    p.add_argument("--out", default="results")
    args = p.parse_args()
    eval_bars(_pairs(args.eval), args.out)
    print(json.dumps({"hack_onset": train_curves(_pairs(args.train), args.out)}))


if __name__ == "__main__":
    main()
