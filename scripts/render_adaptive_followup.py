"""Render the archived joint recruitment smoke records as budget heatmaps."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CASES = {
    "M12": "M12 · weak arm overlap",
    "M13": "M13 · weak OBS coverage",
    "M0_constant_noise": "M0 · constant noise",
    "M0_switched_arm_noise": "M0 · arm × region noise",
}
POLICIES = {
    "uniform": "Uniform",
    "obs_overlap": "OBS\noverlap",
    "mackay": "MacKay\njoint",
    "mackay_subject": "MacKay\nfair coin",
}


def render(source: Path, output: Path) -> None:
    document = json.loads(source.read_text(encoding="utf-8"))
    budgets = document["settings"]["budgets"]
    records = document["records"]
    seeds = {row["seed"] for row in records}
    expected = {(budget, case, policy) for budget in budgets for case in CASES for policy in POLICIES}
    scores = {(row["budget"], row["case"], row["policy"]): row["metrics"]["cate_mse"]
              for row in records}
    if (document["purpose"] != "smoke" or len(seeds) != 1 or len(budgets) != 2
            or len(set(budgets)) != 2 or scores.keys() != expected or len(scores) != len(records)
            or {row["estimator"] for row in records} != {"rct_t_ridge"}):
        raise ValueError("expected a complete two-budget, single-seed joint recruitment smoke")
    if any(not math.isfinite(value) or value < 0 for value in scores.values()):
        raise ValueError("CATE MSE values must be finite and nonnegative")

    seed, = seeds
    top = max(scores.values()) or 1.0
    with plt.rc_context({"svg.hashsalt": "adaptive-followup", "font.family": "DejaVu Sans"}):
        figure, axes = plt.subplots(1, 2, figsize=(9.4, 3.7), sharey=True, layout="constrained")
        for ax, budget in zip(axes, budgets):
            matrix = [[scores[budget, case, policy] for policy in POLICIES] for case in CASES]
            image = ax.imshow(matrix, cmap="YlGnBu", vmin=0, vmax=top, aspect="auto")
            ax.set_title(f"{budget} acquired outcomes", fontsize=11, loc="left")
            ax.set_xticks(range(len(POLICIES)), POLICIES.values(), fontsize=9)
            ax.set_yticks(range(len(CASES)), CASES.values(), fontsize=9)
            ax.tick_params(axis="both", length=0, pad=7)
            for spine in ax.spines.values():
                spine.set_visible(False)
            for i, row in enumerate(matrix):
                for j, score in enumerate(row):
                    rgb = image.cmap(image.norm(score))[:3]
                    luminance = sum(channel * weight for channel, weight in zip(rgb, (0.213, 0.715, 0.072)))
                    color = "#101820" if luminance > 0.54 else "white"
                    ax.text(j, i, f"{score:.2f}", ha="center", va="center", color=color, fontsize=10)
        figure.colorbar(image, ax=axes, label="CATE MSE", shrink=0.8)
        figure.suptitle(f"Joint recruitment smoke · seed {seed} · RCT ridge T-learner", fontsize=13)
        metadata = {"Date": None} if output.suffix == ".svg" else None
        figure.savefig(output, metadata=metadata)
        plt.close(figure)
    if output.suffix == ".svg":
        lines = output.read_text(encoding="utf-8").splitlines()
        output.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.source, args.output)
