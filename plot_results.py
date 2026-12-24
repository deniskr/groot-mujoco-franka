"""Plot the README figures docs/success-rate.png and docs/success-by-distance.png from evaluation trials."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import beta

# Evaluation folder -> label, in plotting order.
MODELS = {
    "20261218-1014_zero-shot": "zero-shot",
    "20261218-1024_checkpoint-6000": "checkpoint-6000",
    "20261218-1052_checkpoint-8000": "checkpoint-8000",
    "20261218-2205_checkpoint-10000": "checkpoint-10000",
    "20261224-0734_long-step500": "checkpoint-10000 + RL",
}
# Bar colours, one per model in the order above. Orange marks the new RL result.
RATE_COLOURS = ["#9c9c9c", "#257de0", "#257de0", "#257de0", "#f47230"]
DISTANCE_COLOURS = ["#8c8c8c", "#80b6f0", "#257de0", "#113f78", "#f47230"]

BIN_EDGES_M = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25]  # cube x, distance from the near edge of the workspace
# Not in trials.jsonl: training episodes per bin and the farthest demonstration (README "Where it fails").
TRAINING_EPISODES_PER_BIN = [29, 28, 28, 15, 0]
FARTHEST_DEMONSTRATION_CM = 19.3

TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 11, "text.color": TEXT, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": MUTED, "ytick.labelcolor": MUTED,
    "axes.edgecolor": GRID, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "xtick.major.size": 0, "ytick.major.size": 0, "savefig.dpi": 150,
})


def clopper_pearson_percent(lifted, trials):
    """Exact 95% confidence interval of lifted / trials, in percent."""
    low = beta.ppf(0.025, lifted, trials - lifted + 1) if lifted > 0 else 0.0
    high = beta.ppf(0.975, lifted + 1, trials - lifted) if lifted < trials else 1.0
    return 100 * low, 100 * high


def read_trials(folder):
    rows = [json.loads(line) for line in (folder / "trials.jsonl").read_text().splitlines()]
    return pd.DataFrame({"lifted": [row["lifted"] for row in rows], "cube_x": [row["layout"]["cube"][0] for row in rows]})


def count_table(evaluations_dir):
    """One row per (model, cube-x bin) with lifted and trials; bin "all" holds the totals."""
    table = []
    for folder, label in MODELS.items():
        trials = read_trials(evaluations_dir / folder)
        bins = pd.cut(trials.cube_x, BIN_EDGES_M, include_lowest=True)
        if bins.isna().any():
            raise SystemExit(f"{folder}: cube x outside {BIN_EDGES_M[0]}..{BIN_EDGES_M[-1]} m")
        for bin_index, group in trials.groupby(bins.cat.codes):
            table.append((label, bin_index, group.lifted.sum(), len(group)))
        table.append((label, "all", trials.lifted.sum(), len(trials)))
    table = pd.DataFrame(table, columns=["model", "bin", "lifted", "trials"])
    table[["ci_low", "ci_high"]] = [clopper_pearson_percent(k, n) for k, n in zip(table.lifted, table.trials)]
    table["percent"] = 100 * table.lifted / table.trials
    return table


def plot_success_rate(totals, path):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(len(totals))
    ax.bar(x, totals.percent, width=0.5, color=RATE_COLOURS)
    ax.errorbar(x, totals.percent, [totals.percent - totals.ci_low, totals.ci_high - totals.percent],
                fmt="none", ecolor=MUTED, elinewidth=2, capsize=6, capthick=1.5)
    for i, row in enumerate(totals.itertuples()):
        ax.text(i, row.ci_high + 7.5, f"{row.lifted} / {row.trials}", ha="center", fontsize=11)
        ax.text(i, row.ci_high + 2, f"{row.percent:.1f}%, CI {row.ci_low:.1f}–{row.ci_high:.1f}%",
                ha="center", fontsize=8.5, color=MUTED)
    ax.set_xticks(x, [label.replace(" + ", "\n+ ") for label in totals.model])
    ax.set_ylim(0, 72)
    ax.set_ylabel("Cube lifted (% of 300 trials)")
    fig.tight_layout()
    fig.savefig(path)


def plot_success_by_distance(per_bin, path):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    bar_width = 0.15
    for model_index, (label, colour) in enumerate(zip(MODELS.values(), DISTANCE_COLOURS)):
        rows = per_bin[per_bin.model == label]
        x = rows.bin.to_numpy(dtype=float) + (model_index - 2) * bar_width
        ax.bar(x, rows.percent, width=bar_width - 0.015, color=colour, label=label)
        ax.errorbar(x, rows.percent, [rows.percent - rows.ci_low, rows.ci_high - rows.percent],
                    fmt="none", ecolor=MUTED, elinewidth=1.2, capsize=2.5)
    for boundary in np.arange(0.5, len(TRAINING_EPISODES_PER_BIN) - 1):
        ax.axvline(boundary, color=GRID, linewidth=1.5, zorder=0)
    farthest = (FARTHEST_DEMONSTRATION_CM - 2.5) / 5  # bins are 5 cm wide, centred at 0, 1, 2, ...
    ax.axvline(farthest, color=MUTED, linestyle="--", linewidth=1.2)
    ax.text(farthest + 0.06, 87, f"farthest demonstration\n(x = {FARTHEST_DEMONSTRATION_CM} cm)", va="top", fontsize=9.5, color=MUTED)
    bin_names = [f"{100 * low:.0f}–{100 * high:.0f} cm\n{episodes} demos"
                 for low, high, episodes in zip(BIN_EDGES_M, BIN_EDGES_M[1:], TRAINING_EPISODES_PER_BIN)]
    ax.set_xticks(range(len(bin_names)), bin_names)
    ax.set_xlim(-0.5, len(bin_names) - 0.5)
    ax.set_ylim(0, 88)
    ax.set_yticks(range(0, 81, 20))
    ax.set_ylabel("Cube lifted (% of trials in bin)")
    ax.set_xlabel("Cube distance from the near edge of the workspace  (demos: training episodes with the cube in the bin)", fontsize=10)
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, 0.06), ncol=len(MODELS), frameon=False, fontsize=9.5,
               handlelength=1.2, columnspacing=1.0)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.96, bottom=0.33)  # the x label may run past the plot area
    fig.savefig(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluations", type=Path, default=Path("../groot-output/outputs/evaluations"))
    parser.add_argument("--out", type=Path, default=Path("docs"))
    args = parser.parse_args()

    table = count_table(args.evaluations)
    totals, per_bin = table[table.bin == "all"], table[table.bin != "all"]
    print(table.pivot(index="model", columns="bin", values="lifted").loc[list(MODELS.values())].to_string())
    print("trials per bin:", per_bin.groupby("bin", sort=True).trials.first().tolist())
    print(totals[["model", "lifted", "trials", "percent", "ci_low", "ci_high"]].round(1).to_string(index=False))

    args.out.mkdir(parents=True, exist_ok=True)
    plot_success_rate(totals, args.out / "success-rate.png")
    plot_success_by_distance(per_bin, args.out / "success-by-distance.png")


if __name__ == "__main__":
    main()
