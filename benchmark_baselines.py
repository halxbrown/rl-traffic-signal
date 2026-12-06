import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")  # draw straight to a file, no pop-up window
import matplotlib.pyplot as plt

from traffic_env import TrafficSignalEnv
from agent import RandomController, FixedTimeController, LongestQueueController, run_episode

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
TEST_SEEDS = list(range(1001, 1021))  # 20 held-out traffic seeds (never used for training)
DEMAND_LEVELS = {
    "Moderate (0.35, 0.20)": (0.35, 0.20),
    "Heavy asymmetric (0.50, 0.25)": (0.50, 0.25),
}
CONTROLLERS = {
    "Random": lambda: RandomController(seed=0),
    "Fixed-Time (10)": lambda: FixedTimeController(cycle_length=10),
    "Longest-Queue (m=2)": lambda: LongestQueueController(min_green_steps=3, margin=2),
}
METRICS = ["total_reward", "avg_queue", "max_queue", "total_cleared", "total_switches"]
OUT_DIR = "results"


def benchmark():
    rows = []
    for demand_name, rates in DEMAND_LEVELS.items():
        env = TrafficSignalEnv(arrival_rates=rates)
        for ctrl_name, make_ctrl in CONTROLLERS.items():
            ctrl = make_ctrl()  # fresh controller per demand level
            for seed in TEST_SEEDS:
                res = run_episode(env, ctrl, seed=seed, arrival_rates=rates)
                rows.append({"demand": demand_name, "controller": ctrl_name, "seed": seed, **res})
    return rows


def summarize(rows):
    summary = {}
    for r in rows:
        key = (r["demand"], r["controller"])
        summary.setdefault(key, {m: [] for m in METRICS})
        for m in METRICS:
            summary[key][m].append(r[m])
    return summary


def print_table(summary):
    print(f"\n{'Demand':32s} {'Controller':22s} {'Return':>18s} {'AvgQueue':>13s} "
          f"{'MaxQueue':>9s} {'Cleared':>9s} {'Switches':>9s}")
    print("-" * 118)
    for (demand, ctrl), vals in summary.items():
        print(
            f"{demand:32s} {ctrl:22s} "
            f"{np.mean(vals['total_reward']):9.1f} +/- {np.std(vals['total_reward']):5.1f} "
            f"{np.mean(vals['avg_queue']):6.2f} +/- {np.std(vals['avg_queue']):4.2f} "
            f"{np.mean(vals['max_queue']):9.1f} "
            f"{np.mean(vals['total_cleared']):9.1f} "
            f"{np.mean(vals['total_switches']):9.1f}"
        )


def save_csv(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot(summary, path):
    colors = {"Random": "#257de0", "Fixed-Time (10)": "#f47230", "Longest-Queue (m=2)": "#00b894"}
    demands = list(DEMAND_LEVELS.keys())
    ctrls = list(CONTROLLERS.keys())
    x = np.arange(len(demands))
    width = 0.24

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    panels = [("avg_queue", "Average total queue (vehicles)\nlower is better"),
              ("total_cleared", "Vehicles cleared per episode\nhigher is better")]

    for ax, (metric, title) in zip(axes, panels):
        for i, ctrl in enumerate(ctrls):
            means = [np.mean(summary[(d, ctrl)][metric]) for d in demands]
            stds = [np.std(summary[(d, ctrl)][metric]) for d in demands]
            ax.bar(x + (i - 1) * width, means, width * 0.92, yerr=stds, capsize=3,
                   color=colors[ctrl], label=ctrl, error_kw={"elinewidth": 1, "ecolor": "#666666"})
        ax.set_xticks(x)
        ax.set_xticklabels(demands, color="#191919")
        ax.set_title(title, fontsize=11, color="#191919")
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors="#666666")

    axes[0].legend(frameon=False)
    fig.suptitle(f"Baseline controllers - mean +/- std over {len(TEST_SEEDS)} test seeds",
                 fontsize=12, color="#191919")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = benchmark()
    summary = summarize(rows)
    print_table(summary)
    save_csv(rows, os.path.join(OUT_DIR, "baseline_benchmark.csv"))
    plot(summary, os.path.join(OUT_DIR, "baseline_benchmark.png"))
    print(f"\nSaved {OUT_DIR}/baseline_benchmark.csv and {OUT_DIR}/baseline_benchmark.png")