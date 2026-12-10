import argparse
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from traffic_env import TrafficSignalEnv
from agent import FixedTimeController, LongestQueueController, load_trained_agent, run_episode

OUT_DIR = "results"
SPLITS = {
    # Validation: the seeds we already used to compare experiments; fine for choosing between models
    "val": list(range(1001, 1021)),
    # Final: brand-new seeds, never used for training OR for choosing between experiments
    "final": list(range(5001, 5051)),
}
FINAL_SEEDS = SPLITS["final"]
DEMANDS = {
    "Moderate": (0.35, 0.20),
    "Heavy asymmetric": (0.50, 0.25),
    "Reversed (EW busier)": (0.20, 0.35),
}
COLORS = {"Fixed-Time": "#f47230", "Longest-Queue": "#00b894", "Q-learning (final)": "#257de0"}


def evaluate_all(tag, run_seeds):
    rows = []
    agents = {s: load_trained_agent(tag, s) for s in run_seeds}
    for demand, rates in DEMANDS.items():
        env = TrafficSignalEnv(arrival_rates=rates)
        controllers = [("Fixed-Time", None, FixedTimeController(cycle_length=10)),
                       ("Longest-Queue", None, LongestQueueController(min_green_steps=3, margin=2))]
        controllers += [("Q-learning (final)", s, agents[s]) for s in run_seeds]
        for name, run_seed, ctrl in controllers:
            for ep_seed in FINAL_SEEDS:
                res = run_episode(env, ctrl, seed=ep_seed, arrival_rates=rates, greedy=True)
                rows.append({"demand": demand, "controller": name, "run_seed": run_seed,
                             "episode_seed": ep_seed, **res})
    return rows


def summarize(rows):
    out = []
    for demand in DEMANDS:
        lq = {r["episode_seed"]: r["avg_queue"] for r in rows
              if r["demand"] == demand and r["controller"] == "Longest-Queue"}
        for name in COLORS:
            sel = [r for r in rows if r["demand"] == demand and r["controller"] == name]
            q = np.array([r["avg_queue"] for r in sel])
            entry = {
                "demand": demand,
                "controller": name,
                "episodes": len(sel),
                "return": round(float(np.mean([r["total_reward"] for r in sel])), 1),
                "avg_queue": round(float(q.mean()), 2),
                "avg_queue_sd": round(float(q.std()), 2),
                "max_queue": round(float(np.mean([r["max_queue"] for r in sel])), 1),
                "cleared": round(float(np.mean([r["total_cleared"] for r in sel])), 1),
                "switches": round(float(np.mean([r["total_switches"] for r in sel])), 1),
            }
            if name == "Q-learning (final)":
                # paired comparison: same traffic, agent vs Longest-Queue
                wins = [r["avg_queue"] < lq[r["episode_seed"]] for r in sel]
                per_seed = [np.mean([r["avg_queue"] for r in sel if r["run_seed"] == s])
                            for s in sorted({r["run_seed"] for r in sel})]
                entry["win_rate_vs_lq"] = round(100 * float(np.mean(wins)), 1)
                entry["seed_spread"] = " / ".join(f"{v:.2f}" for v in per_seed)
            out.append(entry)
    return out


def plot(summary, path):
    demands = list(DEMANDS)
    names = list(COLORS)
    x = np.arange(len(demands))
    width = 0.26
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for i, name in enumerate(names):
        vals = [next(s for s in summary if s["demand"] == d and s["controller"] == name) for d in demands]
        ax.bar(x + (i - 1) * width, [v["avg_queue"] for v in vals], width * 0.92,
               yerr=[v["avg_queue_sd"] for v in vals], capsize=3, color=COLORS[name], label=name,
               error_kw={"elinewidth": 1, "ecolor": "#666666"})
        for xi, v in zip(x, vals):
            ax.text(xi + (i - 1) * width, v["avg_queue"] + v["avg_queue_sd"] + 0.15, f"{v['avg_queue']:.2f}",
                    ha="center", fontsize=8, color="#191919")
    ax.set_xticks(x)
    ax.set_xticklabels(demands, color="#191919")
    ax.set_ylabel("Avg total queue (vehicles)\nmean +/- std over test episodes", color="#191919")
    ax.set_title(f"Evaluation on {len(FINAL_SEEDS)} held-out traffic seeds (lower is better)", color="#191919")
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors="#666666")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Final out-of-sample evaluation of the frozen policy.")
    parser.add_argument("--tag", default="exp2_bins_pen1")
    parser.add_argument("--run-seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--split", choices=list(SPLITS), default="final",
                        help="'val' to compare models, 'final' only for the chosen model")
    args = parser.parse_args()
    FINAL_SEEDS = SPLITS[args.split]  # evaluate_all() and plot() read this module-level name
    os.makedirs(OUT_DIR, exist_ok=True)

    rows = evaluate_all(args.tag, args.run_seeds)
    summary = summarize(rows)

    print(f"Policy: '{args.tag}' (runs {args.run_seeds}), split '{args.split}': "
          f"{len(FINAL_SEEDS)} seeds per demand level\n")
    print(f"{'Demand':24s} {'Controller':20s} {'Return':>8s} {'AvgQ':>13s} {'MaxQ':>6s} {'Cleared':>8s} "
          f"{'Switch':>7s} {'Win vs LQ':>10s}  Per-seed AvgQ")
    for s in summary:
        print(f"{s['demand']:24s} {s['controller']:20s} {s['return']:8.1f} "
              f"{s['avg_queue']:6.2f} +/- {s['avg_queue_sd']:4.2f} {s['max_queue']:6.1f} {s['cleared']:8.1f} "
              f"{s['switches']:7.1f} {str(s.get('win_rate_vs_lq', '')) + ('%' if 'win_rate_vs_lq' in s else ''):>10s}  "
              f"{s.get('seed_spread', '')}")

    suffix = f"{args.tag}_{args.split}"
    for name, data in [(f"final_eval_episodes_{suffix}.csv", rows), (f"final_eval_summary_{suffix}.csv", summary)]:
        keys = list(dict.fromkeys(k for r in data for k in r))
        with open(os.path.join(OUT_DIR, name), "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(data)
    plot(summary, os.path.join(OUT_DIR, f"final_comparison_{suffix}.png"))
    print(f"\nSaved {OUT_DIR}/final_eval_episodes_{suffix}.csv, final_eval_summary_{suffix}.csv "
          f"and final_comparison_{suffix}.png")