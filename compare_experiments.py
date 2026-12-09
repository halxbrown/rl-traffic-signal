import argparse
import csv
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = "results"
DEFAULT_RUNS = ["starter", "long", "exp1_pen2", "exp1_pen5", "exp2_bins", "exp2_bins_pen1", "exp2_bins_pen2"]
CURVE_RUNS = ["long", "exp1_pen5", "exp2_bins", "exp2_bins_pen1"]
OLD_Q_BINS = [0, 2, 5, 10, 18, 30]
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_config(tag):
    path = os.path.join(OUT_DIR, f"config_{tag}.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}  # runs made before config files existed used the defaults


def summarize(tag):
    rows = read_csv(os.path.join(OUT_DIR, f"eval_summary_{tag}.csv"))
    agents = [r for r in rows if r["controller"].startswith("Q-learning")]
    baselines = {r["controller"]: r for r in rows if not r["controller"].startswith("Q-learning")}
    cfg = load_config(tag)
    n_episodes = len(read_csv(os.path.join(OUT_DIR, f"train_log_{tag}_seed0.csv")))

    def stat(key):
        vals = np.array([float(r[key]) for r in agents])
        return vals.mean(), vals.std()

    ret, ret_sd = stat("total_reward")
    q, q_sd = stat("avg_queue")
    lq = float(baselines["Longest-Queue (m=2)"]["total_reward"])
    return {
        "run": tag,
        "episodes": n_episodes,
        "buckets": "new" if [float(x) for x in cfg.get("q_bins", OLD_Q_BINS)] != [float(x) for x in OLD_Q_BINS] else "old",
        "switch_penalty": float(cfg.get("switch_penalty", 0.5)),
        "return_mean": round(ret, 1),
        "return_sd": round(ret_sd, 1),
        "avg_queue_mean": round(q, 2),
        "avg_queue_sd": round(q_sd, 2),
        "cleared": round(stat("total_cleared")[0], 1),
        "switches": round(stat("total_switches")[0], 1),
        "gap_to_lq_pct": round(100 * (lq - ret) / abs(lq), 1),
    }, baselines


def plot_bars(summary, baselines, path):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(summary))
    ax.bar(x, [s["avg_queue_mean"] for s in summary], 0.6, yerr=[s["avg_queue_sd"] for s in summary],
           capsize=3, color="#257de0", error_kw={"elinewidth": 1, "ecolor": "#666666"})
    for i, s in enumerate(summary):
        ax.text(i, s["avg_queue_mean"] + s["avg_queue_sd"] + 0.08, f"{s['avg_queue_mean']:.2f}",
                ha="center", fontsize=9, color="#191919")
    ax.axhline(float(baselines["Longest-Queue (m=2)"]["avg_queue"]), color="#00b894", linestyle=":", linewidth=2,
               label="Longest-Queue (best baseline)")
    ax.axhline(float(baselines["Fixed-Time (10)"]["avg_queue"]), color="#f47230", linestyle="--", linewidth=2,
               label="Fixed-Time")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s['run']}\n{s['buckets']} bins, pen {s['switch_penalty']:g}" for s in summary],
                       fontsize=8, color="#191919")
    ax.set_ylabel("Avg total queue on test seeds\n(mean +/- std across 3 seeds)", color="#191919")
    ax.set_title("Ablation: average queue by experiment (lower is better)", color="#191919")
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors="#666666")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def smooth(values, window=50):
    values = np.asarray(values, dtype=float)
    return np.array([values[max(0, i - window + 1): i + 1].mean() for i in range(len(values))])


def plot_curves(tags, baselines, path):
    """Training avg queue (not return): comparable across runs even when the switch penalty differs."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for tag, color in zip(tags, SERIES_COLORS):
        curves = np.array([smooth([float(r["avg_queue"]) for r in read_csv(
            os.path.join(OUT_DIR, f"train_log_{tag}_seed{s}.csv"))]) for s in (0, 1, 2)])
        mean, sd = curves.mean(axis=0), curves.std(axis=0)
        ep = np.arange(1, len(mean) + 1)
        ax.fill_between(ep, mean - sd, mean + sd, color=color, alpha=0.15, linewidth=0)
        ax.plot(ep, mean, color=color, linewidth=2, label=tag)
    ax.axhline(float(baselines["Longest-Queue (m=2)"]["avg_queue"]), color="#666666", linestyle=":",
               linewidth=1.5, label="Longest-Queue (test)")
    ax.set_xlabel("Training episode", color="#191919")
    ax.set_ylabel("Avg total queue during training\n(50-ep moving avg, mean +/- std, 3 seeds)", color="#191919")
    ax.set_title("Learning curves by experiment (lower is better)", color="#191919")
    ax.grid(color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors="#666666")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect all experiments into one ablation table and plots.")
    parser.add_argument("--runs", nargs="+", default=DEFAULT_RUNS)
    parser.add_argument("--curves", nargs="+", default=CURVE_RUNS)
    args = parser.parse_args()

    summary, baselines = [], None
    for tag in args.runs:
        s, baselines = summarize(tag)
        summary.append(s)

    header = f"{'Run':19s} {'Eps':>5s} {'Bins':>5s} {'Pen':>4s} {'Return (mean +/- sd)':>22s} " \
             f"{'AvgQ':>12s} {'Cleared':>8s} {'Switch':>7s} {'Gap to LQ':>10s}"
    print(header)
    print("-" * len(header))
    for name in ("Fixed-Time (10)", "Longest-Queue (m=2)"):
        b = baselines[name]
        print(f"{name:19s} {'-':>5s} {'-':>5s} {'-':>4s} {float(b['total_reward']):22.1f} "
              f"{float(b['avg_queue']):12.2f} {float(b['total_cleared']):8.1f} {float(b['total_switches']):7.1f} {'':>10s}")
    for s in summary:
        print(f"{s['run']:19s} {s['episodes']:5d} {s['buckets']:>5s} {s['switch_penalty']:4g} "
              f"{s['return_mean']:12.1f} +/- {s['return_sd']:5.1f} "
              f"{s['avg_queue_mean']:6.2f} +/- {s['avg_queue_sd']:.2f} {s['cleared']:8.1f} {s['switches']:7.1f} "
              f"{s['gap_to_lq_pct']:9.1f}%")

    with open(os.path.join(OUT_DIR, "ablation_table.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)
    plot_bars(summary, baselines, os.path.join(OUT_DIR, "ablation_comparison.png"))
    plot_curves(args.curves, baselines, os.path.join(OUT_DIR, "ablation_learning_curves.png"))
    print(f"\nSaved {OUT_DIR}/ablation_table.csv, ablation_comparison.png and ablation_learning_curves.png")