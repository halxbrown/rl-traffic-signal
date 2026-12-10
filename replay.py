import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from traffic_env import TrafficSignalEnv
from agent import TabularQLearningAgent, LongestQueueController, load_trained_agent

OUT_DIR = "results"
LIGHT_COLORS = {"GREEN": "#00b894", "RED": "#ec4647", "YELLOW": "#f2a600"}


def rollout(agent, seed, rates):
    """Play one greedy episode and record a snapshot of every step."""
    env = TrafficSignalEnv(arrival_rates=rates)
    obs, _ = env.reset(seed=seed, arrival_rates=rates)
    frames, total_reward, done = [], 0.0, False
    while not done:
        action = agent.act(obs, greedy=True)
        obs, reward, term, trunc, info = env.step(action)
        done = term or trunc
        total_reward += reward
        frames.append({**info, "action": action, "reward": reward, "cum_reward": total_reward})
    summary = {
        "return": round(total_reward, 1),
        "avg_queue": round(float(np.mean([f["total_queue"] for f in frames])), 2),
        "max_queue": int(max(f["total_queue"] for f in frames)),
        "cleared": frames[-1]["total_cleared"],
        "switches": frames[-1]["total_switches"],
    }
    return frames, summary


def light_state(frame, approach):
    """'GREEN', 'RED' or 'YELLOW' for approach 0 (NS) or 1 (EW)."""
    if frame["clearance_timer"] > 0:
        return "YELLOW"
    return "GREEN" if frame["active_phase"] == approach else "RED"


def trace_lines(title, frames, summary):
    lines = [f"=== {title} ===", f"Summary: {summary}", "",
             " step | NS light | EW light | action | Q_NS Q_EW total | cleared | switches | cum reward"]
    for f in frames:
        lines.append(
            f" {f['step']:4d} | {light_state(f, 0):8s} | {light_state(f, 1):8s} | "
            f"{'SWITCH' if f['action'] else 'HOLD  '} | {f['queue_ns']:4d} {f['queue_ew']:4d} {f['total_queue']:5d} | "
            f"{f['total_cleared']:7d} | {f['total_switches']:8d} | {f['cum_reward']:10.1f}"
        )
    return lines


def save_gif(before, after, path, labels=("Before (untrained)", "After (trained)"), fps=10):
    n = min(len(before), len(after))
    steps = np.arange(1, n + 1)
    q_before = [f["total_queue"] for f in before[:n]]
    q_after = [f["total_queue"] for f in after[:n]]
    y_max = max(10, max(q_before + q_after) + 2)

    fig, (ax_b, ax_a, ax_line) = plt.subplots(1, 3, figsize=(13, 4.2),
                                              gridspec_kw={"width_ratios": [1, 1, 2]})
    fig.suptitle(f"Traffic signal control: {labels[0]} vs. {labels[1]} (same traffic)", color="#191919")

    bar_sets = []
    for ax, label in [(ax_b, labels[0]), (ax_a, labels[1])]:
        bars = ax.bar(["NS", "EW"], [0, 0], width=0.6)
        ax.set_ylim(0, y_max)
        ax.set_ylabel("Cars waiting", color="#191919")
        ax.set_title(label, color="#191919")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        bar_sets.append(bars)

    ax_line.set_xlim(1, n)
    ax_line.set_ylim(0, y_max)
    ax_line.set_xlabel("Simulation step", color="#191919")
    ax_line.set_ylabel("Total queue", color="#191919")
    ax_line.grid(color="#e5e5e5", linewidth=0.8)
    for side in ("top", "right"):
        ax_line.spines[side].set_visible(False)
    (line_b,) = ax_line.plot([], [], color="#f47230", linestyle="--", linewidth=2, label=labels[0])
    (line_a,) = ax_line.plot([], [], color="#257de0", linewidth=2, label=labels[1])
    ax_line.legend(frameon=False, loc="upper left")
    step_text = ax_line.text(0.98, 0.95, "", transform=ax_line.transAxes, ha="right", va="top", color="#666666")
    light_texts = [ax.text(0.5, 0.97, "", transform=ax.transAxes, ha="center", va="top", fontsize=9,
                           color="#191919") for ax in (ax_b, ax_a)]

    def update(i):
        for bars, frames, txt in [(bar_sets[0], before, light_texts[0]), (bar_sets[1], after, light_texts[1])]:
            f = frames[i]
            for approach, bar in enumerate(bars):
                bar.set_height(f["queue_ns"] if approach == 0 else f["queue_ew"])
                bar.set_color(LIGHT_COLORS[light_state(f, approach)])
            bars[0].axes.set_xticks([0, 1])
            bars[0].axes.set_xticklabels([f"NS\n{light_state(f, 0)}", f"EW\n{light_state(f, 1)}"])
            txt.set_text(f"cleared {f['total_cleared']}  |  switches {f['total_switches']}")
        line_b.set_data(steps[: i + 1], q_before[: i + 1])
        line_a.set_data(steps[: i + 1], q_after[: i + 1])
        step_text.set_text(f"step {i + 1}/{n}")
        return []

    anim = FuncAnimation(fig, update, frames=n, interval=1000 // fps)
    fig.tight_layout()
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Before vs. After replay on one identical traffic episode.")
    parser.add_argument("--tag", default="exp3_mixed", help="which trained run to load as 'After'")
    parser.add_argument("--seed", type=int, default=1,
                        help="which training run's Q-table to load (1 = median of the 3 final runs)")
    parser.add_argument("--episode", type=int, default=1001, help="test traffic seed to replay")
    parser.add_argument("--rates", type=float, nargs=2, default=[0.35, 0.20])
    parser.add_argument("--compare", choices=["untrained", "longest-queue"], default="untrained",
                        help="what to show on the left: the untrained agent, or the Longest-Queue baseline")
    parser.add_argument("--no-gif", action="store_true", help="skip the animation (faster)")
    args = parser.parse_args()
    rates = tuple(args.rates)
    os.makedirs(OUT_DIR, exist_ok=True)

    if args.compare == "untrained":
        # "Before": a brand-new agent. Its Q-table is all zeros, so every choice is a coin flip.
        before_agent = TabularQLearningAgent(seed=args.seed)
        labels = ("Before (untrained)", "After (trained)")
    else:
        # Failure-mode analysis: put the trained agent next to the best baseline instead
        before_agent = LongestQueueController(min_green_steps=3, margin=2)
        labels = ("Longest-Queue", "Trained agent")
    # "After": the same agent class, loaded with a trained Q-table.
    after_agent = load_trained_agent(args.tag, args.seed)

    before, before_sum = rollout(before_agent, args.episode, rates)
    after, after_sum = rollout(after_agent, args.episode, rates)

    name = f"{args.tag}_seed{args.seed}_ep{args.episode}" + ("_vs_lq" if args.compare == "longest-queue" else "")
    before_lines = trace_lines(f"{labels[0].upper()}, episode {args.episode}, rates {rates}", before, before_sum)
    after_lines = trace_lines(f"{labels[1].upper()} ({args.tag}, seed {args.seed}), episode {args.episode}, "
                              f"rates {rates}", after, after_sum)
    trace_path = os.path.join(OUT_DIR, f"replay_trace_{name}.txt")
    with open(trace_path, "w") as f:
        f.write("\n".join(before_lines + [""] + after_lines) + "\n")

    print(f"{labels[0]:>20s}:", before_sum)
    print(f"{labels[1]:>20s}:", after_sum)
    print(f"\nFirst 25 steps, {labels[0]}:")
    print("\n".join(before_lines[3:3 + 26]))
    print(f"\nFull step-by-step traces saved to {trace_path}")

    if not args.no_gif:
        gif_path = os.path.join(OUT_DIR, f"replay_{name}.gif")
        print("Rendering GIF (takes about a minute)...")
        save_gif(before, after, gif_path, labels)
        print(f"Saved {gif_path}")