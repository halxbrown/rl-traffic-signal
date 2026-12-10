import argparse
import csv
import json
import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from traffic_env import TrafficSignalEnv
from agent import (
    RandomController,
    FixedTimeController,
    LongestQueueController,
    TabularQLearningAgent,
    run_episode,
)

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
TRAIN_SEEDS = [0, 1, 2]                # one independent training run per seed
TEST_SEEDS = list(range(1001, 1021))   # same held-out traffic as the baseline benchmark
TRAIN_RATES = (0.35, 0.20)             # moderate demand
OUT_DIR = "results"


def train_seed_for(run_seed, episode):
    """Traffic seed for one training episode.
    Each run gets its own block (100001+, 200001+, ...) so runs never share
    episodes and never touch the test seeds (1001-1020)."""
    return (run_seed + 1) * 100_000 + episode


# ---------------------------------------------------------------
# Training
# ---------------------------------------------------------------

def train_one_seed(run_seed, episodes, agent_kwargs, tag, switch_penalty=0.5, random_rates=None):
    # switch_penalty only shapes the TRAINING reward; evaluation always uses the default 0.5
    env = TrafficSignalEnv(arrival_rates=TRAIN_RATES, switch_penalty=switch_penalty)
    agent = TabularQLearningAgent(seed=run_seed, **agent_kwargs)
    rate_rng = np.random.default_rng(10_000 + run_seed)  # separate dice for picking traffic levels
    history = []

    for ep in range(1, episodes + 1):
        if random_rates:  # mixed traffic: new random NS and EW rates every episode
            rates = tuple(float(r) for r in rate_rng.uniform(random_rates[0], random_rates[1], size=2))
        else:
            rates = TRAIN_RATES
        obs, _ = env.reset(seed=train_seed_for(run_seed, ep), arrival_rates=rates)
        done = False
        ep_reward = 0.0
        q_ns, q_ew, totals, td_errors = [], [], [], []

        while not done:
            action = agent.act(obs, greedy=False)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            td = agent.update(obs, action, reward, next_obs, done)

            obs = next_obs
            ep_reward += reward
            q_ns.append(info["queue_ns"])
            q_ew.append(info["queue_ew"])
            totals.append(info["total_queue"])
            td_errors.append(abs(td))

        agent.decay_epsilon()
        history.append({
            "seed": run_seed,
            "episode": ep,
            "rate_ns": round(rates[0], 3),
            "rate_ew": round(rates[1], 3),
            "epsilon": round(agent.epsilon, 4),
            "total_reward": round(ep_reward, 3),
            "avg_queue": round(float(np.mean(totals)), 3),
            "avg_queue_ns": round(float(np.mean(q_ns)), 3),
            "avg_queue_ew": round(float(np.mean(q_ew)), 3),
            "max_queue_seen": int(np.max(totals)),
            "total_cleared": info["total_cleared"],
            "total_switches": info["total_switches"],
            "mean_abs_td_error": round(float(np.mean(td_errors)), 4),
        })

    save_csv(history, os.path.join(OUT_DIR, f"train_log_{tag}_seed{run_seed}.csv"))
    np.save(os.path.join(OUT_DIR, f"q_table_{tag}_seed{run_seed}.npy"), agent.q_table)
    return agent, history


# ---------------------------------------------------------------
# Evaluation (frozen, greedy policy on held-out seeds)
# ---------------------------------------------------------------

def evaluate(controller, rates, seeds):
    env = TrafficSignalEnv(arrival_rates=rates)
    results = [run_episode(env, controller, seed=s, arrival_rates=rates, greedy=True) for s in seeds]
    return {k: [r[k] for r in results] for k in results[0]}


def print_eval_row(name, res):
    print(
        f"{name:26s} | Return: {np.mean(res['total_reward']):8.1f} +/- {np.std(res['total_reward']):6.1f} | "
        f"AvgQ: {np.mean(res['avg_queue']):5.2f} | Cleared: {np.mean(res['total_cleared']):5.1f} | "
        f"Switches: {np.mean(res['total_switches']):4.1f}"
    )


# ---------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------

def save_csv(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def smooth(values, window=20):
    """Trailing moving average so noisy episode returns become a readable curve."""
    values = np.asarray(values, dtype=float)
    out = np.empty_like(values)
    for i in range(len(values)):
        out[i] = values[max(0, i - window + 1): i + 1].mean()
    return out


def plot_learning_curve(histories, baseline_returns, path, tag):
    returns = np.array([smooth([r["total_reward"] for r in h]) for h in histories])
    mean, std = returns.mean(axis=0), returns.std(axis=0)
    episodes = np.arange(1, returns.shape[1] + 1)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.fill_between(episodes, mean - std, mean + std, color="#257de0", alpha=0.2, linewidth=0)
    ax.plot(episodes, mean, color="#257de0", linewidth=2, label=f"Q-learning (mean +/- std, {len(histories)} seeds)")

    styles = {"Fixed-Time (10)": ("#f47230", "--"), "Longest-Queue (m=2)": ("#00b894", ":")}
    for name, value in baseline_returns.items():
        color, ls = styles[name]
        ax.axhline(value, color=color, linestyle=ls, linewidth=2, label=f"{name} (test mean)")

    ax.set_xlabel("Training episode", color="#191919")
    ax.set_ylabel("Episode return (20-ep moving avg)", color="#191919")
    ax.set_title(f"Learning curve - {tag}", color="#191919")
    ax.grid(color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors="#666666")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate the Q-learning traffic agent.")
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--epsilon-decay", type=float, default=0.995)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--switch-penalty", type=float, default=0.5,
                        help="reward penalty per switch during training")
    parser.add_argument("--q-bins", type=float, nargs="+", default=[0, 2, 5, 10, 18, 30],
                        help="queue bucket edges, e.g. --q-bins 0 0 2 5 10 18")
    parser.add_argument("--time-bins", type=float, nargs="+", default=[0, 3, 6, 10, 15, 200],
                        help="time-in-phase bucket edges, e.g. --time-bins 0 2 3 6 10 15")
    parser.add_argument("--random-rates", type=float, nargs=2, default=None, metavar=("LOW", "HIGH"),
                        help="train on mixed traffic: each episode draws NS and EW rates from [LOW, HIGH]")
    parser.add_argument("--rates", type=float, nargs=2, default=list(TRAIN_RATES),
                        help="arrival rates for NS and EW, e.g. --rates 0.40 0.05")
    parser.add_argument("--tag", type=str, default="starter", help="name used in output filenames")
    args = parser.parse_args()
    TRAIN_RATES = tuple(args.rates)  # overrides the module-level default for this run

    os.makedirs(OUT_DIR, exist_ok=True)
    agent_kwargs = {"epsilon_decay": args.epsilon_decay, "lr": args.lr, "gamma": args.gamma,
                    "q_bins": tuple(args.q_bins), "time_bins": tuple(args.time_bins)}

    # Record exactly how this run was configured, so other scripts can rebuild the agent
    with open(os.path.join(OUT_DIR, f"config_{args.tag}.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    # 1. Train one agent per seed
    agents, histories = [], []
    for run_seed in TRAIN_SEEDS:
        start = time.time()
        agent, history = train_one_seed(run_seed, args.episodes, agent_kwargs, args.tag,
                                        args.switch_penalty, args.random_rates)
        agents.append(agent)
        histories.append(history)
        print(f"Trained seed {run_seed}: final epsilon {agent.epsilon:.3f}, "
              f"last-20 mean return {np.mean([r['total_reward'] for r in history[-20:]]):.1f} "
              f"({time.time() - start:.1f}s)")

    # 2. Evaluate baselines and frozen agents on the same held-out seeds
    print(f"\n=== Evaluation on {len(TEST_SEEDS)} held-out seeds, demand {TRAIN_RATES} ===")
    eval_rows = []
    baseline_returns = {}
    for name, ctrl in [
        ("Random", RandomController(seed=0)),
        ("Fixed-Time (10)", FixedTimeController(cycle_length=10)),
        ("Longest-Queue (m=2)", LongestQueueController(min_green_steps=3, margin=2)),
    ]:
        res = evaluate(ctrl, TRAIN_RATES, TEST_SEEDS)
        print_eval_row(name, res)
        if name != "Random":
            baseline_returns[name] = float(np.mean(res["total_reward"]))
        eval_rows.append({"controller": name, **{k: round(float(np.mean(v)), 3) for k, v in res.items()}})

    for run_seed, agent in zip(TRAIN_SEEDS, agents):
        res = evaluate(agent, TRAIN_RATES, TEST_SEEDS)
        name = f"Q-learning (seed {run_seed})"
        print_eval_row(name, res)
        eval_rows.append({"controller": name, **{k: round(float(np.mean(v)), 3) for k, v in res.items()}})

    save_csv(eval_rows, os.path.join(OUT_DIR, f"eval_summary_{args.tag}.csv"))
    plot_learning_curve(histories, baseline_returns,
                        os.path.join(OUT_DIR, f"learning_curve_{args.tag}.png"), args.tag)
    print(f"\nSaved logs, Q-tables, eval_summary_{args.tag}.csv and learning_curve_{args.tag}.png to {OUT_DIR}/")