import argparse
import csv
import glob
import json
import os

import numpy as np

from traffic_env import TrafficSignalEnv
from agent import TabularQLearningAgent

OUT_DIR = "results"
TEST_SEEDS = list(range(1001, 1021))
EPISODE_STEPS = 200

# Thresholds (kept in one place so they are easy to justify in the report)
THRASH_RATE = 0.12          # switches per step; the physical max is 0.20 (1 switch per 5-step cycle)
STARVE_WAIT = 25            # avg (per episode) longest red wait with cars queued; Longest-Queue scores ~18
IMBALANCE_RATIO = 3.0       # one approach's avg queue this many times the other's
MAX_BLIND = 0.02            # share of greedy decisions made in states with an untried action
SEED_CV = 0.15              # std / |mean| of frozen returns across seeds
BASELINE_GAP = 0.05         # agent within 5% of the best baseline counts as "matching" it


# ---------------------------------------------------------------
# Loading
# ---------------------------------------------------------------

def load_csv(path):
    with open(path, newline="") as f:
        return [{k: (float(v) if k != "controller" else v) for k, v in row.items()}
                for row in csv.DictReader(f)]


def load_config(tag):
    """Agent settings saved by train_eval.py (falls back to the defaults for older runs)."""
    path = os.path.join(OUT_DIR, f"config_{tag}.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def make_agent(config):
    kwargs = {k: tuple(config[k]) for k in ("q_bins", "time_bins") if k in config}
    return TabularQLearningAgent(**kwargs)


def load_run(tag):
    log_paths = sorted(glob.glob(os.path.join(OUT_DIR, f"train_log_{tag}_seed*.csv")))
    if not log_paths:
        raise SystemExit(f"No training logs found for tag '{tag}' in {OUT_DIR}/")
    logs = {int(p.split("seed")[-1].split(".")[0]): load_csv(p) for p in log_paths}
    eval_rows = load_csv(os.path.join(OUT_DIR, f"eval_summary_{tag}.csv"))
    return logs, eval_rows


# ---------------------------------------------------------------
# Greedy rollouts of the saved policies (sample episode traces)
# ---------------------------------------------------------------

def behaviour_stats(q_table, rates, config):
    agent = make_agent(config)
    agent.q_table = q_table
    env = TrafficSignalEnv(arrival_rates=rates)
    switches, red_waits, q_ns, q_ew, wasted = [], [], [], [], []
    blind, decisions = 0, 0

    for s in TEST_SEEDS:
        obs, _ = env.reset(seed=s, arrival_rates=rates)
        done, red_wait, ep_longest, n_wasted = False, [0, 0], [0, 0], 0
        while not done:
            state = agent.discretize(obs)
            blind += bool(np.any(q_table[state] == 0))  # an action here was never tried
            decisions += 1
            obs, _, term, trunc, info = env.step(agent.act(obs, greedy=True))
            done = term or trunc
            queues = [info["queue_ns"], info["queue_ew"]]
            q_ns.append(queues[0])
            q_ew.append(queues[1])
            for a in (0, 1):
                on_red = info["clearance_timer"] > 0 or info["active_phase"] != a
                red_wait[a] = red_wait[a] + 1 if (on_red and queues[a] > 0) else 0
                ep_longest[a] = max(ep_longest[a], red_wait[a])
            green = info["active_phase"]
            if info["clearance_timer"] == 0 and queues[green] == 0 and queues[1 - green] >= 3:
                n_wasted += 1
        switches.append(info["total_switches"])
        wasted.append(n_wasted)
        red_waits.append(ep_longest)

    return {
        "switches": float(np.mean(switches)),
        "avg_q_ns": float(np.mean(q_ns)),
        "avg_q_ew": float(np.mean(q_ew)),
        "longest_red_wait": np.mean(red_waits, axis=0).tolist(),  # [NS, EW], averaged over episodes
        "worst_red_wait": int(np.max(red_waits)),
        "wasted_green": float(np.mean(wasted)),
        "coverage": float(np.count_nonzero(q_table) / q_table.size),
        "blind": blind / decisions,
    }


# ---------------------------------------------------------------
# Checks: each returns a list of (level, title, detail, suggestion)
# ---------------------------------------------------------------

def check_learning(logs):
    out = []
    for seed, rows in logs.items():
        n = len(rows)
        k = max(5, n // 5)
        early = np.mean([r["total_reward"] for r in rows[:k]])
        late = np.mean([r["total_reward"] for r in rows[-k:]])
        late_std = np.std([r["total_reward"] for r in rows[-k:]])
        gain = (late - early) / abs(early)
        if gain < 0.10:
            out.append(("WARN", f"FLAT LEARNING (seed {seed})",
                        f"Return moved only {gain:+.0%} (early {early:.0f} -> late {late:.0f}).",
                        "Train longer, raise lr, or check the reward scale and state buckets."))
        else:
            out.append(("OK", f"Learning progress (seed {seed})",
                        f"Return improved {gain:+.0%} (early {early:.0f} -> late {late:.0f}).", ""))
        if late_std > 0.35 * abs(late):  # some spread is just traffic randomness
            out.append(("WARN", f"HIGH LATE-TRAINING VARIANCE (seed {seed})",
                        f"Std of the last {k} episode returns is {late_std:.0f} ({late_std / abs(late):.0%} of the mean).",
                        "Lower lr late in training, or check that epsilon_end is not too high."))
    return out


def check_exploration(logs, epsilon_end):
    out = []
    final_eps = {seed: rows[-1]["epsilon"] for seed, rows in logs.items()}
    worst = max(final_eps.values())
    if worst > epsilon_end + 0.01:
        out.append(("FAIL", "EXPLORATION NEVER FINISHED",
                    f"Final epsilon is {worst:.3f}, but the floor is {epsilon_end}. "
                    f"The agent was still acting randomly {worst:.0%} of the time when training stopped.",
                    "Train for more episodes or use a faster epsilon_decay."))
    else:
        out.append(("OK", "Exploration schedule", f"Epsilon reached its floor ({worst:.3f}).", ""))
    return out


def check_behaviour(stats_by_seed):
    out = []
    for seed, st in stats_by_seed.items():
        rate = st["switches"] / EPISODE_STEPS
        if rate > THRASH_RATE:
            out.append(("WARN", f"PHASE THRASHING (seed {seed})",
                        f"{st['switches']:.1f} switches/episode ({rate:.2f} per step; the physical max is 0.20). "
                        f"Each switch costs a yellow step where nobody moves.",
                        "Increase switch_penalty (env) so that frequent switching is costly."))

        typical_wait = max(st["longest_red_wait"])
        side = "NS" if st["longest_red_wait"][0] >= st["longest_red_wait"][1] else "EW"
        hi, lo = max(st["avg_q_ns"], st["avg_q_ew"]), min(st["avg_q_ns"], st["avg_q_ew"])
        if typical_wait > STARVE_WAIT or (hi > 2 and hi > IMBALANCE_RATIO * max(lo, 0.1)):
            out.append(("WARN", f"LANE STARVATION (seed {seed})",
                        f"{side}'s longest red wait with cars queued averages {typical_wait:.0f} steps per episode "
                        f"(worst {st['worst_red_wait']}); avg queue NS {st['avg_q_ns']:.2f} vs EW {st['avg_q_ew']:.2f}.",
                        "Add a waiting-time term to the reward, or check the time-in-phase buckets."))

        if st["wasted_green"] > 20:
            out.append(("WARN", f"WASTED GREEN (seed {seed})",
                        f"{st['wasted_green']:.1f}/200 steps give green to an empty road while 3+ cars wait on red.",
                        "The state may not show which side is empty: use finer queue buckets near 0."))

        if st["blind"] > MAX_BLIND:
            out.append(("WARN", f"UNTRAINED DECISIONS (seed {seed})",
                        f"{st['blind']:.1%} of greedy decisions happen in states where an action was never tried "
                        f"(Q-table coverage {st['coverage']:.0%}). The frozen policy is guessing there.",
                        "Train longer or slow the epsilon decay so exploration reaches these states."))
    return out


def check_seeds_and_baselines(eval_rows):
    out = []
    agents = [r for r in eval_rows if r["controller"].startswith("Q-learning")]
    baselines = [r for r in eval_rows if not r["controller"].startswith("Q-learning")]
    returns = np.array([r["total_reward"] for r in agents])
    cv = returns.std() / abs(returns.mean())
    if cv > SEED_CV:
        out.append(("WARN", "HIGH SEED VARIANCE",
                    f"Frozen returns across seeds: {', '.join(f'{x:.0f}' for x in returns)} "
                    f"(std is {cv:.0%} of the mean). Results depend on which seed you got.",
                    "Train longer, lower lr, or report the mean over more seeds."))
    else:
        out.append(("OK", "Seed consistency", f"Frozen returns across seeds vary by {cv:.0%} of the mean.", ""))

    best = max(baselines, key=lambda r: r["total_reward"])
    mean_ret = returns.mean()
    gap = (best["total_reward"] - mean_ret) / abs(best["total_reward"])
    if gap > BASELINE_GAP:
        out.append(("WARN", "BEHIND BEST BASELINE",
                    f"Agent mean {mean_ret:.0f} vs {best['controller']} {best['total_reward']:.0f} "
                    f"({gap:.0%} worse). Agent avg queue {np.mean([r['avg_queue'] for r in agents]):.2f} "
                    f"vs {best['avg_queue']:.2f}.",
                    "See the other findings for the likely causes."))
    else:
        out.append(("OK", "Baseline comparison",
                    f"Agent mean {mean_ret:.0f} matches or beats {best['controller']} ({best['total_reward']:.0f}).", ""))
    return out


def check_state_design(agent, env):
    """Buckets that can never be reached waste table space."""
    out = []
    dead_q = agent.q_bins[-1] >= env.max_queue     # last bucket needs MORE than this many cars
    dead_t = agent.time_bins[-1] >= env.max_steps  # last bucket needs MORE than this many steps
    if dead_q or dead_t:
        out.append(("INFO", "UNREACHABLE STATE BUCKETS",
                    f"The last queue bucket needs more than {int(agent.q_bins[-1])} cars (cap {env.max_queue}) and the last "
                    f"time bucket needs more than {int(agent.time_bins[-1])} steps (episode {env.max_steps}).",
                    "Trim the final bucket edge so every bucket can occur."))
    if agent.q_bins[1] > 0:
        out.append(("INFO", "EMPTY AND NON-EMPTY QUEUES SHARE A BUCKET",
                    f"Queue bucket 0 covers 0-{int(agent.q_bins[1])} cars, so 'empty' and "
                    f"'{int(agent.q_bins[1])} cars waiting' look identical to the agent.",
                    "Give 0 cars its own bucket, e.g. q_bins=(0, 0, 2, 5, 10, 18, 30)."))
    return out


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Diagnostic agent: audit a training run and suggest fixes.")
    parser.add_argument("--tag", default="long")
    parser.add_argument("--rates", type=float, nargs=2, default=[0.35, 0.20])
    parser.add_argument("--epsilon-end", type=float, default=0.05)
    args = parser.parse_args()

    logs, eval_rows = load_run(args.tag)
    config = load_config(args.tag)
    stats = {seed: behaviour_stats(np.load(os.path.join(OUT_DIR, f"q_table_{args.tag}_seed{seed}.npy")),
                                   tuple(args.rates), config)
             for seed in logs}

    findings = []
    findings += check_exploration(logs, args.epsilon_end)
    findings += check_learning(logs)
    findings += check_behaviour(stats)
    findings += check_seeds_and_baselines(eval_rows)
    findings += check_state_design(make_agent(config), TrafficSignalEnv())

    order = {"FAIL": 0, "WARN": 1, "INFO": 2, "OK": 3}
    findings.sort(key=lambda f: order[f[0]])

    lines = [f"=== Diagnostic report: '{args.tag}' ({len(logs)} seeds) ===", ""]
    for level, title, detail, suggestion in findings:
        lines.append(f"[{level}] {title}")
        lines.append(f"       {detail}")
        if suggestion:
            lines.append(f"       -> {suggestion}")
    counts = {lvl: sum(f[0] == lvl for f in findings) for lvl in order}
    lines += ["", f"Summary: {counts['FAIL']} fail, {counts['WARN']} warn, {counts['INFO']} info, {counts['OK']} ok"]

    report = "\n".join(lines)
    print(report)
    path = os.path.join(OUT_DIR, f"diagnosis_{args.tag}.txt")
    with open(path, "w") as f:
        f.write(report + "\n")
    print(f"\nSaved {path}")