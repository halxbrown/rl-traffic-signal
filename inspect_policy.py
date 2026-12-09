import argparse

import numpy as np

from traffic_env import TrafficSignalEnv
from agent import TabularQLearningAgent

TEST_SEEDS = list(range(1001, 1021))
RATES = (0.35, 0.20)


def load_agent(tag, seed):
    agent = TabularQLearningAgent(seed=seed)
    agent.q_table = np.load(f"results/q_table_{tag}_seed{seed}.npy")
    return agent


def wasted_green(info):
    """Green is on an EMPTY approach while 3+ cars wait on red."""
    if info["clearance_timer"] > 0:
        return False
    green_q = info["queue_ns"] if info["active_phase"] == 0 else info["queue_ew"]
    red_q = info["queue_ew"] if info["active_phase"] == 0 else info["queue_ns"]
    return green_q == 0 and red_q >= 3


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="starter")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--show-episode", type=int, default=1001)
    args = parser.parse_args()

    agent = load_agent(args.tag, args.seed)
    env = TrafficSignalEnv(arrival_rates=RATES)

    # 1. How much of the Q-table did training ever touch?
    touched = int(np.count_nonzero(agent.q_table))
    print(f"Q-table entries ever updated: {touched} / {agent.q_table.size} "
          f"({100 * touched / agent.q_table.size:.0f}%)")

    # 2. Greedy behaviour across all test seeds
    longest, wasted = [], []
    for s in TEST_SEEDS:
        obs, _ = env.reset(seed=s, arrival_rates=RATES)
        done, max_green, n_wasted = False, 0, 0
        while not done:
            obs, _, term, trunc, info = env.step(agent.act(obs, greedy=True))
            done = term or trunc
            max_green = max(max_green, info["time_in_phase"])
            n_wasted += wasted_green(info)
        longest.append(max_green)
        wasted.append(n_wasted)
    print(f"Longest single green per test episode: mean {np.mean(longest):.1f} steps, max {max(longest)}")
    print(f"Wasted-green steps per episode (green on empty side, 3+ cars waiting on red): {np.mean(wasted):.1f} / 200")

    # 3. Step trace of the worst stretch in one episode
    print(f"\nTrace of test episode {args.show_episode} (only wasted-green steps shown):")
    print(" step | state bucket        | Q[HOLD]  Q[SWITCH] | action | NS  EW | green | dur")
    obs, _ = env.reset(seed=args.show_episode, arrival_rates=RATES)
    done, shown = False, 0
    while not done and shown < 15:
        state = agent.discretize(obs)
        q = agent.q_table[state]
        action = agent.act(obs, greedy=True)
        obs, _, term, trunc, info = env.step(action)
        done = term or trunc
        if wasted_green(info):
            shown += 1
            print(f" {info['step']:4d} | {str(state):19s} | {q[0]:7.1f}  {q[1]:7.1f}   | "
                  f"{'SWITCH' if action else 'HOLD  '} | {info['queue_ns']:2d}  {info['queue_ew']:2d} | "
                  f"{'NS' if info['active_phase'] == 0 else 'EW'}    | {info['time_in_phase']:3d}")