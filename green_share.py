import argparse

import numpy as np

from traffic_env import TrafficSignalEnv
from agent import FixedTimeController, LongestQueueController, TabularQLearningAgent

TEST_SEEDS = list(range(1001, 1021))


def ns_green_share(controller, rates):
    """Fraction of green time (excluding yellow) given to North-South."""
    env = TrafficSignalEnv(arrival_rates=rates)
    shares = []
    for s in TEST_SEEDS:
        obs, _ = env.reset(seed=s, arrival_rates=rates)
        done, ns_green, any_green = False, 0, 0
        while not done:
            obs, _, term, trunc, info = env.step(controller.act(obs, greedy=True))
            done = term or trunc
            if info["clearance_timer"] == 0:
                any_green += 1
                ns_green += info["active_phase"] == 0
        shares.append(ns_green / any_green)
    return float(np.mean(shares))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="simple")
    parser.add_argument("--rates", type=float, nargs=2, default=[0.40, 0.05])
    args = parser.parse_args()
    rates = tuple(args.rates)

    print(f"Share of green time given to North-South, demand {rates}:")
    print(f"  Fixed-Time (10)       {ns_green_share(FixedTimeController(cycle_length=10), rates):.0%}")
    print(f"  Longest-Queue (m=2)   {ns_green_share(LongestQueueController(), rates):.0%}")
    for seed in [0, 1, 2]:
        agent = TabularQLearningAgent(seed=seed)
        agent.q_table = np.load(f"results/q_table_{args.tag}_seed{seed}.npy")
        print(f"  Q-learning (seed {seed})  {ns_green_share(agent, rates):.0%}")