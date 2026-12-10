import json
import os

import numpy as np
from traffic_env import TrafficSignalEnv


# ---------------------------------------------------------------
# Baseline controllers (no learning)
# Every controller exposes act(obs, greedy=True) so evaluation code
# can treat baselines and the RL agent identically.
# ---------------------------------------------------------------

class RandomController:
    """Picks HOLD or SWITCH at random. The 'no intelligence' floor."""

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def act(self, obs, greedy=True):
        return int(self.rng.integers(0, 2))


class FixedTimeController:
    """Switches phases every `cycle_length` steps, ignoring traffic."""

    def __init__(self, cycle_length=10):
        self.cycle_length = int(cycle_length)

    def act(self, obs, greedy=True):
        # obs: [queue_ns, queue_ew, active_phase, time_in_phase, clearance_timer]
        time_in_phase = int(obs[3])
        clearance_timer = int(obs[4])
        if clearance_timer > 0:
            return TrafficSignalEnv.ACTION_HOLD
        if time_in_phase >= self.cycle_length:
            return TrafficSignalEnv.ACTION_SWITCH
        return TrafficSignalEnv.ACTION_HOLD


class LongestQueueController:
    """Switches when the waiting approach has at least `margin` more cars."""

    def __init__(self, min_green_steps=3, margin=2):
        self.min_green_steps = int(min_green_steps)
        self.margin = int(margin)

    def act(self, obs, greedy=True):
        q_ns, q_ew = int(obs[0]), int(obs[1])
        active_phase = int(obs[2])
        time_in_phase = int(obs[3])
        clearance_timer = int(obs[4])

        if clearance_timer > 0 or time_in_phase < self.min_green_steps:
            return TrafficSignalEnv.ACTION_HOLD

        active_q = q_ns if active_phase == TrafficSignalEnv.PHASE_NS else q_ew
        opposing_q = q_ew if active_phase == TrafficSignalEnv.PHASE_NS else q_ns

        if opposing_q - active_q >= self.margin:
            return TrafficSignalEnv.ACTION_SWITCH
        return TrafficSignalEnv.ACTION_HOLD


# ---------------------------------------------------------------
# Learning agent
# ---------------------------------------------------------------

class TabularQLearningAgent:
    """
    Tabular Q-Learning agent with state discretization and epsilon-greedy exploration.
    """

    def __init__(
        self,
        action_dim=2,
        q_bins=(0, 2, 5, 10, 18, 30),      # Queue bucket edges
        time_bins=(0, 3, 6, 10, 15, 200),  # Elapsed phase duration edges
        lr=0.1,
        gamma=0.95,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.995,
        seed=42,
    ):
        self.action_dim = int(action_dim)
        self.q_bins = np.array(q_bins, dtype=np.float32)
        self.time_bins = np.array(time_bins, dtype=np.float32)
        self.lr = float(lr)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon_start)
        self.epsilon_end = float(epsilon_end)
        self.epsilon_decay = float(epsilon_decay)
        self.rng = np.random.default_rng(seed)

        # Dimensions: [q_ns_bucket, q_ew_bucket, active_phase, time_bucket, clearance_flag, action]
        n_q = len(self.q_bins)
        n_t = len(self.time_bins)
        self.q_table = np.zeros(
            (n_q, n_q, 2, n_t, 2, self.action_dim),
            dtype=np.float32,
        )

    def discretize(self, obs):
        # obs: [queue_ns, queue_ew, active_phase, time_in_phase, clearance_timer]
        q_ns_idx = int(np.digitize(obs[0], self.q_bins[1:], right=True))
        q_ew_idx = int(np.digitize(obs[1], self.q_bins[1:], right=True))
        phase_idx = int(np.clip(obs[2], 0, 1))
        t_idx = int(np.digitize(obs[3], self.time_bins[1:], right=True))
        clr_idx = 1 if obs[4] > 0 else 0
        return (q_ns_idx, q_ew_idx, phase_idx, t_idx, clr_idx)

    def act(self, obs, greedy=False):
        if (not greedy) and (self.rng.random() < self.epsilon):
            return int(self.rng.integers(0, self.action_dim))
        state = self.discretize(obs)
        q_values = self.q_table[state]
        # Break ties randomly to avoid directional bias
        max_val = np.max(q_values)
        best_actions = np.flatnonzero(np.isclose(q_values, max_val))
        return int(self.rng.choice(best_actions))

    def update(self, obs, action, reward, next_obs, done):
        s = self.discretize(obs)
        s_next = self.discretize(next_obs)
        a = int(action)

        current_q = self.q_table[s + (a,)]
        if done:
            target = float(reward)
        else:
            target = float(reward) + self.gamma * float(np.max(self.q_table[s_next]))

        td_error = target - current_q
        self.q_table[s + (a,)] = current_q + self.lr * td_error
        return float(td_error)

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)


def load_trained_agent(tag, seed, out_dir="results"):
    """Rebuild a trained agent from its saved Q-table and the bucket edges in config_<tag>.json."""
    kwargs = {}
    cfg_path = os.path.join(out_dir, f"config_{tag}.json")
    if os.path.exists(cfg_path):  # runs from before config files existed used the default buckets
        with open(cfg_path) as f:
            cfg = json.load(f)
        kwargs = {"q_bins": tuple(cfg["q_bins"]), "time_bins": tuple(cfg["time_bins"])}
    agent = TabularQLearningAgent(seed=seed, **kwargs)
    agent.q_table = np.load(os.path.join(out_dir, f"q_table_{tag}_seed{seed}.npy"))
    return agent


# ---------------------------------------------------------------
# Run one episode with a FIXED seed so every controller faces
# the exact same traffic.
# ---------------------------------------------------------------

def run_episode(env, controller, seed, arrival_rates=None, greedy=True):
    obs, info = env.reset(seed=seed, arrival_rates=arrival_rates)
    total_reward = 0.0
    queues = []
    done = False

    while not done:
        action = controller.act(obs, greedy=greedy)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        queues.append(info["total_queue"])
        done = terminated or truncated

    return {
        "total_reward": total_reward,
        "avg_queue": float(np.mean(queues)),
        "max_queue": int(np.max(queues)),
        "total_cleared": info["total_cleared"],
        "total_switches": info["total_switches"],
    }


if __name__ == "__main__":
    env = TrafficSignalEnv(arrival_rates=(0.35, 0.20))
    for name, ctrl in [
        ("Random", RandomController(seed=0)),
        ("FixedTime(10)", FixedTimeController(cycle_length=10)),
        ("LongestQueue(margin=2)", LongestQueueController(min_green_steps=3, margin=2)),
    ]:
        res = run_episode(env, ctrl, seed=1001)
        print(
            f"{name:24s} | Return: {res['total_reward']:8.2f} | "
            f"AvgQueue: {res['avg_queue']:5.2f} | Cleared: {res['total_cleared']:3d} | "
            f"Switches: {res['total_switches']:2d}"
        )