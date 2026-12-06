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