from traffic_env import TrafficSignalEnv


def test_min_green():
    env = TrafficSignalEnv(seed=0)
    env.reset()
    # Spam SWITCH: the first min_green_steps attempts must be refused
    for _ in range(env.min_green_steps):
        _, _, _, _, info = env.step(TrafficSignalEnv.ACTION_SWITCH)
        assert not info["switched_this_step"], "Switched before min green!"
    # The very next attempt should go through
    _, _, _, _, info = env.step(TrafficSignalEnv.ACTION_SWITCH)
    assert info["switched_this_step"], "Switch refused after min green!"
    print("PASS: min green respected")


def test_empty_queues():
    env = TrafficSignalEnv(arrival_rates=(0, 0), seed=0)
    env.reset()
    env.queues[:] = 0  # reset() adds 0-3 random cars; remove them

    for _ in range(20):
        _, _, _, _, info = env.step(TrafficSignalEnv.ACTION_HOLD)
        assert info["queue_ns"] >= 0 and info["queue_ew"] >= 0, "A queue went negative!"

    assert info["total_cleared"] == 0, "Cleared cars that never existed!"
    print("PASS: empty queues handled")


def test_queue_cap():
    env = TrafficSignalEnv(arrival_rates=(5, 5), seed=0)
    env.reset()
    hit_cap = False

    for _ in range(100):
        _, _, _, _, info = env.step(TrafficSignalEnv.ACTION_HOLD)
        biggest = max(info["queue_ns"], info["queue_ew"])
        assert biggest <= env.max_queue, f"Queue {biggest} exceeded cap {env.max_queue}!"
        if biggest == env.max_queue:
            hit_cap = True

    assert hit_cap, "Queues never reached the cap, so the test proved nothing!"
    print("PASS: queue cap enforced")


def test_episode_length():
    env = TrafficSignalEnv(max_steps=50, seed=0)
    env.reset()
    steps = 0
    truncated = False

    while not truncated:
        _, _, terminated, truncated, _ = env.step(TrafficSignalEnv.ACTION_HOLD)
        steps += 1
        assert steps <= 50, "Episode ran past max_steps!"

    assert steps == 50, f"Episode ended after {steps} steps, expected 50"
    print("PASS: episode ends at max_steps")


if __name__ == "__main__":
    test_min_green()
    test_empty_queues()
    test_queue_cap()
    test_episode_length()
    print("All environment tests passed.")