"""
Live 3D demo backend: runs the traffic simulation on request and returns every step
so the browser can animate it. Uses the project's own environment, agents and the
saved final Q-tables; nothing here retrains or changes any result.

Run locally from the repo root:   uvicorn demo.app:app --reload --port 8080
"""
import sys
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # so we can import traffic_env.py and agent.py from the repo root

from traffic_env import TrafficSignalEnv  # noqa: E402
from agent import (  # noqa: E402
    FixedTimeController,
    LongestQueueController,
    RandomController,
    TabularQLearningAgent,
    load_trained_agent,
)

FINAL_TAG = "exp3_mixed"
RESULTS = ROOT / "results"

app = FastAPI(title="RL Traffic Signal Demo")


def make_controller(name, agent_seed):
    if name == "agent":
        return "Trained agent", load_trained_agent(FINAL_TAG, agent_seed, out_dir=str(RESULTS))
    if name == "longest-queue":
        return "Longest-Queue", LongestQueueController(min_green_steps=3, margin=2)
    if name == "fixed-time":
        return "Fixed-Time", FixedTimeController(cycle_length=10)
    if name == "untrained":
        return "Untrained agent", TabularQLearningAgent(seed=agent_seed)
    if name == "random":
        return "Random", RandomController(seed=0)
    raise HTTPException(status_code=400, detail=f"unknown controller '{name}'")


def simulate(controller, seed, rates):
    """Play one greedy episode and record what the 3D scene needs at every step."""
    env = TrafficSignalEnv(arrival_rates=rates)
    obs, _ = env.reset(seed=seed, arrival_rates=rates)
    start = {"q_ns": int(env.queues[0]), "q_ew": int(env.queues[1]), "phase": int(env.active_phase)}
    frames, total_reward, done = [], 0.0, False
    while not done:
        action = controller.act(obs, greedy=True)
        obs, reward, term, trunc, info = env.step(action)
        done = term or trunc
        total_reward += reward
        frames.append({
            "step": info["step"],
            "action": int(action),
            "q_ns": info["queue_ns"],
            "q_ew": info["queue_ew"],
            "phase": info["active_phase"],
            "clearing": info["clearance_timer"] > 0,
            "arrivals": info["arrivals"],
            "cleared": info["cleared_this_step"],
            "switched": info["switched_this_step"],
            "total_cleared": info["total_cleared"],
            "total_switches": info["total_switches"],
            "reward": round(float(reward), 2),
        })
    totals = [f["q_ns"] + f["q_ew"] for f in frames]
    summary = {
        "return": round(total_reward, 1),
        "avg_queue": round(float(np.mean(totals)), 2),
        "max_queue": int(max(totals)),
        "cleared": frames[-1]["total_cleared"],
        "switches": frames[-1]["total_switches"],
    }
    return {"start": start, "frames": frames, "summary": summary}


@app.get("/api/health")
def health():
    return {"status": "ok", "model": FINAL_TAG}


@app.get("/api/simulate")
def simulate_endpoint(
    ns: float = Query(0.35, ge=0.05, le=0.60, description="North-South arrival rate (cars/step)"),
    ew: float = Query(0.20, ge=0.05, le=0.60, description="East-West arrival rate (cars/step)"),
    seed: int = Query(1001, ge=0, le=1_000_000, description="traffic seed"),
    compare: str = Query("longest-queue", description="left side: longest-queue, fixed-time, untrained, random"),
    agent_seed: int = Query(1, ge=0, le=2, description="which of the 3 trained runs to use"),
):
    rates = (ns, ew)
    left_name, left = make_controller(compare, agent_seed)
    right_name, right = make_controller("agent", agent_seed)
    return {
        "rates": rates,
        "seed": seed,
        "left": {"name": left_name, **simulate(left, seed, rates)},
        "right": {"name": right_name, **simulate(right, seed, rates)},
    }


# Everything else is the 3D page itself
app.mount("/", StaticFiles(directory=str(Path(__file__).parent / "static"), html=True), name="static")