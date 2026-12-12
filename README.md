# Reinforcement Learning for Traffic Signal Queue Control

A tabular Q-learning agent that controls a two-phase traffic signal at a single intersection, built step by step over four weeks. It is compared against Fixed-Time and Longest-Queue baselines, and an automated diagnostic agent (`diagnose.py`) audits each training run and suggests the next experiment.

**Live 3D demo:** https://traffic-rl-demo-1002974632366.us-east1.run.app (watch the trained agent and a baseline control the same random traffic side by side; served from Google Cloud Run, source in `demo/`).

## Headline result

Final model: `exp3_mixed` (refined state buckets, switch penalty 1, trained on randomized traffic). Scores come from 50 fresh traffic seeds (5001-5050) that were never used for training or model selection. Lower is better.

| Average total queue | Fixed-Time | Longest-Queue | Q-learning (final) | Agent beats LQ in |
|---|---|---|---|---|
| Moderate (0.35, 0.20) | 3.40 | 1.84 | **1.76** | 66% of episodes |
| Heavy asymmetric (0.50, 0.25) | 10.19 | **3.77** | 4.32 | 52% of episodes |
| Reversed (0.20, 0.35) | 3.37 | **1.85** | 1.87 | 45% of episodes |

The agent beats Longest-Queue on moderate traffic and ties it when the busy direction is reversed. Under heavy traffic it wins slightly more than half of the episodes but occasionally falls into a congestion spiral it cannot escape, so its average is worse. See `results/replay_exp3_mixed_seed1_ep5043_vs_lq.gif`.

## Setup

```
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows PowerShell (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Developed with Python 3.15. The only dependencies are numpy, matplotlib and pillow.

## Reproduce everything

```
python reproduce.py            # retrain every experiment from scratch, then evaluate (~15-20 min)
python reproduce.py --quick    # skip training, re-evaluate the saved Q-tables (~1-2 min)
```

All randomness is seeded, so a full run regenerates the committed CSV results exactly.

## Files

| File | Purpose |
|---|---|
| `traffic_env.py` | Intersection environment: Poisson arrivals, min-green, yellow clearance, queue cap, `reset/step/render` |
| `test_env.py` | Edge-case tests: min green, empty queues, queue cap, episode length |
| `agent.py` | Random, Fixed-Time and Longest-Queue baselines; tabular Q-learning agent; `run_episode`; `load_trained_agent` |
| `benchmark_baselines.py` | Baseline benchmark over 20 test seeds at two demand levels (Week 1) |
| `train_eval.py` | Multi-seed training (3 seeds), CSV logging, evaluation on held-out seeds, learning curves |
| `green_share.py` | Sanity check: share of green time given to the busy direction |
| `inspect_policy.py` | Greedy-policy inspection: Q-table coverage, longest green, wasted-green trace |
| `diagnose.py` | Diagnostic agent: flags thrashing, starvation, wasted green, untrained decisions, seed variance, unfinished exploration, state-design issues; suggests fixes |
| `compare_experiments.py` | Ablation table and plots across all experiments |
| `final_eval.py` | Validation (`--split val`) and final out-of-sample evaluation (`--split final`) at three demand levels |
| `replay.py` | Before vs After (or agent vs Longest-Queue) step traces and GIF animation |
| `reproduce.py` | Runs the whole pipeline with one command |
| `demo/` | Live 3D demo: FastAPI backend (`app.py`) that simulates episodes on request, and a Three.js page (`static/index.html`) |
| `Dockerfile`, `.gcloudignore` | Container and upload rules for deploying the demo to Cloud Run |
## Experiments

| Run | What changed | Result (validation seeds, moderate traffic) |
|---|---|---|
| `starter` | Starter agent, 300 episodes | Loses to Random on 2 of 3 seeds: exploration never finished (epsilon 0.22) |
| `long` | 1000 episodes | Beats Random and Fixed-Time; 25% behind Longest-Queue; thrashing |
| `exp1_pen2`, `exp1_pen5` | Switch penalty 2 / 5 | Worse. Coarse time buckets hide when a switch will actually happen, so the penalty cannot be learned |
| `exp2_bins` | Zero cars and "can switch now" get their own buckets; dead buckets removed | Gap to Longest-Queue falls to 11%; wasted-green warnings disappear |
| `exp2_bins_pen1` | New buckets + switch penalty 1 | Matches Longest-Queue on moderate traffic, but fails when the busy direction is reversed |
| `exp3_mixed` | Train on random arrival rates in [0.15, 0.50] for 2000 episodes | Best on all three demand patterns; selected as the final model |

## Key figures (in `results/`)

- `baseline_benchmark.png`: Week 1 baseline comparison
- `learning_curve_<tag>.png`: per-run learning curves (mean +/- std over 3 seeds)
- `ablation_comparison.png`, `ablation_learning_curves.png`: Week 3 ablations
- `final_comparison_exp3_mixed_final.png`: final out-of-sample evaluation
- `replay_exp3_mixed_seed1_ep1001.gif`: Before vs After training
- `replay_exp3_mixed_seed1_ep5043_vs_lq.gif`: remaining failure mode under heavy traffic
- `diagnosis_<tag>.txt`: diagnostic report for every run