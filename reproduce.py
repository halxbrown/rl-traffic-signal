"""
Rebuild every result in this project with one command.

    python reproduce.py            # full: retrain every experiment from scratch (~15-20 min)
    python reproduce.py --quick    # re-evaluate from the saved Q-tables only (~2 min)

All randomness is seeded, so a full run reproduces the committed numbers exactly.
"""
import argparse
import subprocess
import sys
import time

NEW_BINS = ["--q-bins", "0", "0", "2", "5", "10", "18", "--time-bins", "0", "2", "3", "6", "10", "15"]

# (tag, train_eval.py arguments) in the order the experiments were run
TRAINING_RUNS = [
    ("starter", ["--episodes", "300"]),
    ("long", ["--episodes", "1000"]),
    ("simple", ["--episodes", "1000", "--rates", "0.40", "0.05"]),
    ("exp1_pen2", ["--episodes", "1000", "--switch-penalty", "2"]),
    ("exp1_pen5", ["--episodes", "1000", "--switch-penalty", "5"]),
    ("exp2_bins", ["--episodes", "1000", *NEW_BINS]),
    ("exp2_bins_pen1", ["--episodes", "1000", *NEW_BINS, "--switch-penalty", "1"]),
    ("exp2_bins_pen2", ["--episodes", "1000", *NEW_BINS, "--switch-penalty", "2"]),
    ("exp3_mixed", ["--episodes", "2000", *NEW_BINS, "--switch-penalty", "1", "--random-rates", "0.15", "0.50"]),
]


def run(args, title):
    print(f"\n{'=' * 70}\n>>> {title}\n    python {' '.join(args)}\n{'=' * 70}", flush=True)
    start = time.time()
    result = subprocess.run([sys.executable, *args])
    if result.returncode != 0:
        sys.exit(f"\nFAILED: {title} (exit code {result.returncode})")
    print(f"--- done in {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="skip training; re-evaluate saved Q-tables")
    parser.add_argument("--no-gif", action="store_true", help="skip the two GIF animations")
    args = parser.parse_args()
    t0 = time.time()

    # Week 1: environment checks and baselines
    run(["test_env.py"], "Week 1: environment edge-case tests")
    run(["benchmark_baselines.py"], "Week 1: baseline benchmark")

    # Weeks 2-4: training runs (skipped in --quick mode)
    if not args.quick:
        for tag, extra in TRAINING_RUNS:
            run(["train_eval.py", *extra, "--tag", tag], f"Train + evaluate: {tag}")

    # Week 2: simplified-scenario sanity check
    run(["green_share.py"], "Week 2: green-time share on the simplified scenario")

    # Week 3: diagnostics and ablation comparison
    for tag, _ in TRAINING_RUNS:
        if tag == "simple":
            run(["diagnose.py", "--tag", tag, "--rates", "0.40", "0.05"], f"Diagnose: {tag}")
        else:
            run(["diagnose.py", "--tag", tag], f"Diagnose: {tag}")
    run(["compare_experiments.py"], "Week 3: ablation table and plots")

    # Week 4: model selection on validation seeds, then the final exam
    for tag in ("exp2_bins_pen1", "exp3_mixed"):
        run(["final_eval.py", "--tag", tag, "--split", "val"], f"Validation: {tag}")
    for tag in ("exp2_bins_pen1", "exp3_mixed"):
        run(["final_eval.py", "--tag", tag, "--split", "final"], f"Final exam: {tag}")

    # Week 4: replays
    gif = ["--no-gif"] if args.no_gif else []
    run(["replay.py", *gif], "Before vs After replay (final model)")
    run(["replay.py", "--episode", "5043", "--rates", "0.50", "0.25", "--compare", "longest-queue", *gif],
        "Failure-mode replay: heavy traffic vs Longest-Queue")

    print(f"\nAll steps finished in {(time.time() - t0) / 60:.1f} minutes. Results are in results/")