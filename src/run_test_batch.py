from pathlib import Path

from main import start_hand


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "test_runs" / "rollouts"
FIRST_SEED = 1
SCENARIO_COUNT = 10


def run_test_batch():
    for seed in range(FIRST_SEED, FIRST_SEED + SCENARIO_COUNT):
        finished = start_hand(seed=seed, output_dir=OUTPUT_DIR)
        print(f"seed {seed}: winner {finished['winner']}")


if __name__ == "__main__":
    run_test_batch()
