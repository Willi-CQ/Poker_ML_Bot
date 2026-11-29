import json
from pathlib import Path


SUPPORTED_SCHEMA_VERSIONS = {1, 2}


def load_episodes(data_dir=None):
    if data_dir is None:
        data_dir = Path(__file__).resolve().parent.parent / "dataset"
    else:
        data_dir = Path(data_dir)

    for path in sorted(data_dir.rglob("rollout_*.jsonl")):
        with path.open("r", encoding="utf-8") as data_file:
            for line_number, line in enumerate(data_file, start=1):
                if not line.strip():
                    continue

                episode = json.loads(line)
                version = episode.get("schema_version")

                if version not in SUPPORTED_SCHEMA_VERSIONS:
                    raise ValueError(
                        f"{path}:{line_number}: "
                        "expected schema version 1 or 2, "
                        f"got {version}"
                    )

                yield episode


def iter_policy_steps(episodes):
    for episode in episodes:
        for decision in episode["decisions"]:
            information_state = decision["information_state"]

            yield {
                "seed": episode["seed"],
                "step": decision["step"],
                "features": information_state["features"],
                "legal_actions": information_state["legal_actions"],
                "history_length": information_state["history_length"],
                "action_kind": decision["action_kind"],
                "episode_return": episode["reward"],
            }
