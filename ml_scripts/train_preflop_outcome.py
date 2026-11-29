"""Fit a preflop all-in outcome head from completed, archived calls."""

import argparse
from collections import Counter
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys

import torch
from torch.nn.functional import binary_cross_entropy_with_logits


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from decisions import FEATURE_COUNT, InformationState
from game import STARTING_STACK
from preflop_all_in import AllInOutcomeHead, history_key, is_all_in_decision, outcome_features


def observed_call(episode):
    actions = episode["action_history"]
    if len(actions) < 2:
        return None
    last = actions[-1]
    if (last["street"], last["action_kind"], last["bet_to"]) != ("preflop", "call", STARTING_STACK):
        return None

    for decision in episode["decisions"]:
        state = decision["information_state"]
        if decision["action_kind"] != "call" or state["history_length"] != len(actions) - 1:
            continue
        information = InformationState(
            features=tuple(state["features"]),
            legal_actions=tuple(state["legal_actions"]),
            action_history=tuple(actions[:-1]),
            history_length=state["history_length"],
            street=last["street"],
            position=last["position"],
            starting_hand=state.get("starting_hand", ""),
            starting_hand_bucket=state.get("starting_hand_bucket", ""),
        )
        if len(information.features) != FEATURE_COUNT:
            raise ValueError(f"Unsupported feature count for archived deal {episode['seed']}")
        if is_all_in_decision(information):
            # A full heads-up all-in pays out the whole pot, half for a split, or zero.
            reward = episode["reward"]
            if reward not in (-1, 0, 1):
                raise ValueError(f"Invalid full-stack outcome for archived deal {episode['seed']}")
            return information, (1 + reward) / 2
    return None


def load_examples(rollout_dir):
    examples = {}
    files = {}
    duplicates = 0
    for path in sorted(rollout_dir.rglob("rollout_run_seed_*.jsonl")):
        count = 0
        with path.open(encoding="utf-8") as source:
            for line in source:
                episode = json.loads(line)
                result = observed_call(episode)
                if result is None:
                    continue
                count += 1
                information, payout = result
                key = (episode.get("opponent", "random"), episode["seed"], history_key(information))
                if key in examples:
                    previous, previous_payout = examples[key]
                    if previous.features != information.features or previous_payout != payout:
                        raise ValueError(f"Conflicting archived calls for {key}")
                    duplicates += 1
                    continue
                examples[key] = result
        files[path.relative_to(rollout_dir).as_posix()] = count
    if not examples:
        raise ValueError(f"No usable preflop calls found under {rollout_dir}")
    return list(examples.values()), files, duplicates


def fit(examples, seed, epochs):
    torch.manual_seed(seed)
    history_counts = Counter(history_key(information) for information, _ in examples)
    inputs = torch.tensor([outcome_features(information) for information, _ in examples])
    payouts = torch.tensor([payout for _, payout in examples])
    head = AllInOutcomeHead(dict(history_counts))
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.005)
    random_order = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for batch in torch.randperm(len(examples), generator=random_order).split(128):
            loss = binary_cross_entropy_with_logits(head(inputs[batch]), payouts[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return head


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rollout-dir", type=Path, default=PROJECT_ROOT / "dataset" / "training_rollouts")
    parser.add_argument("--seed", type=int, default=1500000, help="initialization and batch order")
    parser.add_argument("--epochs", type=int, default=24)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.output.exists():
        parser.error(f"checkpoint already exists: {args.output}")

    torch.set_num_threads(1)
    base_bytes = args.base.read_bytes()
    base = torch.load(BytesIO(base_bytes), map_location="cpu", weights_only=True)
    if "all_in_outcome" in base:
        parser.error("use a frozen base checkpoint without an outcome head")
    checkpoint = dict(base) if "policy_state_dict" in base else {"policy_state_dict": base}
    examples, files, duplicates = load_examples(args.rollout_dir)
    head = fit(examples, args.seed, args.epochs)
    payout_counts = Counter(payout for _, payout in examples)
    training = {
        "base_sha256": hashlib.sha256(base_bytes).hexdigest(),
        "seed": args.seed,
        "epochs": args.epochs,
        "calls": len(examples),
        "duplicates": duplicates,
        "wins": payout_counts[1],
        "losses": payout_counts[0],
        "splits": payout_counts[0.5],
        "calls_by_rollout": files,
    }
    checkpoint["all_in_outcome"] = {
        "state_dict": head.state_dict(),
        "history_counts": head.history_counts,
        "training": training,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as destination:
        torch.save(checkpoint, destination)
    print(json.dumps(training, indent=2))


if __name__ == "__main__":
    main()
