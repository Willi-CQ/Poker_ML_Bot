"""Train and assess a separate postflop head on sequential Slumbot blocks."""

import argparse
from collections import Counter
import hashlib
import json
from math import sqrt
from pathlib import Path
from statistics import mean, stdev
import sys

import torch
from torch.nn import functional as F

from evaluate_policy import load_policy
from decisions import ACTIONS
from evaluate_postflop import fixed_summary, score_fixed, slumbot_summary
from evaluate_slumbot import SlumbotClient, play, summarize, write_json
from export_slumbot_labels import export_ledgers
from slumbot import BIG_BLIND, POSITIONS, STARTING_STACK, information_state, parse_action
from slumbot_postflop_policy import (
    PilotPolicy, PostflopHead, postflop_features, postflop_probabilities,
)


def read_hands(ledger, count, first_number, first_seed):
    if not ledger.exists():
        return []
    with ledger.open(encoding="utf-8") as stream:
        hands = [json.loads(line) for line in stream]
    if len(hands) > count:
        raise ValueError(f"Too many hands in {ledger}")
    for index, hand in enumerate(hands):
        if (hand["hand"], hand["policy_seed"]) != (first_number + index, first_seed + index):
            raise ValueError(f"Unexpected hand order in {ledger}")
    return hands


def test_variant(index):
    # Slumbot alternates seats. ABBA gives each policy both seats per group.
    return "continued" if index % 4 in (0, 3) else "starting"


def collect(client, policy, directory, count, first_number, first_seed, starting_policy=None):
    directory.mkdir(parents=True, exist_ok=True)
    ledger = directory / "hands.jsonl"
    hands = read_hands(ledger, count, first_number, first_seed)
    if starting_policy is not None:
        for index, result in enumerate(hands):
            if result.get("policy_variant") != test_variant(index):
                raise ValueError(f"Unexpected test policy in {ledger}, hand {index + 1}")
    with ledger.open("a", encoding="utf-8") as stream:
        for index in range(len(hands), count):
            variant = test_variant(index) if starting_policy is not None else None
            active_policy = starting_policy if variant == "starting" else policy
            result = play(client, active_policy, first_number + index, first_seed + index)
            if variant is not None:
                result["policy_variant"] = variant
            stream.write(json.dumps(result) + "\n")
            stream.flush()
            hands.append(result)
            if (index + 1) % 25 == 0:
                print(f"{directory.name}: {index + 1}/{count} hands", file=sys.stderr, flush=True)
    return hands


def training_batch(policy, hands):
    observations, priors, actions, behavior, returns = [], [], [], [], []
    with torch.no_grad():
        for hand in hands:
            seat = POSITIONS.index(hand["position"])
            for frame, decision in zip(hand["server_frames"][:-1], hand["decisions"], strict=True):
                if decision["information_state"]["street"] == "preflop":
                    continue
                info = information_state(parse_action(frame["action"]), seat, frame["hole_cards"], frame["board"])
                observations.append(postflop_features(info))
                priors.append(policy.base_logits(info))
                actions.append(ACTIONS.index(decision["action_kind"]))
                behavior.append(decision["selected_action_probability"])
                invested = STARTING_STACK - decision["stacks_chips"][seat]
                returns.append((hand["winnings_chips"] + invested) / STARTING_STACK)
    return (
        torch.tensor(observations), torch.stack(priors), torch.tensor(actions).unsqueeze(-1),
        torch.tensor(behavior), torch.tensor(returns),
    )


def update_head(policy, optimizer, hands, seed):
    inputs, priors, actions, behavior, returns = training_batch(policy, hands)
    with torch.no_grad():
        adjustment, baseline = policy.head(inputs)
        old = postflop_probabilities(priors, adjustment, policy.exploration).gather(-1, actions).squeeze(-1)
        torch.testing.assert_close(old, behavior, atol=2e-6, rtol=2e-6)
        advantage = returns - baseline
        advantage = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-6)

    order = torch.Generator().manual_seed(seed)
    for _ in range(4):
        for batch in torch.randperm(len(inputs), generator=order).split(128):
            adjustment, value = policy.head(inputs[batch])
            probabilities = postflop_probabilities(priors[batch], adjustment, policy.exploration)
            selected = probabilities.gather(-1, actions[batch]).squeeze(-1)
            ratio = selected / behavior[batch]
            clipped = ratio.clamp(0.8, 1.2)
            actor_loss = -torch.minimum(ratio * advantage[batch], clipped * advantage[batch]).mean()
            entropy = -(probabilities * probabilities.clamp_min(1e-8).log()).sum(-1).mean()
            loss = actor_loss + 0.5 * F.mse_loss(value, returns[batch]) - 0.01 * entropy
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.head.parameters(), 1.0)
            optimizer.step()
    return len(inputs)


def block_report(hands):
    return {"results": summarize(hands), "postflop": slumbot_summary(hands)}


def compare_test(hands):
    # Keep both seats and both policies together when estimating sampling variation.
    differences = []
    for index in range(0, len(hands), 4):
        a, b, c, d = hands[index:index + 4]
        continued = a["winnings_chips"] + d["winnings_chips"]
        starting = b["winnings_chips"] + c["winnings_chips"]
        difference = (continued - starting) / 2
        differences.append(difference * 100 / BIG_BLIND)
    delta = mean(differences)
    margin = 1.96 * stdev(differences) / sqrt(len(differences))
    return {
        "four_hand_groups": len(differences),
        "continued_minus_starting_bb_per_100": delta,
        "approx_ci95_bb_per_100": [delta - margin, delta + margin],
    }


def measure_fixed(fixture, policy):
    rows, probe = score_fixed(fixture, policy)
    by_id = {row["id"]: row for row in rows}
    result = fixed_summary(rows)
    result["mean_expected_regret_bb"] = mean(row["expected_regret_bb"] for row in rows)
    result["history_probe_call_probabilities"] = {
        case: by_id[case]["probabilities"]["call"] for case in probe["cases"]
        if "call" in by_id[case]["probabilities"]
    }
    return result, rows, probe


def read_checkpoint(path, base_sha256):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    if saved["base_sha256"] != base_sha256:
        raise ValueError(f"Saved head disagrees with the base checkpoint in {path}")
    return saved


def train_block(client, policy, optimizer, directory, count, first_number, first_seed, base_sha256,
                fixture, reference_policy):
    checkpoint = directory / "head.pt"
    ledger = directory / "hands.jsonl"
    if checkpoint.exists():
        saved = read_checkpoint(checkpoint, base_sha256)
        if saved["ledger_sha256"] != hashlib.sha256(ledger.read_bytes()).hexdigest():
            raise ValueError(f"Saved head disagrees with the ledger in {directory}")
        policy.head.load_state_dict(saved["postflop_state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        return saved["report"]

    hands = collect(client, policy, directory, count, first_number, first_seed)
    report = {
        **block_report(hands),
        "trained_postflop_decisions": update_head(policy, optimizer, hands, first_seed),
    }
    report["fixed_benchmark"], _, _ = measure_fixed(fixture, reference_policy)
    staging = checkpoint.with_suffix(".tmp")
    torch.save({
        "base_sha256": base_sha256,
        "ledger_sha256": hashlib.sha256(ledger.read_bytes()).hexdigest(),
        "postflop_state_dict": policy.head.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "report": report,
    }, staging)
    staging.replace(checkpoint)
    print(
        f"{directory.name} trained on {report['trained_postflop_decisions']} postflop decisions, "
        f"{report['results']['bb_per_100']:.1f} bb/100 during exploration, "
        f"{report['fixed_benchmark']['mean_expected_regret_bb']:.2f} BB fixed-case regret",
        file=sys.stderr, flush=True,
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--block-hands", type=int, default=200)
    parser.add_argument("--test-hands", type=int, default=200)
    parser.add_argument("--policy-seed", type=int, default=1800000)
    parser.add_argument("--exploration", type=float, default=0.1)
    parser.add_argument("--request-interval", type=float, default=0.20)
    parser.add_argument("--initial-head", type=Path, help="Continue a saved head and test both versions live")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.blocks, args.block_hands, args.test_hands) < 1 or not 0 < args.exploration < 1:
        parser.error("expect positive block and hand counts and exploration between zero and one")
    if args.initial_head and (args.test_hands < 4 or args.test_hands % 2):
        parser.error("continuations require an even test hand count per policy, at least four")
    total_test_hands = args.test_hands * (2 if args.initial_head else 1)
    if (
        not 0.05 <= args.request_interval < float("inf")
        or not 0 <= args.policy_seed < 2**64 - args.blocks * args.block_hands - total_test_hands
    ):
        parser.error("expect a finite positive request interval and valid policy seeds")

    torch.set_num_threads(1)
    torch.manual_seed(args.policy_seed)
    base, details = load_policy(args.checkpoint)
    head = PostflopHead()
    optimizer = torch.optim.Adam(head.parameters(), lr=0.003)
    starting_policy = None
    fixture = json.loads(args.fixture.read_text(encoding="utf-8"))
    manifest = {
        "base": details,
        "fixture_sha256": hashlib.sha256(args.fixture.read_bytes()).hexdigest(),
        "training_blocks": args.blocks,
        "hands_per_block": args.block_hands,
        "test_hands": args.test_hands,
        "request_interval_seconds": args.request_interval,
        "training_exploration": args.exploration,
        "policy_seed_start": args.policy_seed,
        "opponent": "slumbot",
        "stack_bb": 200,
        "optimizer": {"name": "Adam", "learning_rate": 0.003, "epochs_per_block": 4, "batch_size": 128},
    }
    if args.initial_head:
        saved = read_checkpoint(args.initial_head, details["sha256"])
        head.load_state_dict(saved["postflop_state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        starting_head = PostflopHead()
        starting_head.load_state_dict(saved["postflop_state_dict"])
        starting_head.eval()
        starting_policy = PilotPolicy(base, starting_head, exploration=0.0)
        manifest["initial_head"] = {
            "path": str(args.initial_head),
            "sha256": hashlib.sha256(args.initial_head.read_bytes()).hexdigest(),
        }
        manifest["test_assignment"] = "ABBA with continued policy A, starting policy B"
    manifest_path = args.output / "manifest.json"
    if args.resume:
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Resume requires the original pilot configuration")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(manifest_path, manifest, "x")
    summary_path = args.output / "summary.json"
    if summary_path.exists():
        parser.error(f"pilot already complete: {summary_path}")
    policy = PilotPolicy(base, head, exploration=0.0)
    reference_policy = PilotPolicy(base, head, exploration=0.0)
    initial_score, _, _ = measure_fixed(fixture, reference_policy)
    client = SlumbotClient(args.request_interval)
    train_dirs = [args.output / f"train-{number:02d}" for number in range(1, args.blocks + 1)]
    blocks = []
    try:
        policy.exploration = args.exploration
        for index, directory in enumerate(train_dirs):
            offset = index * args.block_hands
            blocks.append(train_block(
                client, policy, optimizer, directory, args.block_hands,
                offset + 1, args.policy_seed + offset, details["sha256"], fixture, reference_policy,
            ))
        policy.exploration = 0
        head.eval()
        tested = collect(
            client, policy, args.output / "test", total_test_hands,
            1, args.policy_seed + args.blocks * args.block_hands, starting_policy,
        )
    finally:
        client.close()

    final_score, final_rows, probe = measure_fixed(fixture, policy)
    labels_path = args.output / "training-call-fold-labels.jsonl"
    if labels_path.exists():
        labels = [json.loads(line) for line in labels_path.read_text(encoding="utf-8").splitlines()]
        label_report = {
            "hands": args.blocks * args.block_hands,
            "labeled_hands": len({(row["source"], row["hand"]) for row in labels}),
            "labels": len(labels),
            "by_target": Counter(row["target"]["best_of_call_or_fold"] for row in labels),
        }
    else:
        label_report = export_ledgers([directory / "hands.jsonl" for directory in train_dirs], labels_path)

    report = {
        **manifest,
        "training": blocks,
        "fixed_status": {
            "before_training": initial_score,
            "after_training": final_score,
            "history_probe": probe,
            "cases_after_training": final_rows,
        },
        "holdout": block_report([hand for hand in tested if hand.get("policy_variant") != "starting"]),
        "offline_labels": label_report,
    }
    if starting_policy is not None:
        report["starting_head_holdout"] = block_report([hand for hand in tested if hand["policy_variant"] == "starting"])
        report["holdout_comparison"] = compare_test(tested)
    write_json(summary_path, report, "x")
    print(json.dumps({
        "holdout": report["holdout"]["results"],
        "holdout_comparison": report.get("holdout_comparison"),
        "offline_labels": label_report,
    }, indent=2))


if __name__ == "__main__":
    main()
