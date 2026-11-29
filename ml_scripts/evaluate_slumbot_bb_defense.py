"""Live ABBA ablation of the first big-blind decision against a 2 BB open."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import torch

from evaluate_policy import PROJECT_ROOT
from agent import PolicyAgent
from decisions import ACTIONS, starting_hand_details
from evaluate_slumbot import SlumbotClient, chip_stats, write_json
from slumbot import BIG_BLIND, decode_card
from slumbot_postflop_policy import load_slumbot_policy
from train_slumbot_pilot import collect, compare_test
from train_slumbot_targeted import load_targeted_policy, sha


EVAL = PROJECT_ROOT / "evaluations"
PILOT = "slumbot-pilot-1800000"
CONTINUATION = "slumbot-continuation-1900000"
PHASE_B = "slumbot-phase-b-2000000"
TARGETED = "slumbot-targeted-2300000"
BASE = PROJECT_ROOT / "models/gongsta_cfr/preflop-outcome/policy_seed_1500000.pt"


def training_ledgers():
    return [EVAL / run / f"train-{i:02d}/hands.jsonl"
            for run, n in ((PILOT, 5), (CONTINUATION, 5), (TARGETED, 6)) for i in range(1, n + 1)]


def smoothed_action(action, legal, by_line, by_bucket, by_class):
    prior = (by_line[action] + 1) / (by_line.total() + len(legal))
    coarse = (by_bucket[action] + 12 * prior) / (by_bucket.total() + 12)
    return prior, (by_class[action] + 8 * coarse) / (by_class.total() + 8)


def is_min_open(history):
    return (len(history) == 1 and history[0]["street"] == "preflop"
            and history[0]["position"] == "button_sb" and history[0]["action_kind"] == "raise"
            and history[0]["bet_to"] == 2 * BIG_BLIND)


def teacher_counts(ledgers):
    line = Counter()
    buckets, classes = defaultdict(Counter), defaultdict(Counter)
    for ledger in ledgers:
        with ledger.open(encoding="utf8") as data:
            for row in data:
                hand = json.loads(row)
                history = hand["action_history"]
                if hand["position"] != "button_sb" or not is_min_open(history[:1]):
                    continue
                reply = history[1]
                if reply["position"] != "big_blind" or reply["action_kind"] not in ("fold", "call", "raise"):
                    raise ValueError(f"Unexpected preflop reply in {ledger}")
                teacher_cards = hand["server_frames"][-1]["bot_hole_cards"]
                hand_class, bucket = starting_hand_details([decode_card(card) for card in teacher_cards])
                action = reply["action_kind"]
                line[action] += 1
                buckets[bucket][action] += 1
                classes[hand_class][action] += 1
    if not line:
        raise ValueError("Training ledgers have no big-blind replies to 2 BB opens")
    return line, buckets, classes


class BigBlindDefense(PolicyAgent):
    def __init__(self, reference, counts):
        super().__init__(reference.policy_network, reference.all_in_head)
        self.reference = reference
        self.line, self.buckets, self.classes = counts

    def action_logits(self, info):
        if info.street != "preflop" or info.position != "big_blind" or not is_min_open(info.action_history):
            return self.reference.action_logits(info)
        return torch.tensor([
            smoothed_action(action, info.legal_actions, self.line, self.buckets[info.starting_hand_bucket],
                            self.classes[info.starting_hand])[1] if action in info.legal_actions else 0
            for action in ACTIONS
        ]).log()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--hands-per-arm", type=int, default=500)
    parser.add_argument("--seed", type=int, default=2500000)
    args = parser.parse_args()
    if args.hands_per_arm < 4 or args.hands_per_arm % 2 or not 0 <= args.seed <= 2**64 - 2 * args.hands_per_arm:
        parser.error("Use an even hand count of at least four and valid policy seeds")
    torch.set_num_threads(1)
    paths = {"base": BASE, "postflop": EVAL / PILOT / "train-05/head.pt",
             "phase_b": EVAL / PHASE_B / "call-fold.pt", "targeted": EVAL / TARGETED / "train-06/targeted.pt"}
    hashes = {name: sha(path) for name, path in paths.items()}
    base, _ = load_slumbot_policy(BASE, paths["postflop"], paths["phase_b"])
    reference = load_targeted_policy(base, paths["targeted"], {k: hashes[k] for k in ("base", "postflop", "phase_b")})
    ledgers = training_ledgers()
    counts = teacher_counts(ledgers)
    candidate = BigBlindDefense(reference, counts)
    manifest = {"assignment": "ABBA, A=continued (BB defense), B=starting (targeted checkpoint)",
                "hands_per_arm": args.hands_per_arm, "policy_seed_start": args.seed, "sha256": hashes,
                "training_ledgers": {p.relative_to(EVAL).as_posix(): sha(p) for p in ledgers},
                "teacher_actions": dict(counts[0]), "bucket_prior": 12, "class_prior": 8,
                "endpoint": "all-hand raw bb/100 difference, 95% CI across groups of four"}
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "manifest.json"
    if path.exists():
        if json.loads(path.read_bytes()) != manifest:
            raise ValueError("Manifest differs from the previous run")
    else:
        write_json(path, manifest, "x")
    client = SlumbotClient(0.40)
    try:
        hands = collect(client, candidate, args.output, 2 * args.hands_per_arm, 1, args.seed, reference)
    finally:
        client.close()
    report = {}
    for variant in ("starting", "continued"):
        arm = [h for h in hands if h["policy_variant"] == variant]
        actions = Counter(h["decisions"][0]["action_kind"] for h in arm
                          if h["position"] == "big_blind" and is_min_open(h["action_history"][:1]))
        report[variant] = {**chip_stats(arm), "actions_at_min_open": dict(actions),
                           "seats": dict(Counter(h["position"] for h in arm))}
    write_json(args.output / "summary.json", {**report, "comparison": compare_test(hands)}, "w")


if __name__ == "__main__":
    main()
