"""Train extra adjustments for the two expensive Slumbot decision types."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from random import Random
from statistics import mean

import torch
from torch import nn
from torch.nn import functional as F

from evaluate_postflop import DECK, showdown_share
from evaluate_slumbot import SlumbotClient, write_json
from agent import PolicyAgent
from decisions import ACTIONS
from preflop_all_in import CONTEXT_INDEX, is_all_in_decision, outcome_features
from slumbot import BIG_BLIND, STARTING_STACK, information_state, parse_action
from slumbot_call_fold import CALL, FOLD, FEATURES, call_fold_features, load_call_fold_policy
from train_slumbot_pilot import block_report, collect, compare_test


RAISE = ACTIONS.index("raise")
SCOPES = {"preflop_all_in": 9, "river_raise": len(FEATURES)}
STACK_BB = STARTING_STACK / BIG_BLIND
PREFLOP_PRICE_BB = 50
RIVER_PRICE_BB = 10
EQUITY_SAMPLES = 4096
PENALTY = 0.04
RIVER_EXPLORATION = 0.10


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scope(info):
    _, stack, _, bet, opponent_bet = info.features[CONTEXT_INDEX:CONTEXT_INDEX + 5]
    price_bb = min(stack, opponent_bet - bet) * STACK_BB
    if price_bb + 1e-8 >= PREFLOP_PRICE_BB and is_all_in_decision(info):
        return "preflop_all_in"
    if (price_bb + 1e-8 >= RIVER_PRICE_BB and info.street == "river"
            and "raise" in info.legal_actions and "call" in info.legal_actions):
        return "river_raise"
    return None


def features(info, kind):
    return outcome_features(info) if kind == "preflop_all_in" else call_fold_features(info)


def positive_and_rest(logits, kind):
    positive = CALL if kind == "preflop_all_in" else RAISE
    rest = (FOLD,) if kind == "preflop_all_in" else (FOLD, CALL)
    odds = logits[positive] - torch.logsumexp(logits[list(rest)], dim=0)
    if kind == "preflop_all_in":
        odds = odds.clamp(-2.0, 2.0)
    return positive, rest, odds


class TargetHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.output = nn.Linear(width, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, features):
        return self.output((features - self.center) / self.scale).squeeze(-1)


class TargetedPolicy(PolicyAgent):
    def __init__(self, base, heads, exploration=0.0):
        super().__init__(base.policy_network, base.all_in_head)
        self.base = base
        self.heads = heads
        self.exploration = exploration

    def action_logits(self, info):
        logits = self.base.action_logits(info)
        kind = scope(info)
        if kind is None:
            return logits
        if kind not in self.heads and (kind != "river_raise" or not self.exploration):
            return logits
        positive, rest, odds = positive_and_rest(logits, kind)
        if kind in self.heads:
            odds = odds + self.heads[kind](logits.new_tensor(features(info, kind)))
        combined = torch.logsumexp(logits[[positive, *rest]], dim=0)
        conditional_rest = logits[list(rest)].log_softmax(dim=0)
        if kind == "river_raise" and self.exploration:
            probability = (1 - self.exploration) * odds.sigmoid() + self.exploration * 0.5
            log_positive, log_rest = probability.log(), (-probability).log1p()
        else:
            log_positive, log_rest = F.logsigmoid(odds), F.logsigmoid(-odds)
        result = logits.clone()
        result[positive] = combined + log_positive
        result[list(rest)] = combined + log_rest + conditional_rest
        return result


def preflop_share(hero, opponent, seed):
    from phevaluator import evaluate_cards

    remaining = [card for card in DECK if card not in hero + opponent]
    rng = Random(seed)
    score = 0
    for _ in range(EQUITY_SAMPLES):
        board = rng.sample(remaining, 5)
        a, b = evaluate_cards(*hero, *board), evaluate_cards(*opponent, *board)
        score += 2 * (a < b) + (a == b)
    return score / (2 * EQUITY_SAMPLES)


@torch.inference_mode()
def reward_examples(hands, starting):
    for hand in hands:
        opponent = hand["server_frames"][-1].get("bot_hole_cards")
        if not opponent:
            continue
        for frame, decision in zip(hand["server_frames"][:-1], hand["decisions"], strict=True):
            if decision["information_state"]["street"] not in ("preflop", "river"):
                continue
            if "call" not in decision["information_state"]["legal_actions"]:
                continue
            seat = frame["client_pos"]
            bets = decision["street_bets_chips"]
            price = min(decision["stacks_chips"][seat], bets[1-seat] - bets[seat])
            if price < RIVER_PRICE_BB * BIG_BLIND:
                continue
            info = information_state(parse_action(frame["action"]), seat, frame["hole_cards"], frame["board"])
            kind = scope(info)
            if kind is None or (kind == "river_raise" and decision["action_kind"] != "raise"):
                continue
            prior = starting.action_logits(info)
            equity = (preflop_share(frame["hole_cards"], opponent, hand["policy_seed"]) if kind == "preflop_all_in"
                      else showdown_share(frame["hole_cards"], frame["board"], opponent)[0])
            unmatched = bets[1-seat] - bets[seat] - price
            call_ev_bb = (equity * (decision["pot_chips"] + price - unmatched) - price) / BIG_BLIND
            already_in = STARTING_STACK - decision["stacks_chips"][seat]
            outcome_bb = (hand["winnings_chips"] + already_in) / BIG_BLIND
            no_raise_call = prior[[FOLD, CALL]].softmax(dim=0)[1].item()
            delta = call_ev_bb if kind == "preflop_all_in" else outcome_bb - no_raise_call * call_ev_bb
            yield {
                "scope": kind, "hand": hand["hand"], "policy_seed": hand["policy_seed"],
                "decision": decision["step"], "features": features(info, kind),
                "prior_log_odds": positive_and_rest(prior, kind)[2].item(),
                "observed_action": decision["action_kind"],
                "observed_action_probability": decision["selected_action_probability"],
                "price_bb": price / BIG_BLIND, "call_ev_bb": call_ev_bb, "outcome_bb": outcome_bb,
                "positive_action_advantage_bb": delta,
            }


def fit_head(rows, kind, multiplier):
    inputs = torch.tensor([row["features"] for row in rows])
    prior = torch.tensor([row["prior_log_odds"] for row in rows])
    delta = torch.tensor([row["positive_action_advantage_bb"] for row in rows])
    weights = delta.abs() * multiplier / STACK_BB
    if kind == "river_raise":
        probabilities = torch.tensor([row["observed_action_probability"] for row in rows])
        weights *= probabilities.reciprocal().clamp(max=4.0)
    head = TargetHead(SCOPES[kind])
    head.center.copy_(inputs.mean(dim=0))
    head.scale.copy_(inputs.std(dim=0, unbiased=False).clamp_min(0.15))
    target = (delta > 0).to(delta.dtype)
    optimizer = torch.optim.LBFGS(head.parameters(), max_iter=70, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(prior + head(inputs), target, weight=weights)
        regularization = sum(param.square().sum() for param in head.parameters())
        objective = loss + PENALTY * regularization / 2
        objective.backward()
        return objective

    optimizer.step(closure)
    return head.eval()


def assess(hands):
    counts, sum_probs = {}, {}
    for kind in SCOPES:
        counts[kind], sum_probs[kind] = Counter(), []
    for hand in hands:
        for frame, decision in zip(hand["server_frames"][:-1], hand["decisions"], strict=True):
            if decision["information_state"]["street"] not in ("preflop", "river"):
                continue
            if "call" not in decision["information_state"]["legal_actions"]:
                continue
            info = information_state(parse_action(frame["action"]), frame["client_pos"], frame["hole_cards"], frame["board"])
            kind = scope(info)
            if kind is not None:
                counts[kind][decision["action_kind"]] += 1
                positive = "call" if kind == "preflop_all_in" else "raise"
                sum_probs[kind].append(decision["action_probabilities"][positive])
    return {
        kind: {"opportunities": len(sum_probs[kind]), "actions": counts[kind],
               "mean_positive_action_probability": mean(sum_probs[kind]) if sum_probs[kind] else None}
        for kind in SCOPES
    }


def restore_heads(states):
    heads = {kind: TargetHead(SCOPES[kind]) for kind in states}
    for kind, head in heads.items():
        head.load_state_dict(states[kind])
        head.eval()
    return heads


def load_targeted_policy(starting, path, checkpoint_hashes):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    manifest = saved["manifest"]
    if (
        manifest["checkpoint_sha256"] != checkpoint_hashes
        or manifest["preflop_price_bb"] != PREFLOP_PRICE_BB
        or manifest["river_price_bb"] != RIVER_PRICE_BB
    ):
        raise ValueError("Targeted head requires the original frozen checkpoints and decision thresholds")
    return TargetedPolicy(starting, restore_heads(saved["heads"]))


def fit_block(directory, hands, prior_examples, starting, multipliers, manifest):
    ledger = directory / "hands.jsonl"
    rewards = directory / "target-rewards.jsonl"
    checkpoint = directory / "targeted.pt"
    if checkpoint.exists():
        saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if (
            saved["manifest"] != manifest or saved["ledger_sha256"] != sha(ledger)
            or saved["rewards_sha256"] != sha(rewards)
        ):
            raise ValueError(f"Saved head disagrees with its source files in {directory}")
        prior_examples.extend(json.loads(line) for line in rewards.read_text(encoding="utf-8").splitlines())
        return restore_heads(saved["heads"]), saved["report"]

    rows = list(reward_examples(hands, starting))
    prior_examples.extend(rows)
    groups = {kind: [row for row in prior_examples if row["scope"] == kind] for kind in SCOPES}
    heads = {kind: fit_head(group, kind, multipliers[kind]) for kind, group in groups.items() if group}
    staging = rewards.with_suffix(".tmp")
    staging.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    staging.replace(rewards)
    report = {
        "training": block_report(hands), "targeted_decisions": assess(hands),
        "new_reward_examples": dict(Counter(row["scope"] for row in rows)),
        "cumulative_reward_examples": {kind: len(group) for kind, group in groups.items()},
    }
    staging = checkpoint.with_suffix(".tmp")
    torch.save({
        "manifest": manifest, "ledger_sha256": sha(ledger), "rewards_sha256": sha(rewards),
        "heads": {kind: head.state_dict() for kind, head in heads.items()}, "report": report,
    }, staging)
    staging.replace(checkpoint)
    return heads, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("base", "postflop", "phase_b", "output"):
        parser.add_argument(path, type=Path)
    parser.add_argument("--seed", type=int, default=2300000)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--block-hands", type=int, default=200)
    parser.add_argument("--test-hands", type=int, default=200)
    parser.add_argument("--preflop-multiplier", type=float, default=3.0)
    parser.add_argument("--river-multiplier", type=float, default=2.0)
    args = parser.parse_args()
    training_hands = args.blocks * args.block_hands
    if min(args.blocks, args.block_hands) < 1 or args.test_hands < 4 or args.test_hands % 2:
        parser.error("positive training sizes and an even test size of at least four per policy are required")
    if not 0 <= args.seed <= 2**64 - training_hands - 2 * args.test_hands:
        parser.error("policy seeds must fit in 64 bits")
    multipliers = {"preflop_all_in": args.preflop_multiplier, "river_raise": args.river_multiplier}
    if not all(0 < value < float("inf") for value in multipliers.values()):
        parser.error("reward multipliers must be finite and positive")
    torch.set_num_threads(1)
    starting, _ = load_call_fold_policy(args.base, args.postflop, args.phase_b)
    manifest = {
        "checkpoint_sha256": {name: sha(getattr(args, name)) for name in ("base", "postflop", "phase_b")},
        "seed": args.seed, "blocks": args.blocks, "hands_per_block": args.block_hands,
        "test_hands_per_policy": args.test_hands, "reward_multipliers": multipliers,
        "preflop_price_bb": PREFLOP_PRICE_BB, "river_price_bb": RIVER_PRICE_BB,
        "preflop_equity_samples": EQUITY_SAMPLES, "regularization": PENALTY,
        "river_training_exploration": RIVER_EXPLORATION, "stack_bb": STACK_BB,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "manifest.json"
    summary_path = args.output / "summary.json"
    if summary_path.exists():
        parser.error(f"run already completed: {summary_path}")
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            parser.error("resume requires the original checkpoints and configuration")
    else:
        write_json(manifest_path, manifest, "x")
    client = SlumbotClient(0.20)
    examples, reports, heads = [], [], {}
    try:
        for index in range(args.blocks):
            offset = index * args.block_hands
            directory = args.output / f"train-{index + 1:02d}"
            policy = TargetedPolicy(starting, heads, exploration=RIVER_EXPLORATION)
            hands = collect(client, policy, directory, args.block_hands, 1 + offset, args.seed + offset)
            heads, report = fit_block(directory, hands, examples, starting, multipliers, manifest)
            reports.append(report)
            print(directory.name, "reward examples", report["cumulative_reward_examples"], flush=True)
        candidate = TargetedPolicy(starting, heads)
        directory = args.output / "test"
        tested = collect(client, candidate, directory, 2 * args.test_hands, 1, args.seed + training_hands, starting)
    finally:
        client.close()
    candidate_hands = [hand for hand in tested if hand["policy_variant"] == "continued"]
    starting_hands = [hand for hand in tested if hand["policy_variant"] == "starting"]
    report = {
        **manifest, "training_blocks": reports, "final_checkpoint": f"train-{args.blocks:02d}/targeted.pt",
        "phase_b": {**block_report(starting_hands), "targeted_decisions": assess(starting_hands)},
        "targeted": {**block_report(candidate_hands), "targeted_decisions": assess(candidate_hands)},
        "comparison": compare_test(tested),
    }
    write_json(summary_path, report, "x")
    print(json.dumps({name: report[name]["results"]["bb_per_100"] for name in ("phase_b", "targeted")} | report["comparison"], indent=2))


if __name__ == "__main__":
    main()
