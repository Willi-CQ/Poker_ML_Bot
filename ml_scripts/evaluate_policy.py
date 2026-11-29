"""Compare two frozen poker policies on the same deals and positions."""

import argparse
from collections import Counter
from contextlib import ExitStack, redirect_stdout
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
from statistics import mean, stdev
import sys

import torch


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from agent import PolicyAgent
from decisions import ACTIONS, starting_hand_details
from game import BIG_BLIND, STARTING_STACK
from gongsta_cfr import gongsta_hand_diagnostics
from loss_sessions import SESSION_HANDS, LossSessions
from main import start_hand
from opponents import OPPONENTS
from policy_network import PokerPolicyNetwork
from preflop_all_in import AllInOutcomeHead


# These names match the positions in the game and the keys in a hand result.
POSITIONS = {"button_sb": "small_blind", "big_blind": "big_blind"}


def load_policy(path):
    contents = path.read_bytes()
    checkpoint = torch.load(BytesIO(contents), map_location="cpu", weights_only=True)
    network = PokerPolicyNetwork()
    network.load_state_dict(checkpoint.get("policy_state_dict", checkpoint))
    network.eval()
    metadata = {
        "path": str(path),
        "sha256": hashlib.sha256(contents).hexdigest(),
        "episodes_completed": checkpoint.get("episodes_completed"),
    }
    trained_head = checkpoint.get("all_in_outcome")
    if trained_head is None:
        return PolicyAgent(network), metadata
    head = AllInOutcomeHead(trained_head["history_counts"])
    head.load_state_dict(trained_head["state_dict"])
    head.eval()
    metadata["all_in_outcome"] = trained_head["training"]
    return PolicyAgent(network, all_in_head=head), metadata


def bb_per_100(chips_per_hand):
    return chips_per_hand * 100 / BIG_BLIND


def summarize_deals(rewards):
    average = mean(rewards)
    margin = 1.96 * stdev(rewards) / math.sqrt(len(rewards))
    return {
        "bb_per_100": bb_per_100(average),
        "approx_ci95_bb_per_100": [
            bb_per_100(average - margin),
            bb_per_100(average + margin),
        ],
    }


class EvaluationPlayer:
    def __init__(self, policy, session_deals, variant=None, ledger=None):
        self.policy = policy
        self.actions = Counter()
        self.legal_actions = Counter()
        self.rewards = {position: [] for position in POSITIONS}
        self.loss_sessions = LossSessions(2 * session_deals)
        self.cfr_decisions = 0
        self.cfr_missing = 0
        self.variant = variant
        self.ledger = ledger
        self.decisions = None

    def choose(self, information_state, rng=None, decision_records=None):
        if self.decisions is None:
            action = self.policy(information_state)
        else:
            action = self.policy(information_state, decision_records=self.decisions)
        self.actions[action] += 1
        self.legal_actions.update(information_state.legal_actions)
        return action

    def play(self, seed, position, opponent):
        self.decisions = [] if self.ledger else None
        self.policy.begin_episode(seed + 3)
        finished = start_hand(
            seed=seed,
            agent_policy=self.choose,
            opponent_name=opponent,
            agent_position=position,
            write_rollout=False,
        )
        player = finished[POSITIONS[position]]
        chips = player["stack"] - STARTING_STACK
        hand, bucket = starting_hand_details(player["cards"])
        self.loss_sessions.add(seed, chips, position, hand, bucket, finished["action_history"])
        self.rewards[position].append(chips)
        diagnostics = None
        if opponent == "gongsta_cfr":
            diagnostics = gongsta_hand_diagnostics()
            self.cfr_decisions += diagnostics["decisions"]
            self.cfr_missing += diagnostics["missing_infosets"]
        if self.ledger:
            self.ledger.write(json.dumps({
                "variant": self.variant, "opponent": opponent, "deal_seed": seed, "policy_seed": seed + 3,
                "position": position, "winnings_chips": chips, "hand_result": finished,
                "decisions": self.decisions, "opponent_diagnostics": diagnostics,
            }) + "\n")
        return chips

    def summarize(self, deal_rewards):
        all_rewards = [chips for rewards in self.rewards.values() for chips in rewards]
        summary = summarize_deals(deal_rewards)
        summary.update({
            "hands": len(all_rewards),
            "mean_chips_per_hand": mean(all_rewards),
            "winnings_chips": sum(all_rewards),
            "full_stack_losses": all_rewards.count(-STARTING_STACK),
            "wins": sum(chips > 0 for chips in all_rewards),
            "losses": sum(chips < 0 for chips in all_rewards),
            "splits": all_rewards.count(0),
            "loss_sessions": self.loss_sessions.snapshot(),
            "bb_per_100_by_position": {
                position: bb_per_100(mean(rewards))
                for position, rewards in self.rewards.items()
            },
            "actions": {
                action: {
                    "selected": self.actions[action],
                    "legal": self.legal_actions[action],
                }
                for action in ACTIONS
            },
        })
        if self.cfr_decisions:
            summary["cfr_lookup"] = {
                "card_abstraction": "10_equity_buckets_per_street",
                "decisions": self.cfr_decisions,
                "missing_infosets": self.cfr_missing,
                "missing_rate": self.cfr_missing / self.cfr_decisions,
            }
        return summary


@torch.inference_mode()
def evaluate(reference, candidate, opponent, seed, deals, session_deals=SESSION_HANDS // 2, *, pilot=None, ledger=None):
    policies = {"reference": reference, "candidate": candidate}
    if pilot is not None:
        policies["pilot"] = pilot
    players = {name: EvaluationPlayer(policy, session_deals, name, ledger) for name, policy in policies.items()}
    rewards = {name: [] for name in players}
    progress_interval = 64 if opponent == "gongsta_cfr" else 256
    for index in range(deals):
        deal_seed = seed + index
        for name, player in players.items():
            rewards[name].append(mean(player.play(deal_seed, position, opponent) for position in POSITIONS))
        if (index + 1) % progress_interval == 0 or index + 1 == deals:
            print(f"{opponent}: {index + 1}/{deals} deals", file=sys.stderr, flush=True)

    result = {name: player.summarize(rewards[name]) for name, player in players.items()}
    comparisons = [("candidate", "reference")]
    if pilot is not None:
        comparisons.extend((("candidate", "pilot"), ("pilot", "reference")))
    for a, b in comparisons:
        result[f"{a}_minus_{b}"] = summarize_deals([new - old for new, old in zip(rewards[a], rewards[b], strict=True)])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="baseline checkpoint")
    parser.add_argument("candidate", type=Path, help="checkpoint to compare")
    parser.add_argument("--seed", type=int, default=1_000_000, help="first deal seed")
    parser.add_argument("--deals", type=int, default=2048, help="decks per opponent, played in both seats")
    parser.add_argument("--session-deals", type=int, default=SESSION_HANDS // 2,
                        help="decks per session, with both seats kept together")
    parser.add_argument("--opponent", action="append", choices=OPPONENTS, help="repeat to select multiple profiles")
    parser.add_argument("--output", type=Path, help="save the JSON report to a new file")
    parser.add_argument("--candidate-postflop-head", type=Path)
    parser.add_argument("--candidate-call-fold-head", type=Path)
    parser.add_argument("--pilot-control", action="store_true", help="also play the candidate without its Call-or-Fold head")
    parser.add_argument("--hand-ledger", type=Path, help="save all hands and decisions as JSONL")
    args = parser.parse_args()
    if args.deals < 2:
        parser.error("--deals must be at least 2")
    if args.session_deals < 1:
        parser.error("--session-deals must be positive")
    if args.seed < 0 or args.seed + args.deals + 2 >= 2**64:
        parser.error("the deal and policy seeds must fit in an unsigned 64-bit integer")
    if args.output and args.output.exists():
        parser.error(f"report already exists: {args.output}")
    if args.hand_ledger and (args.hand_ledger.exists() or args.hand_ledger == args.output):
        parser.error("--hand-ledger requires a separate, new path")
    if args.candidate_call_fold_head and not args.candidate_postflop_head:
        parser.error("--candidate-call-fold-head requires --candidate-postflop-head")
    if args.pilot_control and not args.candidate_call_fold_head:
        parser.error("--pilot-control requires --candidate-call-fold-head")

    torch.set_num_threads(1)
    opponents = dict.fromkeys(args.opponent or ("random", "calling", "aggressive"))
    reference, reference_metadata = load_policy(args.reference)
    pilot = None
    if args.candidate_postflop_head:
        from slumbot_postflop_policy import load_slumbot_policy

        candidate, candidate_metadata = load_slumbot_policy(
            args.candidate, args.candidate_postflop_head, args.candidate_call_fold_head,
            history_starting_stack=STARTING_STACK,
        )
        if args.pilot_control:
            pilot = candidate.base
    else:
        candidate, candidate_metadata = load_policy(args.candidate)
    # The upstream CFR lookup prints card traces. Keep stdout valid JSON.
    with ExitStack() as opened:
        ledger = None
        if args.hand_ledger:
            args.hand_ledger.parent.mkdir(parents=True, exist_ok=True)
            ledger = opened.enter_context(args.hand_ledger.open("x", encoding="utf-8"))
        sink = opened.enter_context(open(os.devnull, "w"))
        opened.enter_context(redirect_stdout(sink))
        results = {
            opponent: evaluate(
                reference, candidate, opponent, args.seed, args.deals, args.session_deals, pilot=pilot, ledger=ledger,
            )
            for opponent in opponents
        }
    report = {
        "schema_version": 2,
        "reference": reference_metadata,
        "candidate": candidate_metadata,
        "seed": args.seed,
        "deals_per_opponent": args.deals,
        "session_deals": args.session_deals,
        "big_blind_chips": BIG_BLIND,
        "starting_stack_chips": STARTING_STACK,
        "opponents": results,
    }
    if pilot is not None:
        report["pilot"] = {key: value for key, value in candidate_metadata.items() if key != "call_fold_head"}
    serialized = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as output:
            output.write(serialized)
    else:
        print(serialized, end="")


if __name__ == "__main__":
    main()
