"""Compare two frozen policies on the same preflop decisions against Gongsta shoves."""

import argparse
from contextlib import redirect_stdout
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
import json
import os
from pathlib import Path
import random
from statistics import mean
import sys

import torch

from evaluate_policy import POSITIONS, load_policy
from card_deck import card_numbers, card_types, deck
from decisions import ACTIONS, InformationState, make_information_state
from game import BIG_BLIND, SMALL_BLIND, STARTING_STACK
from gongsta_cfr import card_code, gongsta_preflop_action_probability
from hand import BettingState, apply_decision, legal_actions, post_blind, prepare
from main import start_hand
from preflop_all_in import is_all_in_decision


DECK = tuple(deck(card_types, card_numbers))
CALL_INDEX = ACTIONS.index("call")


@dataclass(frozen=True)
class AllInSpot:
    seed: int
    information: InformationState
    cards: tuple


def history_key(history):
    return tuple(
        (item["position"], item["action_kind"], item["bet_to"])
        for item in history
    )


def collect_spots(policies, seed, deals):
    spots = {}
    for deal_seed in range(seed, seed + deals):
        for position, result_key in POSITIONS.items():
            for policy in policies.values():
                observed = None

                def choose(information, rng=None, decision_records=None):
                    nonlocal observed
                    if is_all_in_decision(information):
                        observed = information
                    return policy(information)

                policy.begin_episode(deal_seed + 3)
                finished = start_hand(
                    seed=deal_seed,
                    agent_policy=choose,
                    opponent_name="gongsta_cfr",
                    agent_position=position,
                    write_rollout=False,
                )
                if observed is not None:
                    key = (deal_seed, position, history_key(observed.action_history))
                    spots[key] = AllInSpot(deal_seed, observed, tuple(finished[result_key]["cards"]))
    return spots.values()


@lru_cache(maxsize=128)
def replay_preflop(hero_position, actions):
    button = {"position": "button_sb", "stack": STARTING_STACK}
    big_blind = {"position": "big_blind", "stack": STARTING_STACK}
    prepare(button)
    prepare(big_blind)
    pot = post_blind(button, SMALL_BLIND, 0)
    pot = post_blind(big_blind, BIG_BLIND, pot)
    betting = BettingState(button, big_blind, pot, BIG_BLIND)

    history = []
    opponent_steps = []
    for position, kind, bet_to in actions:
        players = (betting.first_player, betting.second_player)
        player = players[betting.actor_index]
        other = players[1 - betting.actor_index]
        if player["position"] != position:
            raise ValueError(f"Invalid preflop action order at {position}")
        action = (kind, bet_to) if kind in ("bet", "raise") else (kind,)
        if position != hero_position:
            opponent_steps.append(
                (player, other, betting.pot, legal_actions(player, other), tuple(history), action)
            )
        betting = apply_decision(betting, action)
        history.append(
            {"position": position, "street": "preflop", "action_kind": kind, "bet_to": bet_to}
        )
    return betting, opponent_steps


def restore_spots(cases):
    cards_by_code = {card_code(card): card for card in DECK}
    for case in cases:
        position = case["position"]
        history = case["history"]
        cards = tuple(cards_by_code[code] for code in case["cards"])
        betting, _ = replay_preflop(position, history_key(history))
        players = (betting.first_player, betting.second_player)
        player = {**players[betting.actor_index], "cards": list(cards)}
        opponent = players[1 - betting.actor_index]
        information = make_information_state(
            player, opponent, betting.pot, [], "preflop", legal_actions(player, opponent), history,
        )
        if information.position != position or not is_all_in_decision(information):
            raise ValueError(f"Invalid saved all-in spot for deal {case['deal_seed']} in {position}")
        yield AllInSpot(case["deal_seed"], information, cards)


def call_terms(betting):
    players = (betting.first_player, betting.second_player)
    player = players[betting.actor_index]
    opponent = players[1 - betting.actor_index]
    owed = opponent["bet"] - player["bet"]
    if opponent["stack"] != 0 or owed <= 0 or player["stack"] <= 0:
        raise ValueError("Expected a live player facing an all-in")
    call = min(owed, player["stack"])
    uncalled = owed - call
    return call, betting.pot + call - uncalled


@lru_cache(maxsize=128)
def weighted_range(hero_position, actions):
    _, opponent_steps = replay_preflop(hero_position, actions)
    weighted_hands = []
    for cards in combinations(DECK, 2):
        likelihood = 1.0
        for player, other, pot, legal, history, action in opponent_steps:
            likelihood *= gongsta_preflop_action_probability(
                {**player, "cards": cards}, other, pot, legal, history, action,
            )
            if likelihood == 0:
                break
        if likelihood > 0:
            weighted_hands.append((cards, likelihood))
    return weighted_hands


def estimate_equity(spot, samples):
    # This is already part of the optional Gongsta dependencies.
    from phevaluator import evaluate_cards

    position = spot.information.position
    actions = history_key(spot.information.action_history)
    blocked = set(spot.cards)
    available_hands = [
        (tuple(card_code(card) for card in cards), weight)
        for cards, weight in weighted_range(position, actions)
        if blocked.isdisjoint(cards)
    ]
    if not available_hands:
        raise ValueError(f"Gongsta range has no possible hands for deal {spot.seed} in {position}")

    opponents, weights = zip(*available_hands, strict=True)
    rng = random.Random(repr((spot.seed, position, actions)))
    hero = tuple(card_code(card) for card in spot.cards)
    deck_codes = tuple(card_code(card) for card in DECK if card not in blocked)
    wins = ties = 0
    for opponent in rng.choices(opponents, weights=weights, k=samples):
        board = rng.sample([card for card in deck_codes if card not in opponent], 5)
        hero_rank = evaluate_cards(*hero, *board)
        opponent_rank = evaluate_cards(*opponent, *board)
        wins += hero_rank < opponent_rank
        ties += hero_rank == opponent_rank
    return (wins + ties / 2) / samples, len(opponents)


def value_call(spot, samples):
    information = spot.information
    betting, _ = replay_preflop(information.position, history_key(information.action_history))
    call, final_pot = call_terms(betting)
    equity, range_size = estimate_equity(spot, samples)
    return {
        "call_chips": call,
        "pot_after_call_chips": final_pot,
        "breakeven_equity": call / final_pot,
        "range_combinations": range_size,
        "estimated_equity": equity,
        "call_ev_vs_fold_chips": equity * final_pot - call,
    }


def score_spot(spot, policies, samples):
    information = spot.information
    return {
        "deal_seed": spot.seed,
        "position": information.position,
        "cards": [card_code(card) for card in spot.cards],
        "history": information.action_history,
        **value_call(spot, samples),
        "call_probabilities": {
            name: policy.action_logits(information).softmax(dim=-1)[CALL_INDEX].item()
            for name, policy in policies.items()
        },
    }


def summarize(cases, name):
    evs = [case["call_ev_vs_fold_chips"] for case in cases]
    probabilities = [case["call_probabilities"][name] for case in cases]
    negative_evs = mean(
        p * max(-ev, 0) for p, ev in zip(probabilities, evs, strict=True)
    )
    missed_positive_evs = mean(
        (1 - p) * max(ev, 0) for p, ev in zip(probabilities, evs, strict=True)
    )
    return {
        "mean_call_probability": mean(probabilities),
        "expected_loss_chips_per_spot": negative_evs + missed_positive_evs,
        "loss_from_negative_ev_calls_chips_per_spot": negative_evs,
        "loss_from_folding_positive_ev_calls_chips_per_spot": missed_positive_evs,
    }


def evaluate(spots, policies, samples):
    if not spots:
        raise ValueError("No preflop all-in decisions found. Increase --deals or change --seed.")
    print(f"Scoring {len(spots)} shared decisions", file=sys.stderr, flush=True)
    cases = [score_spot(spot, policies, samples) for spot in spots]
    evs = [case["call_ev_vs_fold_chips"] for case in cases]
    return {
        "spots": len(cases),
        "spots_by_position": {
            position: sum(case["position"] == position for case in cases) for position in POSITIONS
        },
        "positive_call_ev_spots": sum(ev > 0 for ev in evs),
        "negative_call_ev_spots": sum(ev < 0 for ev in evs),
        "always_call_loss_chips_per_spot": mean(max(-ev, 0) for ev in evs),
        "always_fold_loss_chips_per_spot": mean(max(ev, 0) for ev in evs),
        "policies": {name: summarize(cases, name) for name in policies},
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--seed", type=int, help="first deal seed (default 1200000)")
    parser.add_argument("--deals", type=int, help="decks played in both seats (default 256)")
    parser.add_argument("--samples", type=int, help="showdown samples per decision (default 4096)")
    parser.add_argument("--spots-from", type=Path, help="reuse the decisions in an earlier JSON report")
    parser.add_argument("--output", type=Path, help="save the JSON report to a new file")
    args = parser.parse_args()
    if args.spots_from is not None:
        if args.seed is not None or args.deals is not None:
            parser.error("--spots-from supplies the seed and deal count")
        source = json.loads(args.spots_from.read_text(encoding="utf-8"))
        if source.get("schema_version") != 1 or source.get("opponent") != "gongsta_cfr":
            parser.error("--spots-from must be a preflop all-in benchmark report")
        seed, deals = source["seed"], source["deals"]
        default_samples = source["samples_per_spot"]
    else:
        seed = 1_200_000 if args.seed is None else args.seed
        deals = 256 if args.deals is None else args.deals
        default_samples = 4096
    samples = default_samples if args.samples is None else args.samples
    if deals < 1 or samples < 1:
        parser.error("--deals and --samples must be positive")
    if seed < 0 or seed + deals + 2 >= 2**64:
        parser.error("the deal and policy seeds must fit in an unsigned 64-bit integer")
    if args.output and args.output.exists():
        parser.error(f"report already exists: {args.output}")

    torch.set_num_threads(1)
    reference, reference_metadata = load_policy(args.reference)
    candidate, candidate_metadata = load_policy(args.candidate)
    policies = {"reference": reference, "candidate": candidate}
    with torch.inference_mode(), open(os.devnull, "w") as sink, redirect_stdout(sink):
        if args.spots_from is not None:
            spots = list(restore_spots(source["cases"]))
        else:
            spots = collect_spots(policies, seed, deals)
        results = evaluate(spots, policies, samples)
    report = {
        "schema_version": 1,
        "opponent": "gongsta_cfr",
        "reference": reference_metadata,
        "candidate": candidate_metadata,
        "seed": seed,
        "deals": deals,
        "samples_per_spot": samples,
        **results,
    }
    serialized = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as output:
            output.write(serialized)
    else:
        print(serialized, end="")


if __name__ == "__main__":
    main()
