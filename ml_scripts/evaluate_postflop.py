"""Score fixed 200-BB postflop cases and audit recorded Slumbot decisions."""

import argparse
from collections import defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path
from statistics import mean

import torch

from slumbot_postflop_policy import load_slumbot_policy
from decisions import ACTIONS
from slumbot import BIG_BLIND, POSITIONS, STARTING_STACK, SUITS, information_state, parse_action


DECK = tuple(rank + suit for rank in "A23456789TJQK" for suit in SUITS)
STREETS = ("flop", "turn", "river")


def showdown_share(hero, board, opponent):
    """Enumerate every legal remaining board for this one opponent combination."""
    from phevaluator import evaluate_cards

    used = hero + board + opponent
    if len(set(used)) != len(used) or any(card not in DECK for card in used):
        raise ValueError("Opponent range contains an invalid or blocked card")
    remaining = [card for card in DECK if card not in used]
    score = count = 0
    for runout in combinations(remaining, 5 - len(board)):
        hero_rank = evaluate_cards(*hero, *board, *runout)
        other_rank = evaluate_cards(*opponent, *board, *runout)
        score += 2 * (hero_rank < other_rank) + (hero_rank == other_rank)
        count += 1
    return score / (2 * count), count


def action_values(spot, state):
    legal = state.legal_actions()
    hero, board = spot["hero"], spot["board"]
    entries = spot["range"]
    if state.street == 0 or not entries or any(type(row[1]) is not int or row[1] < 1 for row in entries):
        raise ValueError(f"Expected a postflop case with positive combination weights: {spot['id']}")
    if legal == ("fold", "call") and state.spent[1 - state.actor] == STARTING_STACK:
        call = STARTING_STACK - state.spent[state.actor]
        values = {"fold": 0.0, "call": 0.0}
        for cards, weight in entries:
            share, count = showdown_share(hero, board, [cards[:2], cards[2:]])
            values["call"] += weight * (share * (state.pot + call) - call)
    elif legal == ("check", "bet") and state.street == 3 and state.actor == 1:
        if state.history[-1]["action_kind"] != "check":
            raise ValueError("Check-or-bet cases require an opponent check on the river")
        bet = state.raise_bounds()[0] - state.bets[state.actor]
        values = {"check": 0.0, "bet": 0.0}
        for cards, weight, opponent_calls in entries:
            share, count = showdown_share(hero, board, [cards[:2], cards[2:]])
            values["check"] += weight * share * state.pot
            payoff = share * (state.pot + 2 * bet) - bet if opponent_calls else state.pot
            values["bet"] += weight * payoff
    else:
        raise ValueError(f"Unsupported postflop benchmark case: {spot['id']}")
    total_weight = sum(row[1] for row in entries)
    return {action: value / total_weight / BIG_BLIND for action, value in values.items()}, count


@torch.inference_mode()
def score_fixed(fixture, policy):
    rows = []
    features = {}
    for spot in fixture["spots"]:
        state = parse_action(spot["history"])
        info = information_state(state, state.actor, spot["hero"], spot["board"])
        values, runouts = action_values(spot, state)
        ranking = sorted(values, key=values.get, reverse=True)
        best, alternative = ranking
        margin = values[best] - values[alternative]
        if best != spot["expected"] or margin <= 0:
            raise ValueError(f"Unexpected reference action for {spot['id']}: {values}")
        model = policy.action_logits(info).softmax(-1)
        probs = {action: model[ACTIONS.index(action)].item() for action in values}
        features[spot["id"]] = info.features
        rows.append({
            "id": spot["id"],
            "street": info.street,
            "position": info.position,
            "history": spot["history"],
            "hero": spot["hero"],
            "board": spot["board"],
            "pot_bb": state.pot / BIG_BLIND,
            "ev_bb": values,
            "board_runouts_per_combo": runouts,
            "reference_action": best,
            "reference_margin_bb": margin,
            "probabilities": probs,
            "most_likely_action": max(probs, key=probs.get),
            "expected_regret_bb": sum(probs[a] * (values[best] - values[a]) for a in values),
        })
    by_id = {row["id"]: row for row in rows}
    ids = fixture["history_probe"]
    probe = {
        "cases": ids,
        "identical_features": features[ids[0]] == features[ids[1]],
        "identical_probabilities": by_id[ids[0]]["probabilities"] == by_id[ids[1]]["probabilities"],
        "reference_actions": [by_id[spot_id]["reference_action"] for spot_id in ids],
    }
    return rows, probe


def fixed_summary(rows):
    bucket = defaultdict(list)
    for row in rows:
        bucket[row["reference_action"]].append(row)
    return {
        "cases": len(rows),
        "top_action_matches": sum(row["most_likely_action"] == row["reference_action"] for row in rows),
        "by_reference_action": {
            action: {
                "cases": len(group),
                "top_action_matches": sum(row["most_likely_action"] == action for row in group),
                "mean_reference_action_probability": mean(row["probabilities"][action] for row in group),
                "mean_expected_regret_bb": mean(row["expected_regret_bb"] for row in group),
            }
            for action, group in sorted(bucket.items())
        },
    }


def action_rates(decisions, actions):
    stats = {}
    for action in actions:
        legal = [row for row in decisions if action in row["information_state"]["legal_actions"]]
        stats[action] = {
            "legal": len(legal),
            "selected": sum(row["action_kind"] == action for row in legal),
            "mean_probability": mean(row["action_probabilities"][action] for row in legal) if legal else None,
        }
    return stats


def slumbot_summary(hands):
    streets = {street: [] for street in STREETS}
    bands = {"up_to_2_bb": [], "over_2_to_10_bb": [], "over_10_bb": []}
    shoves = []
    for hand in hands:
        seat = POSITIONS.index(hand["position"])
        for row in hand["decisions"]:
            street = row["information_state"]["street"]
            if street not in streets:
                continue
            streets[street].append(row)
            if "call" not in row["information_state"]["legal_actions"]:
                continue
            bets = row["street_bets_chips"]
            price = (bets[1 - seat] - bets[seat]) / BIG_BLIND
            band = "up_to_2_bb" if price <= 2 else "over_2_to_10_bb" if price <= 10 else "over_10_bb"
            bands[band].append(row)
            if row["stacks_chips"][1 - seat] == 0:
                shoves.append(row)
    return {
        "hands": len(hands),
        "postflop_decisions": sum(map(len, streets.values())),
        "by_street": {street: action_rates(rows, ACTIONS) for street, rows in streets.items()},
        "facing_postflop_bets": {band: action_rates(rows, ("fold", "call", "raise")) for band, rows in bands.items()},
        "facing_postflop_shoves": action_rates(shoves, ("fold", "call")),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--slumbot-hands", type=Path)
    parser.add_argument("--postflop-head", type=Path)
    parser.add_argument("--call-fold-head", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"report already exists: {args.output}")
    if args.call_fold_head and not args.postflop_head:
        parser.error("--call-fold-head requires --postflop-head")

    torch.set_num_threads(1)
    policy, metadata = load_slumbot_policy(args.checkpoint, args.postflop_head, args.call_fold_head)
    fixture_bytes = args.fixture.read_bytes()
    fixture = json.loads(fixture_bytes)
    cases, probe = score_fixed(fixture, policy)
    report = {
        "schema_version": 1,
        "checkpoint": metadata,
        "fixture": {"path": str(args.fixture), "sha256": hashlib.sha256(fixture_bytes).hexdigest()},
        "format": fixture["format"],
        "summary": fixed_summary(cases),
        "history_probe": probe,
        "cases": cases,
    }
    if args.slumbot_hands:
        ledger = args.slumbot_hands.read_bytes()
        live_report = json.loads(args.slumbot_hands.with_name("summary.json").read_text(encoding="utf-8"))
        hands = [json.loads(line) for line in ledger.splitlines()]
        if not live_report["complete"] or len(hands) != live_report["summary"]["hands"]:
            raise ValueError("The Slumbot result and hand ledger disagree")
        report["recorded_slumbot"] = {
            "path": str(args.slumbot_hands),
            "sha256": hashlib.sha256(ledger).hexdigest(),
            "checkpoint_sha256": live_report["checkpoint"]["sha256"],
            **slumbot_summary(hands),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
