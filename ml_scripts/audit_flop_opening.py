"""Reproduce the retrospective Slumbot flop-opening study from four frozen ledgers."""

from collections import Counter
import json
from math import isclose

from evaluate_policy import PROJECT_ROOT
from audit_slumbot_pipeline import terminal_payout
from audit_turn_continuation import block_rate
from evaluate_slumbot_bb_defense import is_min_open
from run_river_consistency import records
from slumbot import BIG_BLIND, parse_action


RUNS = (
    ("slumbot-river-consistency-5100000", 5_100_000, 10_000),
    ("overnight-supervised-5400000", 5_400_000, 5_000),
    ("river-frequency-confirmation-5800000", 5_800_000, 3_000),
    ("river-frequency-regression-5900000", 5_900_000, 1_000),
)


def audit(directory, first_seed, expected_hands):
    totals = Counter()
    differences = []
    for number, hand in enumerate(records(directory), 1):
        if (hand["hand"], hand["policy_seed"]) != (number, first_seed + number - 1):
            raise ValueError(f"Unexpected hand order in {directory.name} at {number}")
        chips = terminal_payout(hand)
        if chips != hand["winnings_chips"]:
            raise ValueError(f"Settlement mismatch at hand {number}")
        net_bb = chips / BIG_BLIND
        totals["net_bb"] += net_bb
        terminal = parse_action(hand["server_frames"][-1]["action"])
        if 2 * min(terminal.spent) >= 100 * BIG_BLIND:
            totals["large_pots"] += 1
            totals["large_pot_net_bb"] += net_bb

        difference = 0.0
        history = hand["action_history"]
        for decision in hand["decisions"]:
            info = decision["information_state"]
            if info["street"] != "flop":
                continue
            move = decision["action_kind"]
            if move in ("bet", "raise"):
                totals["flop_wagers"] += 1
                minimum, _ = decision["raise_to_bounds_chips"]
                totals["flop_minimum_wagers"] += decision["wire_action"] == f"b{minimum}"

            if (hand["position"] != "big_blind" or info["history_length"] != 2
                    or not is_min_open(history[:1]) or history[1]["action_kind"] != "call"):
                continue
            if set(info["legal_actions"]) != {"check", "bet"} or decision["pot_chips"] != 4 * BIG_BLIND:
                raise ValueError(f"Unexpected flop opening state at hand {number}")
            totals["opening_opportunities"] += 1
            totals["opening_bets"] += move == "bet"
            prob = decision["action_probabilities"]
            if not isclose(prob["check"] + prob["bet"], 1.0, abs_tol=1e-6):
                raise ValueError(f"Invalid action probabilities at hand {number}")
            if 0.10 <= prob["check"] <= 0.90:
                totals["supported_opportunities"] += 1
                totals["supported_checks"] += move == "check"
                # Move one quarter of bet probability to check once, then play the logged policy.
                ratio = 0.75 if move == "bet" else (prob["check"] + 0.25 * prob["bet"]) / prob["check"]
                difference = (ratio - 1.0) * net_bb
        differences.append(difference)

    if len(differences) != expected_hands:
        raise ValueError(f"Expected {expected_hands} deals in {directory}")
    estimate = block_rate(differences)
    return {"hands": expected_hands, **totals, "check_change_bb100": estimate["bb100"],
            "check_change_ci95": estimate["ci95"]}


if __name__ == "__main__":
    results = {name: audit(PROJECT_ROOT / "evaluations" / name, seed, hands)
               for name, seed, hands in RUNS}
    print(json.dumps(results, indent=2))
