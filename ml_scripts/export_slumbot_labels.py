"""Export terminal Call-or-Fold targets from completed Slumbot hands."""

import argparse
from collections import Counter
import json
from pathlib import Path

from evaluate_postflop import showdown_share
from slumbot import BIG_BLIND


def label_hand(hand, source):
    frames = hand["server_frames"]
    opponent = frames[-1].get("bot_hole_cards")
    if not opponent or len(opponent) != 2:
        return
    for decision, frame in zip(hand["decisions"], frames[:-1], strict=True):
        state = decision["information_state"]
        street = state["street"]
        if street == "preflop" or "call" not in state["legal_actions"]:
            continue
        seat = frame["client_pos"]
        shove = decision["stacks_chips"][1 - seat] == 0
        if not shove and street != "river":
            continue
        share, runouts = showdown_share(frame["hole_cards"], frame["board"], opponent)
        bets = decision["street_bets_chips"]
        price = min(decision["stacks_chips"][seat], bets[1 - seat] - bets[seat])
        unmatched = bets[1 - seat] - bets[seat] - price
        ev = (share * (decision["pot_chips"] + price - unmatched) - price) / BIG_BLIND
        yield {
            "source": str(source),
            "hand": hand["hand"],
            "policy_seed": hand["policy_seed"],
            "decision": decision["step"],
            "observation": {
                "information_state": state,
                "action_history": hand["action_history"][:state["history_length"]],
                "hero_cards": frame["hole_cards"],
                "board": frame["board"],
                "pot_bb": decision["pot_chips"] / BIG_BLIND,
                "to_call_bb": price / BIG_BLIND,
            },
            "observed_action": decision["action_kind"],
            "observed_action_probability": decision["selected_action_probability"],
            "target": {
                "revealed_opponent_cards": opponent,
                "facing_shove": shove,
                "runouts": runouts,
                "showdown_share": share,
                "call_ev_vs_fold_bb": ev,
                "best_of_call_or_fold": "call" if ev > 0 else "fold" if ev < 0 else "indifferent",
            },
        }


def export_ledgers(ledgers, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    labels = Counter()
    hands = labeled_hands = 0
    with output.open("x", encoding="utf-8") as destination:
        for ledger in ledgers:
            with ledger.open(encoding="utf-8") as source:
                for line in source:
                    hand = json.loads(line)
                    rows = list(label_hand(hand, ledger))
                    hands += 1
                    labeled_hands += bool(rows)
                    for row in rows:
                        labels[row["target"]["best_of_call_or_fold"]] += 1
                        destination.write(json.dumps(row) + "\n")
    return {"hands": hands, "labeled_hands": labeled_hands, "labels": sum(labels.values()), "by_target": labels}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("ledgers", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps(export_ledgers(args.ledgers, args.output), indent=2))


if __name__ == "__main__":
    main()
