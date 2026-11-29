"""One public, diagnostic-only fixture per starting class and street, including undealt classes."""

from collections import Counter, defaultdict
from itertools import combinations
import csv
import json

import torch

from audit_equity_observer import csv_table
from decisions import ACTIONS, STREETS, starting_hand_details
from run_equity_observer import FIT, MODEL, TRIAL
from slumbot import BOARD_COUNTS, decode_card, information_state, parse_action
from slumbot_call_fold import DECK
from slumbot_equity_forecast import EquityForecast, rng_for
from train_turn_fold import reference


@torch.inference_mode()
def coverage():
    observer, policy = EquityForecast(json.loads(MODEL.read_bytes())), reference()
    groups = defaultdict(list)
    for pair in combinations(DECK, 2):
        name = starting_hand_details([decode_card(c) for c in pair])[0]
        groups[name].append(pair)
    with (TRIAL / "hands.csv").open(encoding="utf8") as f:
        live = Counter(r["starting_class"] for r in csv.DictReader(f))
    assert len(groups) == 169 and sum(live.values()) == 1000
    histories = ("b300", "b300c/b400", "b300c/kk/kb600b1800", "b300c/kk/kk/b600")
    rows = []
    for name, pairs in sorted(groups.items()):
        for street, history in enumerate(histories):
            rng = rng_for("all-starting-classes", name, street)
            hero = rng.choice(pairs)
            board = rng.sample([c for c in DECK if c not in hero], BOARD_COUNTS[street])
            state = parse_action(history)
            assert state.street == street
            p = observer.predict(state, hero, board)
            info = information_state(state, state.actor, list(hero), board)
            probs = policy.action_logits(info).softmax(0).tolist()
            row = {"starting_class": name, "live_deals": live[name], "street": STREETS[street],
                   "hero": " ".join(hero), "board": " ".join(board), "history": history,
                   "uniform_win": p["uniform"]["win"], "range_win": p["slumbot"]["win"],
                   "range_tie": p["slumbot"]["tie"], "range_equity": p["slumbot"]["equity"],
                   "call_bb": p["call_bb"], "pot_bb": p["pot_bb"], "call_minus_fold_bb": p["call_minus_fold_bb"]}
            row.update({"p_" + a: probs[i] for i, a in enumerate(ACTIONS)})
            rows.append(row)
    csv_table(TRIAL / "class-fixtures.csv", list(rows[0]), rows)
    print(f"{len(rows)} synthetic fixtures; absent live classes: {', '.join(sorted(set(groups) - live.keys()))}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    coverage()
