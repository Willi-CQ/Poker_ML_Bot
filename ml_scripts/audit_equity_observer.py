"""Post-settlement targets and an audit of the probabilities that were transmitted live."""

from collections import Counter
import csv
from functools import lru_cache
from itertools import combinations
import json

import numpy as np

from audit_slumbot_pipeline import terminal_payout, verify_policy
from decisions import ACTIONS, STREETS, starting_hand_details
from run_equity_observer import MODEL, N, SEED, TRIAL, protocol
from slumbot_equity_forecast import OUTCOMES, EquityForecast, as_probs, card_ids, result, rng_for
from slumbot import BIG_BLIND, decode_card, parse_action, to_wire_action
from slumbot_turn_archive import write_atomic
from train_slumbot_pilot import read_hands
from train_turn_fold import reference, sha
from turn_pressure import spot


@lru_cache(maxsize=32)
def revealed_target(seed, hero, other, board):
    """Expected showdown label given both revealed holdings and the board at decision time."""
    needed = 5 - len(board)
    pool = sorted(set(range(52)) - set((*hero, *other, *board)))
    if len(pool) != 48 - len(board):
        raise ValueError("Repeated cards in label")
    if not board:
        rng = rng_for("revealed-target", seed, hero, other)
        draws = (rng.sample(pool, needed) for _ in range(1024))
    else:
        draws = combinations(pool, needed)
    counts = np.zeros(3)
    for draw in draws:
        counts[result(hero, other, (*board, *draw))] += 1
    return as_probs(counts / counts.sum())


def brier(p, target):
    return 1 + sum(p[k] ** 2 - 2 * p[k] * target[k] for k in OUTCOMES)


def bootstrap(rows, key, group_size=100):
    totals = np.zeros((N // group_size, 2))
    for r in rows:
        block = (r["hand"] - 1) // group_size
        totals[block] += (r[key], 1)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(totals), size=(4000, len(totals)))
    summed = totals[draws].sum(axis=1)
    samples = summed[summed[:, 1] > 0]
    if not len(samples):
        return None
    return {"mean": float(totals[:, 0].sum() / totals[:, 1].sum()),
            "ci95": np.quantile(samples[:, 0] / samples[:, 1], [.025, .975]).tolist()}


def csv_table(path, fields, rows):
    tmp = path.with_suffix(".partial")
    with tmp.open("w", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def audit():
    if json.loads((TRIAL / "manifest.json").read_bytes()) != protocol():
        raise ValueError("Forecast protocol or frozen model differs")
    hands = read_hands(TRIAL / "hands.jsonl", N, 1, SEED)
    if len(hands) != N:
        raise ValueError("Incomplete prospective run")
    verified = verify_policy(hands, reference())
    observer = EquityForecast(json.loads(MODEL.read_bytes()))
    rows, hand_rows = [], []
    for h in hands:
        seed, number = h["policy_seed"], h["hand"]
        last = h["server_frames"][-1]
        if terminal_payout(h) != h["winnings_chips"] or last["winnings"] != h["winnings_chips"]:
            raise ValueError("Settlement mismatch")
        revealed = tuple(sorted(card_ids(last["bot_hole_cards"])))
        hero = tuple(sorted(card_ids(h["hole_cards"])))
        is_showdown = parse_action(last["action"]).folded is None
        actual = OUTCOMES[result(hero, revealed, card_ids(last["board"]))] if is_showdown else ""
        hand_class = starting_hand_details([decode_card(c) for c in h["hole_cards"]])[0]
        first_turn = spot(h)
        focal = (first_turn and first_turn["move"] == "raise" and first_turn["state"][2]
                 and first_turn["state"][1] >= .25 - 1e-9 and .35 <= first_turn["state"][0] < .60)
        hand_rows.append({"hand": number, "seed": seed, "seat": h["position"], "starting_class": hand_class,
                          "net_bb": h["winnings_chips"] / BIG_BLIND, "decisions": len(h["decisions"]),
                          "showdown": int(is_showdown), "focal_reraise": int(bool(focal))})
        for i, (d, frame, reply) in enumerate(zip(h["decisions"], h["server_frames"][:-1], h["server_frames"][1:], strict=True)):
            state = parse_action(frame["action"])
            action = d["action_kind"]
            wire = to_wire_action(state, action)
            if (last["hole_cards"] != frame["hole_cards"] or frame.get("bot_hole_cards") or d["step"] != i
                    or not reply["action"].startswith(frame["action"] + wire) or d["wire_action"] != wire):
                raise ValueError("Public action transcript differs")
            forecast = d["showdown_forecast"]
            if forecast != observer.predict(state, frame["hole_cards"], frame["board"]):
                raise ValueError("Forecast replay differs")
            target = revealed_target(seed, hero, revealed, card_ids(frame["board"]))
            row = {"hand": number, "seed": seed, "step": i, "street": STREETS[state.street],
                   "seat": h["position"], "hero": " ".join(frame["hole_cards"]), "board": " ".join(frame["board"]),
                   "history": frame["action"], "move": action, "wire": wire, "legal": " ".join(state.legal_actions()),
                   "starting_class": hand_class, "showdown_outcome": actual,
                   "split": "train" if number <= 600 else "validation" if number <= 800 else "test",
                   **{k: v for k, v in forecast.items() if k not in ("uniform", "slumbot")}}
            row.update({"p_" + a: d["action_probabilities"][a] for a in ACTIONS})
            for model in ("uniform", "slumbot"):
                row.update({model + "_" + k: v for k, v in forecast[model].items()})
                row[model + "_brier"] = brier(forecast[model], target)
            row.update({"label_" + k: v for k, v in target.items()})
            row["brier_difference"] = row["slumbot_brier"] - row["uniform_brier"]
            row["oracle_call_minus_fold_bb"] = (target["equity"] * (forecast["pot_bb"] + forecast["call_bb"])
                                                 - forecast["call_bb"] if forecast["closing_call"] else None)
            rows.append(row)
    assert verified == len(rows)
    csv_table(TRIAL / "hands.csv", list(hand_rows[0]), hand_rows)
    csv_table(TRIAL / "decisions.csv", list(rows[0]), rows)
    rewards = [{**r, "reward_fold_bb": 0., "reward_call_bb": r["call_minus_fold_bb"],
                "teacher_prefers": "call" if r["call_minus_fold_bb"] > 0 else "fold" if r["call_minus_fold_bb"] < 0 else "equal"}
               for r in rows if r["closing_call"]]
    if rewards:
        csv_table(TRIAL / "engine-rewards.csv", list(rewards[0]), rewards)
    by_street = {}
    for street in ("all", *STREETS):
        group = rows if street == "all" else [r for r in rows if r["street"] == street]
        by_street[street] = {"decisions": len(group), "hands": len(set(r["hand"] for r in group)),
                            "uniform": bootstrap(group, "uniform_brier"), "slumbot": bootstrap(group, "slumbot_brier"),
                            "difference": bootstrap(group, "brier_difference")}
    summary = {"hands": len(hands), "seats": dict(Counter(h["position"] for h in hands)),
               "verified_decisions": verified, "unique_classes": len(set(h["starting_class"] for h in hand_rows)),
               "focal_reraises": sum(h["focal_reraise"] for h in hand_rows), "showdowns": sum(h["showdown"] for h in hand_rows),
               "closing_rows": len(rewards), "closing_by_street": dict(Counter(r["street"] for r in rewards)),
               "actual_bb100": 100 * sum(h["net_bb"] for h in hand_rows) / N, "brier": by_street,
               "sha256": {n: sha(TRIAL / n) for n in ("manifest.json", "hands.jsonl", "hands.csv", "decisions.csv")}}
    if rewards:
        summary["sha256"]["engine-rewards.csv"] = sha(TRIAL / "engine-rewards.csv")
    write_atomic(TRIAL / "summary.json", summary)
    print(json.dumps(summary), flush=True)
