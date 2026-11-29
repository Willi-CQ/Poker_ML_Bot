"""Price a fold before the first postflop decision that can lock in 40 BB."""

import json
from math import sqrt
from statistics import mean, stdev

from scipy.stats import t

from audit_slumbot_pipeline import rate
from evaluate_slumbot import write_json
from slumbot import BIG_BLIND


def register(directory, hands, block_size):
    blocks = hands // block_size
    holdout_blocks = max(1, 3 * blocks // 10)
    design = {
        "hands": hands,
        "holdout_from_hand": hands - holdout_blocks * block_size + 1,
        "rule": "Fold on first postflop wager where both players would have paid at least 20 BB after a call, "
                "the lower investment is currently below 20 BB and hero equity versus uniform legal holdings is at most 50%.",
        "estimator": "paired fold minus actual chip return over all held-out hands",
        "primary_interval": "two-sided 95% Student t over consecutive complete blocks",
    }
    path = directory / "commitment-design.json"
    if path.exists():
        if json.loads(path.read_bytes())["design"] != design:
            raise ValueError("Existing commitment design differs")
        return
    completed = 0
    for ledger in directory.glob("block-*/hands.jsonl"):
        with ledger.open("rb") as stream:
            completed += sum(line.endswith(b"\n") for line in stream)
    write_json(path, {"design": design, "completed_hands_at_registration": completed,
                      "registered_before_holdout": completed < design["holdout_from_hand"]}, "x")


def can_cross(state, hero, price):
    threshold = 20 * BIG_BLIND
    return (state.street > 0 and price > 0 and min(state.spent) < threshold
            and min(state.spent[hero] + price, state.spent[1 - hero]) >= threshold)


def describe(rows, block_size):
    values, spots = [], []
    for row in rows:
        spot = row["commitment"]
        fold = spot is not None and spot["uniform_equity"] <= 0.5
        values.append(spot["fold_minus_played"] if fold else 0.)
        if fold:
            spots.append(spot)
    result = rate(values)
    blocks = [mean(values[i:i+block_size]) * 100 / BIG_BLIND for i in range(0, len(values), block_size)]
    if len(blocks) >= 2:
        margin = t.ppf(.975, len(blocks) - 1) * stdev(blocks) / sqrt(len(blocks))
        result["block_ci95"] = [result["bb100"] - margin, result["bb100"] + margin]
    details = {}
    for key in ("street", "move"):
        details[key] = {}
        for spot in spots:
            group = details[key].setdefault(spot[key], {"spots": 0, "fold_minus_played_bb": 0.})
            group["spots"] += 1
            group["fold_minus_played_bb"] += spot["fold_minus_played"] / BIG_BLIND
    ordered = sorted(spots, key=lambda s: s["fold_minus_played"])
    result.update({
        "target_spots": len(spots),
        "all_crossing_opportunities": sum(row["commitment"] is not None for row in rows),
        "breakdown": details,
        "largest_saving_from_fold": [s for s in reversed(ordered) if s["fold_minus_played"] > 0][:2],
        "largest_cost_of_fold": [s for s in ordered if s["fold_minus_played"] < 0][:2],
    })
    return result


def evaluate(rows, registration, block_size):
    cutoff = registration["design"]["holdout_from_hand"] - 1
    if len(rows) != registration["design"]["hands"] or cutoff % block_size:
        raise ValueError("Commitment holdout does not match the data")
    return {"registration": registration, "earlier": describe(rows[:cutoff], block_size),
            "holdout": describe(rows[cutoff:], block_size)}
