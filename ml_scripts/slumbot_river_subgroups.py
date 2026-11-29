"""Chronological holdout for public filters on small river minimum raises."""

import json
from math import sqrt
from statistics import mean, stdev

from scipy.stats import t

from audit_slumbot_pipeline import rate
from evaluate_slumbot import write_json
from slumbot import BIG_BLIND


PREDICATES = (
    "strength_weak", "strength_middle", "strength_strong", "strength_weak_or_middle",
    "button", "big_blind", "facing_bet", "facing_raise",
    "preflop_reraised", "preflop_not_reraised",
    "price_at_most_2bb", "price_above_2bb", "current_pot_ge20bb", "current_pot_lt20bb",
)
MIN_RAISES = 25


def public_tags(strength, seat, previous_move, preflop_raises, price, pot):
    tags = {"strength_"+strength, "button" if seat == 1 else "big_blind",
            "facing_"+previous_move,
            "preflop_reraised" if preflop_raises >= 2 else "preflop_not_reraised",
            "price_at_most_2bb" if price <= 2*BIG_BLIND else "price_above_2bb",
            "current_pot_ge20bb" if pot >= 20*BIG_BLIND else "current_pot_lt20bb"}
    if strength != "strong":
        tags.add("strength_weak_or_middle")
    return tags


def design(total):
    return {"total_hands":total,"discovery_hands":total//2,"confirmation_hands":total//2,
            "predicates":list(PREDICATES),"minimum_actual_raises_in_each_discovery_group":MIN_RAISES,
            "range":"first legally raisable river price strictly below 10 BB",
            "strength":"equity against uniform legal river holdings; weak <.2, middle .2 through .8, strong >.8",
            "selection":"largest lower pointwise hand-level 95% bound for selective Call minus blanket Call",
            "holdout":"one frozen predicate, compared with both original play and blanket Call; two simultaneous block intervals"}


def register(directory, total):
    path = directory/"river-subgroup-design.json"
    expected = design(total)
    if path.exists():
        saved = json.loads(path.read_bytes())
        if saved["design"] != expected:
            raise ValueError("Existing subgroup design differs")
        return
    completed = 0
    for file in directory.glob("block-*/hands.jsonl"):
        with file.open("rb") as ledger:
            completed += sum(line.endswith(b"\n") for line in ledger)
    write_json(path,{"design":expected, "completed_hands_at_registration":completed,
                     "registered_before_holdout":completed < total//2},"x")


def differences(rows, predicate):
    selective, incremental = [], []
    included = excluded = 0
    for h in rows:
        spot = h["first_raises"].get("lt10bb")
        blanket = spot["delta"] if spot else 0.
        use = spot is not None and predicate in spot["tags"]
        selected = blanket if use else 0.
        selective.append(selected)
        incremental.append(selected-blanket)
        if spot and spot["move"] == "raise":
            included += int(use)
            excluded += int(not use)
    return selective, incremental, included, excluded


def holdout_effect(chips, block_size):
    result = rate(chips)
    blocks = [mean(chips[i:i+block_size])*100/BIG_BLIND for i in range(0,len(chips),block_size)]
    if len(blocks) >= 2:
        margin = t.ppf(1-.05/4, len(blocks)-1)*stdev(blocks)/sqrt(len(blocks))
        result["simultaneous_block_interval"] = [result["bb100"]-margin, result["bb100"]+margin]
    return result


def select(discovery):
    stats = {}
    for key in PREDICATES:
        _, delta, included, excluded = differences(discovery,key)
        if min(included, excluded) >= MIN_RAISES:
            stats[key] = {**rate(delta), "included_raises":included, "excluded_raises":excluded}
    selected = max(stats,key=lambda key:stats[key]["ci95"][0]) if stats else None
    return {"selected":selected,"discovery_gain_over_blanket":stats}


def evaluate(rows, block_size, registration):
    midpoint = len(rows)//2
    holdout = rows[midpoint:]
    result = {"design":design(len(rows)), "registration":registration, **select(rows[:midpoint])}
    selected = result["selected"]
    if selected:
        change, increment, included, excluded = differences(holdout,selected)
        result.update({"holdout_included_raises":included,"holdout_excluded_raises":excluded,
                       "holdout_vs_played":holdout_effect(change,block_size),
                       "holdout_vs_blanket_call":holdout_effect(increment,block_size)})
    return result
