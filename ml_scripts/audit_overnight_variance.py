"""Retrospective starting-card control variate fitted on the 10k source and evaluated on the 6k trial."""

from collections import Counter
from itertools import combinations
import json

import numpy as np

from audit_overnight_confirmation import interval
from decisions import starting_hand_details
from run_overnight_confirmation import BLOCK, N, SEED, TRIAL
from run_river_consistency import N as FIT_N, SEED as FIT_SEED, TRIAL as FIT_TRIAL, records, sha
from slumbot import BIG_BLIND, POSITIONS, decode_card
from slumbot_call_fold import DECK
from slumbot_turn_archive import write_atomic


RIDGE = 50.
OUTPUT = TRIAL.parent / "overnight-repair-5200000" / "card-control.json"
FIT_SUMMARY_SHA = "2f86b9a6c5350f0e0af722c07b0ba85a8040e49b63b1fb752fcf7494ba72ec6f"
TRIAL_SUMMARY_SHA = "fa8565c697e005c63664065afbdd927c3e4605cf764532bff06c7e54e2630626"


def starting_class(cards):
    return starting_hand_details([decode_card(c) for c in cards])[0]


def read_deals(directory, expected, first_seed, summary_sha, class_index):
    if sha(directory/"summary.json") != summary_sha:
        raise ValueError(f"Unexpected sealed summary for {directory.name}")
    summary = json.loads((directory/"summary.json").read_bytes())
    paths = sorted(directory.glob("hands-*.jsonl.gz"))
    checksums = {p.name: sha(p) for p in paths + [directory/"manifest.json", directory/"blocks.csv"]}
    ledger_names = {name for name in summary["sha256"] if name.endswith(".jsonl.gz")}
    if {p.name for p in paths} != ledger_names or any(summary["sha256"][n] != v for n,v in checksums.items()):
        raise ValueError(f"Archived inputs differ for {directory.name}")
    cash, classes, seats, arms = [], [], [], []
    for i, h in enumerate(records(directory), 1):
        hero = h["hole_cards"]
        other = h["server_frames"][-1]["bot_hole_cards"]
        if ((h["hand"], h["policy_seed"]) != (i, first_seed+i-1)
                or len(set(hero + other)) != 4 or len(hero) != 2 or len(other) != 2
                or h["position"] not in POSITIONS):
            raise ValueError(f"Unexpected hand sequence, seat or final card reveal in hand {i}")
        classes.append([class_index[starting_class(cards)] for cards in (hero, other)])
        cash.append(h["winnings_chips"]/BIG_BLIND)
        seats.append(h["position"])
        arms.append(h.get("arm", "parent"))
    if len(cash) != expected or len(cash) != summary["hands"]:
        raise ValueError(f"Incomplete {directory.name} sample")
    return (np.array(cash), np.array(classes), np.array(seats), np.array(arms),
            {"directory": directory.name, "deals": expected, "first_seed": first_seed,
             "sha256": {**checksums, "summary.json": summary_sha}})


def fit_seat(target, card_classes, mass):
    """L2-regularised additive class values on seat-centred BB returns, followed by exact deck centring."""
    k = len(mass)
    design = np.zeros((len(target), 2*k))
    rows = np.arange(len(target))
    design[rows, card_classes[:, 0]] = 1.
    design[rows, k + card_classes[:, 1]] = 1.
    w = np.linalg.solve(design.T @ design + RIDGE*np.eye(2*k), design.T @ (target-target.mean()))
    hero, other = w[:k], w[k:]
    centered = np.array([hero - hero@mass, other - other@mass])
    np.testing.assert_allclose(centered @ mass, [0., 0.], atol=1e-12)
    return centered


def block_rates(returns, seats, arms):
    groups = np.arange(len(returns))//BLOCK
    rates = {a: [] for a in ("parent", "penalty")}
    for b in range(N//BLOCK):
        for arm in rates:
            by_seat = [returns[(groups==b) & (arms==arm) & (seats==s)] for s in POSITIONS]
            if any(len(g)==0 for g in by_seat):
                raise ValueError(f"Empty seat cell in {arm}, block {b+1}")
            rates[arm].append(float(50*sum(np.mean(g) for g in by_seat)))
    diff = np.array(rates["penalty"]) - rates["parent"]
    return {"arm_means_bb100": {a: float(np.mean(v)) for a,v in rates.items()},
            "contrast": interval(diff), "block_sd_bb100": float(diff.std(ddof=1))}, diff


def audit():
    possible = Counter(starting_class(pair) for pair in combinations(DECK, 2))
    names = sorted(possible)
    if len(names) != 169 or sum(possible.values()) != 1326:
        raise ValueError("Unexpected starting-card distribution")
    index = {name: i for i,name in enumerate(names)}
    counts = np.array([possible[n] for n in names])
    mass = counts/counts.sum()
    fit_y, fit_x, fit_seats, fit_arms, fit_input = read_deals(FIT_TRIAL, FIT_N, FIT_SEED, FIT_SUMMARY_SHA, index)
    if set(fit_arms) != {"parent"}:
        raise ValueError("Unexpected training policy")
    weights = {s: fit_seat(fit_y[fit_seats==s], fit_x[fit_seats==s], mass) for s in POSITIONS}

    # Evaluation outcomes were never used for fitting the control or selecting its coefficient.
    y, x, seats, arms, fresh_input = read_deals(TRIAL, N, SEED, TRIAL_SUMMARY_SHA, index)
    if set(arms) != {"penalty", "parent"}:
        raise ValueError("Unexpected fresh trial arms")
    control = np.empty(len(y))
    for s in POSITIONS:
        seat_rows = seats == s
        hero, other = x[seat_rows].T
        control[seat_rows] = weights[s][0, hero] + weights[s][1, other]
    raw, raw_blocks = block_rates(y, seats, arms)
    adjusted, adjusted_blocks = block_rates(y-control, seats, arms)
    sealed_blocks = np.genfromtxt(TRIAL/"blocks.csv", delimiter=",", names=True)
    np.testing.assert_allclose(raw_blocks, sealed_blocks["penalty"]-sealed_blocks["parent"], atol=1e-9, rtol=0.)
    report = {
        "design": "Retrospective method check; only the sealed 10000-deal training ledger and distinct "
                  "6000-deal randomized confirmation were used. The original primary endpoint is unchanged.",
        "sources": {"training": fit_input, "evaluation": fresh_input},
        "fit": "Each seat separately: minimise sum of squared residuals on net BB minus the training seat mean, "
               "using two 169-class one-hot vectors (hero and opponent) and lambda times the sum of squared weights.",
        "ridge_lambda": RIDGE, "classes": names, "multiplicities_of_1326": counts.tolist(),
        "centered_weights_bb": {s: dict(zip(("hero", "opponent"), w.tolist(), strict=True)) for s,w in weights.items()},
        "zero_expectation": "Given the seat, each player's initial two cards have a uniform marginal over "
                            "1326 combinations. Each set of class coefficients is centred under that exact marginal. "
                            "Linearity gives E[hero weight + opponent weight | seat, arm]=0 under the "
                            "seat-only randomized assignment; the two holdings need not be independent. "
                            "Opponent cards are retrospective reveals on every deal, including folds.",
        "expected_control_bb_by_seat": {s: float((w@mass).sum()) for s,w in weights.items()},
        "estimator": "Actual net BB minus the centred control, coefficient one. Within each 120-deal block "
                     "average both seats equally per arm. Use a two-sided t49 interval for the mean of the 50 "
                     "penalty-minus-parent block contrasts, in BB per 100 hands played by each policy.",
        "raw": raw, "adjusted": adjusted,
        "adjusted_to_raw_variance_ratio": (adjusted["block_sd_bb100"]/raw["block_sd_bb100"])**2,
        "blocks": [{"block": i+1, "raw_bb100": float(x), "adjusted_bb100": float(z)}
                   for i,(x,z) in enumerate(zip(raw_blocks, adjusted_blocks, strict=True))],
    }
    write_atomic(OUTPUT, report)
    print(json.dumps({"raw": raw, "adjusted": adjusted, "output_sha256": sha(OUTPUT)}))


if __name__ == "__main__":
    audit()
