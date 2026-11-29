"""Fit open-turn continuation values under Raise-Control and collect the randomized confirmation."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch

from audit_equity_observer import csv_table
from audit_slumbot_pipeline import terminal_payout
from evaluate_slumbot import SlumbotClient, play
from run_equity_observer import MODEL, TRIAL as OBSERVER_TRIAL, freeze, read_jsonl
from slumbot import BIG_BLIND, parse_action
from slumbot_equity_forecast import EquityForecast, add_observations
from slumbot_turn_archive import TRIAL as PRIOR_TRIAL, parent_arms
from train_slumbot_pilot import read_hands
from train_turn_fold import EVAL, PARENT, reference, sha
from turn_continuation_policy import (CAP, FEATURES, FORMAT, MIN_PROB, RIDGE, TEMPERATURE, checkdown,
                                      context, design, eligible, load_turn_continuation, shift, values)

FIT = EVAL / "turn-continuation-4400000"
TRIAL = EVAL / "turn-continuation-trial-4500000"
HEAD = FIT / "candidate.json"
N, SEED = 2000, 4500000


def exclude_source(model, hands):
    """Remove all selected hands from this source before reconstructing their range features."""
    removed = defaultdict(dict)
    for h in hands:
        add_observations(removed, h)
    local = deepcopy(model)
    for ctx, cells in removed.items():
        for bucket, counts in cells.items():
            remaining = np.array(local["counts"][ctx][bucket]) - counts
            if np.min(remaining) < 0:
                raise ValueError("Source exclusion exceeds archived observations")
            if remaining.sum():
                local["counts"][ctx][bucket] = remaining.tolist()
            else:
                del local["counts"][ctx][bucket]
        if not local["counts"][ctx]:
            del local["counts"][ctx]
    return EquityForecast(local)


def settled_case(h, step, s):
    net = terminal_payout(h) / BIG_BLIND
    if net != h["winnings_chips"] / BIG_BLIND:
        raise ValueError("Settlement differs from independent chip audit")
    frame, d = h["server_frames"][step], h["decisions"][step]
    state = parse_action(frame["action"])
    move = d["action_kind"]
    rest = h["action_history"][len(state.history) + 1:]
    reply = rest[0]["action_kind"] if move == "raise" else ""
    if move == "raise" and (rest[0]["street"] != "turn" or rest[0]["position"] == h["position"]):
        raise ValueError("Missing immediate opponent response to raise")
    return {**s, "seed": h["policy_seed"], "step": step, "history": frame["action"],
            "hero": " ".join(frame["hole_cards"]), "board": " ".join(frame["board"]),
            "move": move, "net": net, "y": net + s["sunk"], "reply_to_raise": reply,
            "river_betting": int(any(a["street"] == "river" for a in rest)),
            "b_call": d["action_probabilities"]["call"], "b_raise": d["action_probabilities"]["raise"]}


def historical_case(h, observer):
    for step, (d, f) in enumerate(zip(h["decisions"], h["server_frames"][:-1], strict=True)):
        if d["information_state"]["street"] != "turn" or "call" not in d["information_state"]["legal_actions"]:
            continue
        state = parse_action(f["action"])
        pc, pr = (d["action_probabilities"][a] for a in ("call", "raise"))
        if not eligible(state, pc, pr):
            return None
        s = context(state, observer.predict(state, f["hole_cards"], f["board"]))
        return settled_case(h, step, {**s, "base_call": pc, "base_raise": pr})
    return None


def score(row, model):
    q = values(row, model)
    delta = shift(row["base_call"], row["base_raise"], q)
    correction = raw = 0.
    a = row["move"]
    if a in ("call", "raise"):
        sign = 1 if a == "raise" else -1
        correction = sign * (row["y"] - q[a]) / row["b_" + a]
        raw = sign * row["y"] / row["b_" + a]
    return {"q_call": q["call"], "q_raise": q["raise"], "delta_raise": delta,
            "dr_bb": delta * (q["raise"] - q["call"] + correction), "ipw_bb": delta * raw}


def train():
    model = json.loads(MODEL.read_bytes())
    sources = {**parent_arms(), PRIOR_TRIAL.name: None, OBSERVER_TRIAL.name: None}
    rows, provenance, seen = [], {}, set()
    for name, arm in sources.items():
        folder = EVAL / name
        path = folder / "hands.jsonl"
        digest = json.loads((folder / "summary.json").read_bytes())["sha256"]["hands.jsonl"]
        if sha(path) != digest:
            raise ValueError("Historical ledger hash mismatch")
        if arm is None and json.loads((folder / "manifest.json").read_bytes())["parent_sha256"] != sha(PARENT):
            raise ValueError("Incorrect reference policy")
        hands = [h for h in read_jsonl(path) if arm is None or h["policy_variant"] == arm]
        split = "validation" if name == OBSERVER_TRIAL.name else "train"
        if split == "train" and digest not in model["source_sha256"].values():
            raise ValueError("Cannot subtract source from the range fit")
        observer = exclude_source(model, hands) if split == "train" else EquityForecast(model)
        for h in hands:
            seed = h["policy_seed"]
            if seed in seen or seed >= SEED:
                raise ValueError("Duplicate or future hand")
            seen.add(seed)
            row = historical_case(h, observer)
            if row is not None:
                rows.append({**row, "split": split, "source": name})
        provenance[name] = {"hands": len(hands), "split": split, "sha256": digest, "arm": arm}
    totals = Counter()
    for source in provenance.values():
        totals[source["split"]] += source["hands"]
    if totals != {"train": 10000, "validation": 1000}:
        raise ValueError("Unexpected historical population")
    coef, fits = {}, {}
    for a in ("call", "raise"):
        sample = [r for r in rows if r["split"] == "train" and r["move"] == a]
        x = np.array([design(r) for r in sample])
        y = np.array([r["y"] - checkdown(r, a) for r in sample])
        w = np.array([1 / r["b_" + a] for r in sample])
        w /= w.mean()
        coef[a] = np.linalg.solve(x.T @ (w[:, None] * x) + RIDGE * np.eye(x.shape[1]), x.T @ (w * y)).tolist()
        fits[a] = {"rows": len(w), "ess": float(w.sum() ** 2 / (w @ w))}
    FIT.mkdir(exist_ok=True)
    csv_table(FIT / "historical-cases.csv", list(rows[0]), rows)
    head = {"format": FORMAT, "parent_sha256": sha(PARENT), "range_sha256": sha(MODEL), "features": list(FEATURES),
            "coef": coef, "ridge": RIDGE, "min_probability": MIN_PROB, "cap": CAP, "temperature_bb": TEMPERATURE,
            "fits": fits, "sources": provenance, "historical_cases_sha256": sha(FIT / "historical-cases.csv")}
    freeze(HEAD, head)
    checks = {}
    for split, n in totals.items():
        part = [r for r in rows if r["split"] == split]
        checks[split] = {"hands": n, "cases": len(part), "moves": dict(Counter(r["move"] for r in part)),
                         "dr_bb100": 100 / n * sum(score(r, head)["dr_bb"] for r in part)}
    freeze(FIT / "historical-checks.json", checks)
    print(json.dumps({"fits": fits, "historical": checks}), flush=True)


def protocol():
    return {"hands": N, "first_seed": SEED, "candidate_sha256": sha(HEAD), "parent_sha256": sha(PARENT),
            "range_sha256": sha(MODEL), "policy_code_sha256": sha(Path(__file__).with_name("turn_continuation_policy.py")),
            "eligibility": "First turn wager faced, call price >= 2 BB, legal non-all-in minraise, both parent action probabilities >= 0.05.",
            "behaviour": "Preserve fold. Randomize remaining probability equally to call or minimum raise at this one decision. Parent thereafter.",
            "primary": "Frozen candidate minus Raise-Control in BB per 100 all deals, augmented inverse-propensity score, 20 consecutive blocks of 100, two-sided t19.",
            "secondary": "Unadjusted inverse probability check, action-specific return, minraise replies, prediction error against checkdown proxy and observed bankroll.",
            "split": "Chronological 60/20/20 for future training; study frozen before new deals."}


def live(directory=TRIAL, head=HEAD, count=N, seed=SEED, design=protocol):
    base = reference()
    observer = EquityForecast(json.loads(MODEL.read_bytes()))
    behaviour = load_turn_continuation(base, head, sha(PARENT), MODEL, exploration=True)
    directory.mkdir(exist_ok=True)
    freeze(directory / "manifest.json", design())
    path = directory / "hands.jsonl"
    existing = read_hands(path, count, 1, seed)
    client = SlumbotClient(.20)
    try:
        with path.open("a", encoding="utf8") as stream:
            for i in range(len(existing), count):
                h = play(client, behaviour, i + 1, seed + i, observer)
                stream.write(json.dumps(h, allow_nan=False) + "\n")
                stream.flush()
                if (i + 1) % 100 == 0:
                    print(f"{i + 1}/{count} settled", flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "live", "audit", "explain"))
    parser.add_argument("--hand", type=int, default=1)
    args = parser.parse_args()
    command = args.command
    torch.set_num_threads(1)
    if command == "train":
        train()
    elif command == "live":
        live()
    elif command == "explain":
        from run_equity_observer import explain
        explain(args.hand, TRIAL / "hands.jsonl")
    else:
        from audit_turn_continuation import audit
        audit()
