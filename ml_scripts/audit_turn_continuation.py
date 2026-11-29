"""Replay the randomized trial, audit turn attribution and price the frozen policy contrast."""

from collections import Counter
import json

import numpy as np
import torch

from audit_equity_observer import csv_table
from audit_slumbot_pipeline import terminal_payout, verify_policy
from run_turn_continuation import HEAD, MODEL, N, PARENT, SEED, TRIAL, context, eligible, protocol, score, settled_case
from slumbot import BIG_BLIND, information_state, parse_action, to_wire_action
from slumbot_equity_forecast import EquityForecast
from slumbot_turn_archive import write_atomic
from train_raise_control import interval
from train_slumbot_pilot import read_hands
from train_turn_fold import reference, sha
from turn_continuation_policy import CALL, RAISE, checkdown, load_turn_continuation


def block_rate(per_hand):
    if len(per_hand) < 200 or len(per_hand) % 100:
        raise ValueError("Expected at least two complete 100-deal blocks")
    return interval(np.asarray(per_hand).reshape(-1, 100).mean(axis=1) * 100)


@torch.inference_mode()
def audit(directory=TRIAL, head=HEAD, count=N, first_seed=SEED, design=protocol):
    plan = json.loads((directory / "manifest.json").read_bytes())
    if plan != design():
        raise ValueError("Frozen protocol differs")
    hands = read_hands(directory / "hands.jsonl", count, 1, first_seed)
    if len(hands) != count:
        raise ValueError("Incomplete fresh trial")
    parent = reference()
    observer = EquityForecast(json.loads(MODEL.read_bytes()))
    random_policy = load_turn_continuation(parent, head, sha(PARENT), MODEL, exploration=True)
    candidate = load_turn_continuation(parent, head, sha(PARENT), MODEL)
    model = json.loads(head.read_bytes())
    verified = verify_policy(hands, random_policy)
    hand_rows, cases = [], []
    for h in hands:
        trace = h["server_frames"]
        net = terminal_payout(h) / BIG_BLIND
        if net * BIG_BLIND != trace[-1]["winnings"] or trace[-1]["winnings"] != h["winnings_chips"]:
            raise ValueError("Settlement does not reconcile")
        number = h["hand"]
        split = "train" if number <= count * .6 else "validation" if number <= count * .8 else "test"
        hit = None
        for step, (d, f, reply) in enumerate(zip(h["decisions"], trace[:-1], trace[1:], strict=True)):
            state = parse_action(f["action"])
            wire = to_wire_action(state, d["action_kind"])
            if f.get("bot_hole_cards") or d["wire_action"] != wire or not reply["action"].startswith(f["action"] + wire):
                raise ValueError("Wire or pre-settlement card audit failed")
            forecast = observer.predict(state, f["hole_cards"], f["board"])
            if forecast != d["showdown_forecast"]:
                raise ValueError("Forecast differs on replay")
            info = information_state(state, state.actor, f["hole_cards"], f["board"])
            base = parent.action_logits(info).softmax(0)
            pc, pr = float(base[CALL]), float(base[RAISE])
            match = eligible(state, pc, pr)
            recorded = d.get("open_turn_values")
            if match != (recorded is not None):
                raise ValueError("Live and independent eligibility differ")
            if not match:
                continue
            if hit is not None:
                raise ValueError("Repeated intervention in a deal")
            s = context(state, forecast)
            row = settled_case(h, step, {**s, "base_call": pc, "base_raise": pr})
            row.update(hand=number, split=split)
            row.update(score(row, model))
            deployed = candidate.action_logits(info).softmax(0)
            for key in ("sunk", "pot", "equity", "q_call", "q_raise", "base_call", "base_raise"):
                np.testing.assert_allclose(row[key], recorded[key], atol=1e-7)
            np.testing.assert_allclose([row["b_call"], row["b_raise"]], [(pc + pr) / 2] * 2, atol=1e-6)
            np.testing.assert_allclose([float(deployed[CALL]), float(deployed[RAISE])],
                                       [pc - row["delta_raise"], pr + row["delta_raise"]], atol=1e-6)
            if row["move"] == "fold" and row["y"] != 0:
                raise ValueError("Fold reference should be zero")
            if row["reply_to_raise"] == "fold" and row["y"] != s["pot"]:
                raise ValueError("Uncalled raise failed to recover the public pot")
            row["observed_call_bb"] = row["y"] if row["move"] == "call" else None
            row["observed_raise_bb"] = row["y"] if row["move"] == "raise" else None
            cases.append(row)
            hit = row
        hand_rows.append({"hand": number, "seed": h["policy_seed"], "seat": h["position"], "split": split,
                          "net_bb": net, "decisions": len(h["decisions"]), "eligible": int(hit is not None),
                          "move": hit["move"] if hit else "", "dr_bb": hit["dr_bb"] if hit else 0.,
                          "ipw_bb": hit["ipw_bb"] if hit else 0.})
    csv_table(directory / "hands.csv", list(hand_rows[0]), hand_rows)
    csv_table(directory / "cases.csv", list(cases[0]), cases)
    branches = {}
    for a in ("call", "raise", "fold"):
        group = [r for r in cases if r["move"] == a]
        if not group:
            branches[a] = {"n": 0}
            continue
        y = np.array([r["y"] for r in group])
        info = {"n": len(y), "mean_fold_relative_bb": float(y.mean()), "sum_y_bb": float(y.sum()),
                "river_betting": sum(r["river_betting"] for r in group)}
        if a != "fold":
            info["rmse_bb"] = float(np.sqrt(np.mean((y - [r["q_" + a] for r in group]) ** 2)))
            info["checkdown_rmse_bb"] = float(np.sqrt(np.mean((y - [checkdown(r, a) for r in group]) ** 2)))
        branches[a] = info
    summary = {"hands": count, "verified_decisions": verified, "seats": dict(Counter(h["position"] for h in hands)),
               "cases": len(cases), "moves": dict(Counter(r["move"] for r in cases)),
               "raise_responses": dict(Counter(r["reply_to_raise"] for r in cases if r["move"] == "raise")),
               "branches": branches, "expected_switches_vs_parent": sum(abs(r["delta_raise"]) for r in cases),
               "metrics": {k: block_rate([r[k] for r in hand_rows]) for k in ("dr_bb", "ipw_bb", "net_bb")},
               "sha256": {n: sha(directory / n) for n in ("manifest.json", "hands.jsonl", "hands.csv", "cases.csv")}}
    write_atomic(directory / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "sha256"}), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    audit()
