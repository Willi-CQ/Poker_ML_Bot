"""Replay the on-policy pilot and estimate the incremental effect of its turn adjustment."""

from collections import Counter
import json
import math

import numpy as np
import torch

from audit_call_calibration import river_followups
from audit_equity_observer import csv_table
from audit_slumbot_pipeline import terminal_payout, verify_policy
from run_small_pot_pilot import HEAD, MODEL, N, PARENT, SEED, SPEC, TRIAL, design
from run_turn_continuation import settled_case
from slumbot import BIG_BLIND, information_state, parse_action, to_wire_action
from slumbot_turn_archive import write_atomic
from small_pot_turn import POT_LIMIT, load_continuation_head
from train_raise_control import interval
from train_slumbot_pilot import read_hands
from train_turn_fold import reference, sha


def contrast_unit(row, q):
    gap = q["q_raise"] - q["q_call"]
    a = row["move"]
    if a in ("call", "raise"):
        sign = 1 if a == "raise" else -1
        gap += sign * (row["y"] - q["q_" + a]) / row["b_" + a]
    return gap


@torch.inference_mode()
def audit():
    hands = read_hands(TRIAL / "hands.jsonl", N, 1, SEED)
    if len(hands) != N or json.loads((TRIAL / "manifest.json").read_bytes()) != design():
        raise ValueError("Incomplete pilot or changed protocol")
    parent = reference()
    candidate, old = (load_continuation_head(parent, path, sha(PARENT), MODEL) for path in (SPEC, HEAD))
    verified = verify_policy(hands, candidate)
    rows, cases = [], []
    for h in hands:
        net = terminal_payout(h)
        if net != h["winnings_chips"] or net != h["server_frames"][-1]["winnings"]:
            raise ValueError("Independent payout mismatch")
        hit = None
        for j, (d, frame, reply) in enumerate(zip(h["decisions"], h["server_frames"][:-1], h["server_frames"][1:], strict=True)):
            state = parse_action(frame["action"])
            wire = to_wire_action(state, d["action_kind"])
            if wire != d["wire_action"] or not reply["action"].startswith(frame["action"]+wire) or frame.get("bot_hole_cards"):
                raise ValueError("Wire action or public-card boundary mismatch")
            forecast = candidate.observer.predict(state, frame["hole_cards"], frame["board"])
            if forecast != d["showdown_forecast"]:
                raise ValueError("Showdown forecast mismatch")
            if state.street != 2:
                if d.get("open_turn_values") is not None:
                    raise ValueError("Unexpected continuation outside turn")
                continue
            info = information_state(state, state.actor, frame["hole_cards"], frame["board"])
            candidate.action_logits(info)
            q = candidate.last
            if q != d.get("open_turn_values"):
                raise ValueError("Continuation prediction or eligibility mismatch")
            if q is None:
                continue
            if hit is not None:
                raise ValueError("More than one intervention per hand")
            old.action_logits(info)
            prev = old.last
            row = settled_case(h, j, q)
            np.testing.assert_allclose([row["b_call"], row["b_raise"]], [q["candidate_call"], q["candidate_raise"]], atol=1e-6)
            if q["pot"] >= POT_LIMIT and prev != q:
                raise ValueError("Small-pot correction changed an unsupported pot")
            gap = contrast_unit(row, q)
            rdiff = q["candidate_raise"] - prev["candidate_raise"]
            hit = {"hand": h["hand"], "move": row["move"], "pot": q["pot"], "price": q["price"], "y": row["y"],
                   "old_q_call": prev["q_call"], "new_q_call": q["q_call"], "q_raise": q["q_raise"],
                   "base_raise": q["base_raise"], "old_raise": prev["candidate_raise"], "new_raise": q["candidate_raise"],
                   "b_call": row["b_call"], "b_raise": row["b_raise"], "vs_old": rdiff * gap,
                   "vs_parent": (q["candidate_raise"] - q["base_raise"]) * gap}
            cases.append(hit)
        rows.append({"hand": h["hand"], "seed": h["policy_seed"], "seat": h["position"], "net_bb": net / BIG_BLIND,
                     "vs_old": hit["vs_old"] if hit else 0., "vs_parent": hit["vs_parent"] if hit else 0.})
    fields = ("hand","move","pot","price","y","old_q_call","new_q_call","q_raise","base_raise","old_raise","new_raise",
              "b_call","b_raise","vs_old","vs_parent")
    csv_table(TRIAL / "cases.csv", fields, cases)
    csv_table(TRIAL / "hands.csv", list(rows[0]), rows)
    small = [r for r in cases if r["pot"] < POT_LIMIT]
    calls = [r for r in small if r["move"] == "call"]
    errors = {}
    for k in ("old_q_call", "new_q_call"):
        delta = [r["y"] - r[k] for r in calls]
        errors[k] = {"bias": float(np.mean(delta)), "rmse": math.sqrt(np.mean(np.square(delta)))} if delta else None
    returns = np.array([r["net_bb"] for r in rows])
    result = {"hands": N, "verified_decisions": verified, "seats": dict(Counter(r["seat"] for r in rows)),
              "net_bb": returns.sum(), "wins": int((returns > 0).sum()), "losses": int((returns < 0).sum()),
              "ties": int((returns == 0).sum()), "cases": len(cases), "small_cases": len(small),
              "small_moves": dict(Counter(r["move"] for r in small)), "small_call_errors": errors,
              "expected_changed_actions_vs_old": sum(abs(r["new_raise"]-r["old_raise"]) for r in small),
              "metrics": {k: interval(np.array([r[k] for r in rows]).reshape(10, 50).mean(axis=1)*100)
                          for k in ("net_bb", "vs_old", "vs_parent")}, "river": river_followups(TRIAL),
              "sha256": {n: sha(TRIAL/n) for n in ("manifest.json","hands.jsonl","hands.csv","cases.csv","river-followups.csv")}}
    write_atomic(TRIAL / "summary.json", result)
    print(json.dumps(result, allow_nan=False), flush=True)
