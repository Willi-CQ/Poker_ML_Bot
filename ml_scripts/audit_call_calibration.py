"""Audit the two registered call corrections using outcomes of the actions actually sampled."""

from copy import deepcopy
import json

import numpy as np
from scipy.stats import t

from audit_equity_observer import csv_table
from audit_turn_continuation import block_rate
from register_small_turn import ADDENDUM, FIRST, SPEC, register
from run_equity_observer import read_jsonl
from run_call_calibration import HEAD, N, ORIGINAL, SEED, TRIAL, protocol, read_rows, state
from slumbot import BIG_BLIND, POSITIONS, parse_action
from slumbot_turn_archive import write_atomic
from train_turn_fold import sha
from turn_continuation_policy import shift, values


def paired_stats(calls, key, start, stop):
    """Mean within observed calls with uncertainty clustered by consecutive 100-deal blocks."""
    blocks = (stop - start + 1) // 100
    if blocks < 2 or (stop - start + 1) != 100 * blocks:
        raise ValueError("Complete 100-hand blocks required")
    scores, counts = np.zeros(blocks), np.zeros(blocks)
    old, updated, outcomes = [], [], []
    for r in calls:
        if r["move"] != "call" or not start <= int(r["hand"]) <= stop:
            raise ValueError("Expected observed calls from the specified period")
        y, q0, q1 = (float(r[tag]) for tag in ("y", "old_call_bb", key))
        b = (int(r["hand"]) - start) // 100
        scores[b] += (y - q0)**2 - (y - q1)**2
        counts[b] += 1
        old.append(q0)
        updated.append(q1)
        outcomes.append(y)
    if not calls:
        return {"calls": 0}
    n = len(calls)
    gain = scores.sum() / n
    influence = scores - counts * gain
    se = np.linalg.norm(influence) * np.sqrt(blocks / (blocks - 1)) / n
    y, q0, q1 = map(np.asarray, (outcomes, old, updated))
    return {"calls": n, "observed_bb": float(y.mean()), "old_mean_bb": float(q0.mean()),
            "new_mean_bb": float(q1.mean()), "old_bias_bb": float((y-q0).mean()), "new_bias_bb": float((y-q1).mean()),
            "old_rmse_bb": float(np.mean((y-q0)**2)**.5), "new_rmse_bb": float(np.mean((y-q1)**2)**.5),
            "mse_gain_bb2": float(gain),
            "observed_blocks": int(np.count_nonzero(counts)),
            "ci95": (gain + np.array([-1, 1]) * t.ppf(.975, blocks-1) * se).tolist() if np.count_nonzero(counts) > 1 else None,
            "ci975": (gain + np.array([-1, 1]) * t.ppf(.9875, blocks-1) * se).tolist() if np.count_nonzero(counts) > 1 else None}


def river_followups(directory=TRIAL):
    rows = []
    for h in read_jsonl(directory / "hands.jsonl"):
        turn = next((d for d in h["decisions"] if d.get("open_turn_values")), None)
        if not turn or turn["action_kind"] != "call":
            continue
        for d, f in zip(h["decisions"], h["server_frames"][:-1], strict=True):
            forecast = d["showdown_forecast"]
            if d["information_state"]["street"] != "river" or not forecast["closing_call"]:
                continue
            native = parse_action(f["action"])
            seat = POSITIONS.index(h["position"])
            if seat != native.actor:
                raise ValueError("Incorrect seat for downstream river decision")
            called = d["action_kind"] == "call"
            realised = (h["winnings_chips"] + native.spent[seat]) / BIG_BLIND if called else None
            rows.append({"hand": h["hand"], "river_step": d["step"], "turn_pot_bb": turn["open_turn_values"]["pot"],
                         "history": f["action"], "river_pot_bb": forecast["pot_bb"], "price_bb": forecast["call_bb"],
                         "range_equity": forecast["slumbot"]["equity"], "break_even_equity": forecast["break_even_equity"],
                         "forecast_call_bb": forecast["call_minus_fold_bb"], "played": d["action_kind"],
                         "call_probability": d["action_probabilities"]["call"], "observed_call_vs_fold_bb": realised})
    fields = ("hand", "river_step", "turn_pot_bb", "history", "river_pot_bb", "price_bb", "range_equity",
              "break_even_equity", "forecast_call_bb", "played", "call_probability", "observed_call_vs_fold_bb")
    csv_table(directory / "river-followups.csv", fields, rows)
    calls = [r for r in rows if r["played"] == "call"]
    negative = [r for r in calls if r["forecast_call_bb"] < 0]
    return {"opportunities": len(rows), "observed_calls": len(calls), "negative_forecast_calls": len(negative),
            "negative_call_ids": [r["hand"] for r in negative],
            "realised_negative_calls_vs_river_fold_bb": sum(r["observed_call_vs_fold_bb"] for r in negative)}


def report():
    register()
    summary = json.loads((TRIAL / "summary.json").read_bytes())
    if (json.loads((TRIAL / "manifest.json").read_bytes()) != protocol() or summary["hands"] != N
            or any(sha(TRIAL / p) != h for p, h in summary["sha256"].items())):
        raise ValueError("Trial has not passed replay with its frozen inputs")
    old, new, spec = (json.loads(p.read_bytes()) for p in (ORIGINAL, HEAD, SPEC))
    small = deepcopy(old)
    small["coef"]["call"][0] += spec["offset_bb"]
    cases = read_rows(TRIAL / "cases.csv")
    full_new, full_raw, diff, raw_diff, local, local_diff = np.zeros((6, N))
    for r in cases:
        s = state(r)
        q0, q1 = values(s, old), values(s, new)
        q2 = values(s, small) if s["pot"] < spec["pot_below_bb"] else q0
        np.testing.assert_allclose([q1["call"], q0["raise"], q2["raise"]], [float(r["q_call"]), float(r["q_raise"]), q1["raise"]])
        pc, pr = (float(r[k]) for k in ("base_call", "base_raise"))
        d0, d1, d2 = (shift(pc, pr, q) for q in (q0, q1, q2))
        a, y = r["move"], float(r["y"])
        advantage = q1["raise"] - q1["call"]
        inverse = 0.
        if a in ("call", "raise"):
            weight = (1 if a == "raise" else -1) / float(r["b_" + a])
            advantage += weight * (y - q1[a])
            inverse = weight * y
        i = int(r["hand"]) - 1
        full_new[i], full_raw[i] = d1 * advantage, d1 * inverse
        diff[i], raw_diff[i] = (d1 - d0) * advantage, (d1 - d0) * inverse
        local[i], local_diff[i] = d2 * advantage, (d2 - d0) * advantage
        np.testing.assert_allclose([full_new[i], full_raw[i]], [float(r["dr_bb"]), float(r["ipw_bb"])], atol=1e-8)
        r.update(old_call_bb=q0["call"], small_call_bb=q2["call"], global_minus_old_bb=diff[i],
                 small_minus_old_bb=local_diff[i], small_minus_parent_bb=local[i])
    csv_table(TRIAL / "call-audit.csv", list(cases[0]), cases)
    calls = [r for r in cases if r["move"] == "call"]
    primary = paired_stats(calls, "q_call", 1, N)
    groups = {}
    for name, low, high in (("under20", 0, 20), ("20to100", 20, 100), ("100plus", 100, np.inf)):
        groups[name] = paired_stats([r for r in calls if low <= float(r["pot"]) < high], "q_call", 1, N)
    all_small = [r for r in calls if float(r["pot"]) < spec["pot_below_bb"]]
    reserved = [r for r in all_small if int(r["hand"]) >= FIRST]
    subgroup = paired_stats(reserved, "small_call_bb", FIRST, N)
    vs_parent = block_rate(full_new)
    output = {"hands": N, "first_seed": SEED, "global": primary, "global_by_pot": groups,
              "exploratory_river_after_turn_call": river_followups(),
              "global_vs_parent": vs_parent, "global_vs_old": block_rate(diff), "ipw_vs_old": block_rate(raw_diff),
              "small_reserved": subgroup, "small_all_descriptive": paired_stats(all_small, "small_call_bb", 1, N),
              "small_vs_old": block_rate(local_diff[FIRST-1:]),
              "small_vs_parent": block_rate(local[FIRST-1:]), "small_reserved_hands": N - FIRST + 1,
              "forecast_confirmed": bool(primary.get("ci95") and primary["ci95"][0] > 0),
              "global_promotion": bool(primary.get("ci95") and primary["ci95"][0] > 0 and vs_parent["ci95"][0] > 0),
              "small_forecast_confirmed": bool(subgroup.get("ci975") and subgroup["ci975"][0] > 0),
              "sha256": {p.name: sha(p) for p in (ADDENDUM, SPEC, HEAD, TRIAL/"call-audit.csv", TRIAL/"river-followups.csv", TRIAL/"summary.json")}}
    write_atomic(TRIAL / "calibration.json", output)
    print(json.dumps({k: output[k] for k in ("global", "small_reserved", "global_promotion")}), flush=True)
