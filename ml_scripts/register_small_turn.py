"""Fit and register a small-pot sensitivity analysis before the reserved deals are played."""

import json
import shutil
from pathlib import Path

from run_call_calibration import FIT, N, ORIGINAL, SEED, SOURCE, TRIAL, offset, read_rows
from run_equity_observer import freeze
from small_pot_turn import FORMAT, POT_LIMIT
from train_turn_fold import sha

SPEC = FIT / "small-pot.json"
ADDENDUM = TRIAL / "small-pot-protocol.json"
FIRST = 501


def register():
    source = SOURCE / "cases.csv"
    if json.loads((SOURCE / "summary.json").read_bytes())["sha256"]["cases.csv"] != sha(source):
        raise ValueError("Small-pot development data changed")
    small = [r for r in read_rows(source) if float(r["pot"]) < POT_LIMIT]
    adjustment, count = offset(small)
    baseline = FIT / "uncalibrated.json"
    if not baseline.exists():
        shutil.copyfile(ORIGINAL, baseline)
    if sha(baseline) != sha(ORIGINAL):
        raise ValueError("Uncalibrated head differs")
    freeze(SPEC, {"format": FORMAT, "pot_below_bb": POT_LIMIT, "offset_bb": adjustment, "training_calls": count,
                  "baseline_filename": baseline.name, "baseline_sha256": sha(baseline), "source_sha256": sha(source)})
    plan = {"hands": [FIRST, N], "first_seed": SEED + FIRST - 1, "last_seed": SEED + N - 1,
            "spec_sha256": sha(SPEC), "inference_sha256": sha(Path(__file__).with_name("small_pot_turn.py")),
            "primary_subgroup": "Paired reduction in squared error among actual calls at pot <20 BB. "
                                "Cluster t14, fifteen consecutive 100-hand blocks. Secondary prospectively reserved analysis.",
            "decision": "Report separately from the original 2000-hand primary. Require both tails of a two-sided 97.5% "
                        "interval to be positive for an additional forecast claim (as well as reporting the 95% interval). "
                        "No policy promotion from a subgroup endpoint alone.",
            "policy": "Compare the small-pot candidate against the uncalibrated continuation and Raise-Control on all 1500 deals."}
    if ADDENDUM.exists():
        plan["complete_deals_at_registration"] = json.loads(ADDENDUM.read_bytes())["complete_deals_at_registration"]
    else:
        TRIAL.mkdir(exist_ok=True)
        ledger = TRIAL / "hands.jsonl"
        completed = 0
        if ledger.exists():
            with ledger.open("rb") as stream:
                completed = sum(line.endswith(b"\n") for line in stream)
        plan["complete_deals_at_registration"] = completed
    if plan["complete_deals_at_registration"] >= FIRST - 1:
        raise ValueError("Reserved confirmation has already begun")
    freeze(ADDENDUM, plan)
    print(json.dumps({**plan, "adjustment": adjustment, "training_calls": count}))


def fixtures():
    import numpy as np
    import torch
    from audit_equity_observer import csv_table
    from run_call_calibration import HEAD, MODEL, PARENT
    from slumbot import information_state, parse_action
    from small_pot_turn import load_continuation_head
    from train_turn_fold import reference
    from turn_continuation_policy import CALL

    parent = reference()
    policies = {k: load_continuation_head(parent, p, sha(PARENT), MODEL)
                for k, p in (("old", ORIGINAL), ("global", HEAD), ("small", SPEC))}
    rows = read_rows(ORIGINAL.parent / "open-fixtures.csv")
    with torch.inference_mode():
        for r in rows:
            state = parse_action(r["history"])
            info = information_state(state, state.actor, r["hero"].split(), r["board"].split())
            for k, model in policies.items():
                prob = model.action_logits(info).softmax(0)
                supported = model.last is not None
                if supported != bool(int(r["eligible"])):
                    raise ValueError("Eligibility differs on the synthetic bank")
                r[k + "_call_probability"] = float(prob[CALL])
                r[k + "_value_bb"] = model.last["q_call"] if supported else None
            np.testing.assert_allclose(r["old_call_probability"], float(r["candidate_call"]), atol=1e-7)
            if supported:
                np.testing.assert_allclose(r["old_value_bb"], float(r["q_call_bb"]), atol=1e-7)
            if float(r["pot_bb"]) >= POT_LIMIT:
                np.testing.assert_equal(r["small_call_probability"], r["old_call_probability"])
    csv_table(FIT / "synthetic-calls.csv", list(rows[0]), rows)
    print("Synthetic turn cases repriced:", len(rows))


if __name__ == "__main__":
    register()
