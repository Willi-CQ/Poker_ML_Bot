"""Calibrate the turn-call intercept on the chronological development split and test it prospectively."""

import argparse
import csv
import json

import numpy as np
import torch

from run_equity_observer import freeze
from run_turn_continuation import EVAL, HEAD as ORIGINAL, MODEL, PARENT, TRIAL as SOURCE, live, protocol as previous_protocol, sha
from turn_continuation_policy import values

FIT = EVAL / "turn-call-calibration-4600000"
HEAD = FIT / "candidate.json"
TRIAL = EVAL / "turn-call-calibration-trial-4700000"
N, SEED, SHRINK = 2000, 4700000, 12


def read_rows(path):
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def state(row):
    return {k: float(row[k]) for k in ("pot", "price", "sunk", "raise_payment", "equity", "uniform", "button", "opp_raise")}


def offset(rows):
    calls = [r for r in rows if r["split"] == "train" and r["move"] == "call"]
    if not calls:
        raise ValueError("No observed training calls")
    return sum(float(r["y"]) - float(r["q_call"]) for r in calls) / (len(calls) + SHRINK), len(calls)


def describe(rows, new):
    if not rows:
        return {"calls": 0}
    y = np.array([float(r["y"]) for r in rows])
    old = np.array([float(r["q_call"]) for r in rows])
    updated = np.array([values(state(r), new)["call"] for r in rows])
    return {"calls": len(rows), "observed_bb": float(y.mean()), "old_bias_bb": float((y - old).mean()),
            "new_bias_bb": float((y - updated).mean()), "old_rmse_bb": float(np.sqrt(np.mean((y - old)**2))),
            "new_rmse_bb": float(np.sqrt(np.mean((y - updated)**2)))}


def train():
    path = SOURCE / "cases.csv"
    source = json.loads((SOURCE / "summary.json").read_bytes())
    if sha(path) != source["sha256"]["cases.csv"] or json.loads((SOURCE / "manifest.json").read_bytes()) != previous_protocol():
        raise ValueError("Source data or reference no longer match the original trial")
    rows = read_rows(path)
    for r in rows:
        hand = int(r["hand"])
        expected = "train" if hand <= 1200 else "validation" if hand <= 1600 else "test"
        if r["split"] != expected or not 1 <= hand <= 2000:
            raise ValueError("Incorrect chronological split")
    correction, count = offset(rows)
    new = json.loads(ORIGINAL.read_bytes())
    new["coef"]["call"][0] += correction
    new["call_calibration"] = {"source_model_sha256": sha(ORIGINAL), "cases_sha256": sha(path),
                               "training_deals": 1200, "observed_calls": count, "pseudo_calls": SHRINK,
                               "offset_bb_before_clipping": correction}
    FIT.mkdir(exist_ok=True)
    freeze(HEAD, new)
    calls = [r for r in rows if r["move"] == "call"]
    fit = {k: describe([r for r in calls if r["split"] == k], new) for k in ("train", "validation", "test")}
    freeze(FIT / "checks.json", fit)
    print(json.dumps({"fit": new["call_calibration"], "diagnostics": fit}), flush=True)


def protocol():
    return {**previous_protocol(), "first_seed": SEED, "candidate_sha256": sha(HEAD),
            "uncalibrated_sha256": sha(ORIGINAL), "training_check_sha256": sha(FIT / "checks.json"),
            "primary": "Mean paired reduction in squared error (old minus calibrated, BB^2) over actual randomized calls. "
                       "Ratio of sums, t19 cluster-linearized interval over twenty consecutive 100-deal blocks.",
            "secondary": "Observed minus forecast, RMSE, pot groups (<20,20-<100,100+ BB); doubly robust calibrated minus "
                         "uncalibrated and calibrated minus Raise-Control per 100 all deals, unadjusted IPW, actual cash.",
            "decision": "Confirm forecast improvement if primary lower bound >0. Change live reference only if primary "
                        "and calibrated-vs-Raise-Control lower bounds both exceed zero. Fixed 2000 deals.",
            "fit": "One global call intercept fitted on the first 1200 of the previous 2000 deals, using 12 zero-residual pseudo-calls. "
                   "Previous last 400 validation and 400 test deals are descriptive because the aggregate result motivated this hypothesis."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "live", "audit", "fixtures", "explain"])
    parser.add_argument("--hand", type=int, default=1)
    args = parser.parse_args()
    command = args.command
    torch.set_num_threads(1)
    if command == "train":
        train()
    elif command == "explain":
        from run_equity_observer import explain
        explain(args.hand, TRIAL / "hands.jsonl")
    elif command == "fixtures":
        from register_small_turn import fixtures
        fixtures()
    elif command == "live":
        from register_small_turn import register
        register()
        live(TRIAL, HEAD, N, SEED, protocol)
    else:
        from audit_turn_continuation import audit
        audit(TRIAL, HEAD, N, SEED, protocol)
        from audit_call_calibration import report
        report()
