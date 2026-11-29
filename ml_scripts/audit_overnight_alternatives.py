"""Measure two upstream river interventions on discovery, blind and independently dealt hands."""

import csv
import json

import numpy as np
from scipy.stats import t

from audit_equity_observer import csv_table
from audit_slumbot_pipeline import terminal_payout
from overnight_diagnostics import DIAG, FIT, closing_alternatives, price_band, read_split
from overnight_math import OUTCOMES, predict
from run_overnight_confirmation import TRIAL as FRESH
from run_river_consistency import TRIAL, records, sha
from run_supervised_confirmation import TRIAL as SUPERVISED_TRIAL
from slumbot import BIG_BLIND, parse_action
from slumbot_turn_archive import write_atomic


FLAT = "flat_instead_of_first_sampled_raise"
CHECK = "check_behind_instead_of_bet"


def branches(hands):
    for hand in hands:
        net = terminal_payout(hand) / BIG_BLIND
        if net != hand["winnings_chips"] / BIG_BLIND:
            raise ValueError("Upstream comparison payout mismatch")
        yield from closing_alternatives(hand, net)


def evaluate(cases, first, hands, block):
    """One recorded intervention at most per hand within a strategy. Other deals score zero."""
    results = {}
    selections = {
        "flat": lambda r: r["branch"] == FLAT,
        "flat_10plus": lambda r: r["branch"] == FLAT and float(r["price"]) >= 10,
        "flat_facing_raise": lambda r: r["branch"] == FLAT and parse_action(r["history"]).history[-1]["action_kind"] == "raise",
        "check": lambda r: r["branch"] == CHECK,
    }
    for key, select in selections.items():
        eligible = [r for r in cases if select(r)]
        ids = [int(r["hand"]) for r in eligible]
        if len(set(ids)) != len(ids) or any(i < first or i >= first+hands for i in ids):
            raise ValueError("Duplicate intervention or hand outside the declared sample")
        values = np.array([float(r["alternative_gain_bb"]) for r in eligible])
        groups = (np.array(ids, dtype=int)-first) // block
        rates = np.bincount(groups, weights=values, minlength=hands//block) * 100 / block
        mean = rates.mean()
        hw = rates.std(ddof=1) * t.ppf(.975,len(rates)-1) / np.sqrt(len(rates))
        results[key] = {"cases": len(eligible), "hands": hands, "mean": float(mean), "ci": [float(mean-hw),float(mean+hw)],
                        "saved_bb": float(np.maximum(values,0).sum()), "missed_bb": float(-np.minimum(values,0).sum())}
    return results


def read_csv(path):
    with path.open(encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def closing_ceiling(rows, deals, block):
    """Hindsight bound for any redistribution of the parent's call and fold probabilities."""
    values = np.zeros(deals)
    saved = missed = 0.
    for r in rows:
        gain = float(r["gain"])
        avoid_loss = float(r["base_call"]) * max(0.,-gain)
        collect_win = float(r["base_fold"]) * max(0.,gain)
        values[int(r["hand"])-1] += avoid_loss + collect_win
        saved += avoid_loss
        missed += collect_win
    rates = values.reshape(-1,block).sum(axis=1)*100/block
    mean = rates.mean()
    half = rates.std(ddof=1)*t.ppf(.975,len(rates)-1)/np.sqrt(len(rates))
    return {"spots":len(rows), "mean":float(mean), "ci":[float(mean-half),float(mean+half)],
            "avoidable_call_losses_bb":saved, "missed_profitable_calls_bb":missed}


def calibration_by_price(rows, model, first, deals, block):
    """Score the sealed supervised forecast both inside and outside the expensive-call segment."""
    keys = (*OUTCOMES,"threshold","price","facing_raise","button","uniform","turn_call","base_call","base_fold")
    public = [{k:float(r[k]) for k in keys} for r in rows]
    calls, forecast = predict(public,model)
    zero = {**model,"coef":np.zeros_like(model["coef"]).tolist()}
    rule_calls, rule_probs = predict(public,zero)
    prior = np.array([[r[k] for k in OUTCOMES] for r in public])
    np.testing.assert_allclose(rule_probs,prior,atol=1e-10,rtol=0)
    target = np.eye(3)[[OUTCOMES.index(r["target"]) for r in rows]]
    old = ((prior-target)**2).sum(axis=1)
    new = ((forecast-target)**2).sum(axis=1)
    bands = np.array([price_band(r["price"]) for r in public])
    ids = (np.array([int(r["hand"]) for r in rows])-first)//block
    gain = np.array([float(r["gain"]) for r in rows])
    base = np.array([r["base_call"] for r in public])
    effect = (calls-base)*gain
    components = {"rule_only":(rule_calls-base)*gain, "calibration_only":(calls-rule_calls)*gain}
    np.testing.assert_allclose(effect,components["rule_only"]+components["calibration_only"],atol=1e-8)
    result = {}
    for band in ("all","under10","10to49","50plus"):
        idx = np.ones(len(rows),dtype=bool) if band == "all" else bands==band
        if not np.any(idx):
            continue
        counts=np.bincount(ids[idx],minlength=deals//block)
        sums=np.bincount(ids[idx],weights=(old-new)[idx],minlength=len(counts))
        mean=sums.sum()/counts.sum()
        linearized=(sums-mean*counts)/counts.mean()
        hw=t.ppf(.975,len(counts)-1)*linearized.std(ddof=1)/np.sqrt(len(counts))
        rates=np.bincount(ids[idx],weights=effect[idx],minlength=len(counts))*100/block
        gain_hw=t.ppf(.975,len(counts)-1)*rates.std(ddof=1)/np.sqrt(len(counts))
        result[band]={"spots":int(idx.sum()), "brier_before":float(old[idx].mean()), "brier_after":float(new[idx].mean()),
                      "brier_reduction":float(mean),"brier_reduction_ci95":[float(mean-hw),float(mean+hw)],
                      "matched_bb100":float(rates.mean()),"matched_ci95":[float(rates.mean()-gain_hw),float(rates.mean()+gain_hw)]}
        for name,diffs in components.items():
            rates = np.bincount(ids[idx],weights=diffs[idx],minlength=len(counts))*100/block
            mean = rates.mean()
            half = t.ppf(.975,len(rates)-1)*rates.std(ddof=1)/np.sqrt(len(rates))
            result[band][name] = {"mean":float(mean), "ci":[float(mean-half),float(mean+half)],
                                  "helped_bb":float(np.maximum(diffs[idx],0).sum()),
                                  "hurt_bb":float(-np.minimum(diffs[idx],0).sum())}
    return result


def audit():
    for directory, expected in ((TRIAL,10000),(FRESH,6000)):
        if json.loads((directory/"summary.json").read_bytes())["hands"] != expected:
            raise ValueError("The upstream comparison requires both completed primary audits")
    discovery = read_csv(DIAG/"river-branches.csv")
    blind = list(branches(read_split(9001,10000)))
    fresh = list(branches(records(FRESH)))
    summary = {}
    splits = [("discovery",discovery,1,7000,100), ("blind",blind,9001,1000,100), ("fresh",fresh,1,6000,120)]
    if (SUPERVISED_TRIAL/"summary.json").is_file():
        if json.loads((SUPERVISED_TRIAL/"summary.json").read_bytes())["hands"] != 5000:
            raise ValueError("Incomplete separate supervised trial")
        splits.append(("supervised_live",list(branches(records(SUPERVISED_TRIAL))),1,5000,100))
    for label, cases, first, size, block in splits:
        summary[label] = evaluate(cases,first,size,block)
    path = FIT/"upstream-cases.csv"
    rows = [dict(split=label, **row) for label,cases,_,_,_ in splits for row in cases]
    csv_table(path,list(rows[0]),rows)
    hold_rivers, fresh_rivers = read_csv(FIT/"holdout-cases.csv"), read_csv(FRESH/"river.csv")
    source_rivers = read_csv(DIAG/"closing-river.csv") + read_csv(FIT/"validation.csv") + hold_rivers
    ceilings = {"source":closing_ceiling(source_rivers,10000,100),"fresh":closing_ceiling(fresh_rivers,6000,120)}
    supervised=json.loads((FIT/"supervised.json").read_bytes())
    calibration={"blind":calibration_by_price(hold_rivers,supervised,9001,1000,100),
                 "fresh":calibration_by_price(fresh_rivers,supervised,1,6000,120)}
    if "supervised_live" in summary:
        calibration["supervised_live"]=calibration_by_price(read_csv(SUPERVISED_TRIAL/"river.csv"),supervised,1,5000,100)
    write_atomic(FIT/"upstream.json",{
        "estimates": summary, "hindsight_ceiling":ceilings, "supervised_by_price":calibration,
        "attribution_design_sha256":sha(FIT/"calibration-contrast-design.json"),
        "cases_sha256": sha(path), "source_sha256": sha(TRIAL/"summary.json"),
        "fresh_sha256": sha(FRESH/"summary.json"),
        "interpretation": "Exploratory single-intervention contrasts. Each alternative terminates immediately. "
                          "The reached mixture is the logged arm distribution. Subgroups and overlapping strategies are not additive."})


if __name__ == "__main__":
    audit()
