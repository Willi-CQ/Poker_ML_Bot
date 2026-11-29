"""Refit and compare the registered turn-call corrections using the portable CSV files."""

import json

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

from continuation_study import numbers, predictors, rebuild_scores
from raise_study import COPPER, DATA, FOREST, blocked, fmt, macro_file, read_csv, save, table


def replicate_interval(per_call, hand, start, stop):
    count = (stop - start + 1) // 100
    center = per_call.mean()
    idx = (hand - start) // 100
    sums = np.bincount(idx, weights=per_call-center, minlength=count)
    se = sums.std(ddof=1) * np.sqrt(count) / len(hand)
    return {level: [center - t.ppf(1-alpha/2, count-1)*se, center + t.ppf(1-alpha/2, count-1)*se]
            for level, alpha in (("ci95", .05), ("ci975", .025))}


def rebuild():
    experiment = json.loads((DATA / "call_calibration.json").read_bytes())
    base = json.loads((DATA / "continuation_study.json").read_bytes())["model"]
    new, spec, report = (experiment[k] for k in ("model", "small_model", "result"))
    old_cases, cases, hands = (read_csv(n + ".csv") for n in ("continuation_cases", "calibration_cases", "calibration_hands"))
    assert len(hands) == experiment["design"]["hands"] == 2000
    np.testing.assert_array_equal(numbers(hands, "seed"), np.arange(4700000, 4702000))
    assert not ({r["seed"] for r in old_cases} & {r["seed"] for r in cases})
    addendum = experiment["addendum"]
    first, last = addendum["hands"]
    assert first == 501 and last == len(hands) and addendum["complete_deals_at_registration"] < first - 1
    for small in (False, True):
        fit = [r for r in old_cases if int(r["hand"]) <= 1200 and r["move"] == "call"
               and (not small or float(r["pot"]) < spec["pot_below_bb"])]
        residuals = numbers(fit, "y") - numbers(fit, "q_call")
        offset = residuals.sum() / (len(fit) + new["call_calibration"]["pseudo_calls"])
        if small:
            np.testing.assert_allclose(offset, spec["offset_bb"])
        else:
            expected = np.array(base["coef"]["call"])
            expected[0] += offset
            np.testing.assert_allclose(expected, new["coef"]["call"])
            np.testing.assert_array_equal(base["coef"]["raise"], new["coef"]["raise"])
    dr, _ = rebuild_scores(cases, new, verify=True)
    x, flat = predictors(cases)
    sunk = numbers(cases, "sunk")
    old_raw = flat["call"] + x @ base["coef"]["call"]
    old = np.clip(old_raw, sunk-200, sunk+200)
    q = numbers(cases, "q_call")
    small_pot = numbers(cases, "pot") < spec["pot_below_bb"]
    qs = np.clip(old_raw + spec["offset_bb"]*small_pot, sunk-200, sunk+200)
    np.testing.assert_allclose(old, numbers(cases, "old_call_bb"))
    np.testing.assert_allclose(qs, numbers(cases, "small_call_bb"))
    y, hand = numbers(cases, "y"), numbers(cases, "hand").astype(int)
    is_call = np.array([r["move"] == "call" for r in cases])
    is_raise = np.array([r["move"] == "raise" for r in cases])
    pots = numbers(cases, "pot")
    subgroup = is_call & small_pot & (hand >= first)
    checks = [(report["global"], is_call, q, 1), (report["small_reserved"], subgroup, qs, first),
              (report["small_all_descriptive"], is_call & small_pot, qs, 1)]
    checks.extend((report["global_by_pot"][key], is_call & (pots>=lo) & (pots<hi), q, 1)
                  for key, lo, hi in (("under20",0,20),("20to100",20,100),("100plus",100,np.inf)))
    for ref, group, forecast, start in checks:
        assert np.count_nonzero(group) == ref["calls"]
        if not ref["calls"]:
            continue
        error0, error1 = (y - old)[group], (y - forecast)[group]
        diff = error0**2 - error1**2
        np.testing.assert_allclose([error0.mean(), error1.mean(), diff.mean()],
                                   [ref["old_bias_bb"], ref["new_bias_bb"], ref["mse_gain_bb2"]])
        for name, ci in replicate_interval(diff, hand[group], start, last).items():
            if len(set((hand[group]-start)//100)) > 1:
                np.testing.assert_allclose(ci, ref[name])
            else:
                assert ref[name] is None
    qr = numbers(cases, "q_raise")
    advantage = qr - q
    inverse = np.zeros(len(q))
    for mask, sign, forecast, col in ((is_call,-1,q,"b_call"),(is_raise,1,qr,"b_raise")):
        w = sign / numbers(cases,col)[mask]
        advantage[mask] += w*(y[mask]-forecast[mask])
        inverse[mask] = w*y[mask]
    def delta(forecast):
        return new["cap"] * np.minimum(numbers(cases,"base_call"), numbers(cases,"base_raise")) * np.tanh((qr-forecast)/new["temperature_bb"])
    for key, vals, start in (("global_vs_parent", dr, 1), ("global_vs_old", (delta(q)-delta(old))*advantage, 1),
                             ("ipw_vs_old",(delta(q)-delta(old))*inverse,1), ("small_vs_parent",delta(qs)*advantage,first),
                             ("small_vs_old",(delta(qs)-delta(old))*advantage,first)):
        all_deals = np.zeros(last)
        all_deals[hand-1] = vals
        effect = blocked(all_deals[start-1:].reshape(-1,100).sum(axis=1))
        np.testing.assert_allclose([effect["estimate"], *effect["ci"]], [report[key]["bb100"], *report[key]["ci95"]])
    g, s, parent = report["global"], report["small_reserved"], report["global_vs_parent"]
    audit = experiment["audit"]
    rivers = read_csv("calibration_rivers.csv")
    reached = {int(r["hand"]) for r in cases if r["move"] == "call"}
    assert all(int(r["hand"]) in reached for r in rivers)
    assert all(bool(r["observed_call_vs_fold_bb"]) == (r["played"] == "call") for r in rivers)
    priced = numbers(rivers,"range_equity")*(numbers(rivers,"river_pot_bb")+numbers(rivers,"price_bb"))-numbers(rivers,"price_bb")
    np.testing.assert_allclose(priced,numbers(rivers,"forecast_call_bb"))
    called = [r for r in rivers if r["played"] == "call"]
    negative = [r for r in called if float(r["forecast_call_bb"]) < 0]
    trace = report["exploratory_river_after_turn_call"]
    assert [int(r["hand"]) for r in negative] == trace["negative_call_ids"]
    total = numbers(negative,"observed_call_vs_fold_bb").sum()
    np.testing.assert_allclose(total,trace["realised_negative_calls_vs_river_fold_bb"])
    fixtures = read_csv("calibration_fixtures.csv")
    supported = [r for r in fixtures if r["eligible"] == "1"]
    small_fixtures = [r for r in supported if float(r["pot_bb"]) < spec["pot_below_bb"]]
    assert len(fixtures) == 256
    for r in fixtures:
        if r["eligible"] == "0" or float(r["pot_bb"]) >= spec["pot_below_bb"]:
            np.testing.assert_equal(float(r["old_call_probability"]), float(r["small_call_probability"]))
        elif float(r["old_call_probability"]) > float(r["small_call_probability"])+1e-7:
            raise ValueError("Small-pot correction reduced call probability in a synthetic case")
    macros = {"CallCount": str(g["calls"]), "CalCases": str(audit["cases"]), "CalDecisions": fmt(audit["verified_decisions"],0),
              "CalGlobalOffset": fmt(new["call_calibration"]["offset_bb_before_clipping"]), "CalSmallOffset": fmt(spec["offset_bb"]),
              "CalRegistered": str(addendum["complete_deals_at_registration"]), "CalSmallCount": str(s["calls"]),
              "CalGain": fmt(g["mse_gain_bb2"],2,True), "CalLo": fmt(g["ci95"][0],2,True), "CalHi": fmt(g["ci95"][1],2,True),
              "CalParent": fmt(parent["bb100"],2,True), "CalParentLo": fmt(parent["ci95"][0],2,True), "CalParentHi": fmt(parent["ci95"][1],2,True),
              "CalCash": fmt(audit["metrics"]["net_bb"]["bb100"],2,True), "CalOldPolicy": fmt(report["global_vs_old"]["bb100"],2,True),
              "CalSmallFixtures": str(len(small_fixtures)), "CalEligibleFixtures": str(len(supported))}
    macros.update(CalRiverCalls=str(len(called)), CalRiverNegative=str(len(negative)), CalRiverTotal=fmt(total,1,True))
    if s["calls"]:
        macros.update(CalSmallGain=fmt(s["mse_gain_bb2"],2,True), CalSmallLo=fmt(s["ci975"][0],2,True), CalSmallHi=fmt(s["ci975"][1],2,True))
    macro_file("call-calibration.tex", macros)
    table("call-regions.tex","CalRegions", [[label, str(v["calls"]), *([fmt(v[k],2) for k in ("old_bias_bb","new_bias_bb","old_rmse_bb","new_rmse_bb")] if v["calls"] else ["--"]*4)]
          for label,v in [("All pots",g), *[(label,report["global_by_pot"][k]) for k,label in
                     (("under20","Below 20"),("20to100","20 to below 100"),("100plus","100 and above"))],
                     ("Small, all deals",report["small_all_descriptive"]), ("Small, reserved",s)]])
    fig, ax = plt.subplots(figsize=(7.3,2.65),layout="constrained")
    series = [experiment["checks"][key] for key in ("train","validation","test")] + [g]
    for i,v in enumerate(series):
        ax.plot([i-.11,i+.11],[v["old_bias_bb"],v["new_bias_bb"]],c="#bcc7c2",lw=2)
        for dx, col, key, label in ((-.11,COPPER,"old_bias_bb","Original"),(.11,FOREST,"new_bias_bb","Calibrated")):
            ax.scatter(i+dx,v[key],c=col,label=label if i==0 else None,zorder=3)
    ax.axhline(0,color="#364844",lw=.7)
    ax.set(ylabel="Outcome minus forecast (BB / call)",xticks=range(4),
           xticklabels=[f"{x}\n{v['calls']} calls" for x,v in zip(("Training","Validation","Archive test","Fresh"),series)])
    ax.legend(frameon=False,fontsize=8,ncol=2)
    save(fig,"turn-call-calibration")


if __name__ == "__main__":
    rebuild()
