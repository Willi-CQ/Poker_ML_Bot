"""Reconstruct the 500-deal on-policy result and its single-decision contrasts."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from raise_study import DATA, FOREST, INK, blocked, fmt, macro_file, read_csv, save, table


def rebuild():
    study = json.loads((DATA / "pilot500.json").read_bytes())
    result = study["summary"]
    hands, cases, rivers = (read_csv("pilot500_" + n + ".csv") for n in ("hands", "cases", "river-followups"))
    assert len(hands) == result["hands"] == study["design"]["hands"] == 500
    start = study["design"]["first_seed"]
    assert [int(h["seed"]) for h in hands] == list(range(start, start + len(hands)))
    returns = np.array([float(h["net_bb"]) for h in hands])
    score = {k: np.zeros(len(hands)) for k in ("vs_old","vs_parent")}
    assert len(set(r["hand"] for r in cases)) == len(cases) == result["cases"]
    for r in cases:
        action = r["move"]
        q = {a: float(r[k]) for a,k in (("call","new_q_call"),("raise","q_raise"))}
        unit = q["raise"] - q["call"]
        if action in q:
            unit += (1 if action == "raise" else -1) * (float(r["y"])-q[action]) / float(r["b_"+action])
        for k, ref in (("vs_old","old_raise"),("vs_parent","base_raise")):
            diff = float(r["new_raise"]) - float(r[ref])
            score[k][int(r["hand"])-1] = diff*unit
    lines = []
    for key, name, series in (("net_bb","Played candidate",returns), ("vs_old","Versus unadjusted turn model",score["vs_old"]),
                              ("vs_parent","Versus Raise-Control",score["vs_parent"])):
        np.testing.assert_allclose(series, [float(h[key]) for h in hands], atol=1e-8)
        x = blocked(2 * series.reshape(10,50).sum(axis=1))
        ref = result["metrics"][key]
        np.testing.assert_allclose([x["estimate"], *x["ci"]], [ref["bb100"], *ref["ci95"]])
        lines.append([name, fmt(x["estimate"],2,True), fmt(x["ci"][0],2,True), fmt(x["ci"][1],2,True)])
    table("pilot500-rates.tex","PilotRates",lines)
    small = [r for r in cases if float(r["pot"])<20]
    calls = [r for r in small if r["move"]=="call"]
    biases = {}
    for key in ("old_q_call","new_q_call"):
        errors = [float(r["y"])-float(r[key]) for r in calls]
        if errors:
            biases[key] = np.mean(errors)
            np.testing.assert_allclose(biases[key],result["small_call_errors"][key]["bias"])
    negative = [r for r in rivers if r["played"]=="call" and float(r["forecast_call_bb"])<0]
    trace = result["river"]
    assert len(negative) == trace["negative_forecast_calls"]
    pay = sum(float(r["observed_call_vs_fold_bb"]) for r in negative)
    np.testing.assert_allclose(pay, trace["realised_negative_calls_vs_river_fold_bb"])
    macro_file("pilot500.tex",{"PilotNet":fmt(returns.sum(),1,True),"PilotCases":str(len(cases)),"PilotSmall":str(len(small)),
               "PilotCalls":str(len(calls)), "PilotBiasOld":fmt(biases["old_q_call"],2,True) if calls else "--",
               "PilotBiasNew":fmt(biases["new_q_call"],2,True) if calls else "--",
               "PilotExpected":fmt(sum(abs(float(r["old_raise"])-float(r["new_raise"])) for r in small)),
               "PilotNegative":str(len(negative)),"PilotRiver":str(trace["observed_calls"]),"PilotRiverNet":fmt(pay,1,True)})
    fig, ax = plt.subplots(figsize=(7.2,2.35),layout="constrained")
    ax.plot(np.arange(501),np.r_[0,returns.cumsum()],c=FOREST,lw=1.1)
    ax.axhline(0,color=INK,lw=.65)
    ax.set(xlabel="Consecutive new deals",ylabel="Cumulative return (BB)",xlim=(0,500))
    save(fig,"small-pot-pilot")


if __name__ == "__main__":
    rebuild()
