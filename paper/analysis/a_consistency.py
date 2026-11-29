"""Reconstruct reference A's absolute return, risk concentrations and five action contrasts."""

import hashlib
import json
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

from raise_study import COPPER, DATA, FOREST, fmt, macro_file, read_csv, save, table


LABELS = {
    "river_flat":"Call the first river raise opportunity played as a raise",
    "river_checkback":"Check behind on the river",
    "turn_fold_raise":"Fold a turn raise at the investment threshold",
    "river_fold_call":"Fold a river call priced at 50 BB or more",
    "flop_value_bet":"Bet more strong flops for 1 BB",
}
POTS = {"<10":"Below 10","10-<40":"10 to below 40","40-<100":"40 to below 100",">=100":"100 or more"}


def limits(values, confidence):
    blocks = np.asarray(values).reshape(100,100).sum(axis=1)
    if np.ptp(blocks)==0:
        return np.full(3,blocks[0])
    mean = blocks.mean()
    ci = t.interval(confidence,len(blocks)-1,loc=mean,scale=blocks.std(ddof=1)/np.sqrt(len(blocks)))
    return np.array([mean,*ci])


def effect(row):
    name,net = row["probe"],float(row["net_bb"])
    if name in ("river_flat","river_checkback"):
        return float(row["alternative_above_fold_bb"])-float(row["played_above_fold_bb"])
    if name in ("turn_fold_raise","river_fold_call"):
        return -(net+float(row["invested_bb"]))
    if name!="flop_value_bet":
        raise ValueError(name)
    p_check,p_bet = float(row["p_check"]),float(row["p_bet"])
    played_check = row["move"]=="check"
    old,new = (p_check,p_check/2) if played_check else (p_bet,p_bet+p_check/2)
    return (new/old-1)*net


def rebuild():
    report = json.loads((DATA/"a_consistency_report.json").read_bytes())
    for name,digest in report["exports_sha256"].items():
        if hashlib.sha256((DATA/("a_consistency_"+name)).read_bytes()).hexdigest()!=digest:
            raise ValueError(f"Export checksum differs for {name}")
    hands = read_csv("a_consistency_hands.csv")
    cases = read_csv("a_consistency_cases.csv")
    design = json.loads((DATA/"a_consistency_manifest.json").read_bytes())
    if len(hands)!=design["hands"] or set(design["counterfactuals"])!=set(LABELS):
        raise ValueError("Wrong hand population or probe family")
    for i,h in enumerate(hands,1):
        if (int(h["hand"]),int(h["seed"]))!=(i,design["seed"]+i-1):
            raise ValueError("Incomplete hand sequence")
    y = np.array([float(h["net_bb"]) for h in hands])
    primary = limits(y,.95)
    np.testing.assert_allclose(primary,[report["rate"]["mean"],*report["rate"]["ci"]])
    blocks = y.reshape(100,100).sum(axis=1)
    thousands = y.reshape(10,1000).mean(axis=1)*100
    np.testing.assert_allclose(blocks,report["blocks_100"])
    np.testing.assert_allclose(thousands,report["thousands"])
    eq = np.r_[0,y.cumsum()]
    trough = int(np.argmax(np.maximum.accumulate(eq)-eq))
    peak = int(np.argmax(eq[:trough+1]))
    draw = eq[peak]-eq[trough]
    if report["max_drawdown"]!={"bb":draw,"from_hand":peak,"to_hand":trough}:
        raise ValueError("Drawdown differs")
    attrs = {}
    for field,groups in report["breakdown"].items():
        actual = defaultdict(list)
        for h,net in zip(hands,y,strict=True):
            actual[h[field]].append(net)
        if actual.keys()!=groups.keys():
            raise ValueError(f"Mismatch in {field}")
        for name,values in actual.items():
            group = groups[name]
            np.testing.assert_allclose([len(values),sum(values),sum(values)/100,100*np.mean(values)],
                                       [group[k] for k in ("hands","net_bb","bb100_contribution","bb100_within")])
        attrs[field]=groups
    pot_rows = [[label,fmt(attrs["pot_band"][k]["hands"],0),fmt(attrs["pot_band"][k]["net_bb"],1,True),
                 fmt(attrs["pot_band"][k]["bb100_contribution"],2,True)] for k,label in POTS.items()]
    table("a-consistency-pots.tex","RefPotRows",pot_rows)
    big_button = [net for h,net in zip(hands,y,strict=True) if h["pot_band"]==">=100" and h["seat"]=="button_sb"]
    big_blind = [net for h,net in zip(hands,y,strict=True) if h["pot_band"]==">=100" and h["seat"]=="big_blind"]
    probe_rows, passes = [], []
    for name,label in LABELS.items():
        subset = [r for r in cases if r["probe"]==name]
        v = np.zeros(len(y))
        visited = set()
        for r in subset:
            idx = int(r["hand"])-1
            if idx in visited or y[idx]!=float(r["net_bb"]):
                raise ValueError("Incorrect case ID or settlement")
            visited.add(idx)
            v[idx]=effect(r)
            np.testing.assert_allclose(v[idx],float(r["gain_bb"]),atol=1e-10)
        est = limits(v,.99)
        registered = report["probes"][name]
        np.testing.assert_allclose(est,[registered["mean"],*registered["ci"]],atol=1e-10)
        if len(subset)!=registered["eligible"]:
            raise ValueError("Trigger count differs")
        if est[1]>0:
            passes.append(label)
        probe_rows.append([label,fmt(len(subset),0),*(fmt(x,2,True) for x in est)])
    table("a-consistency-probes.tex","RefProbeRows",probe_rows)
    passed = "Positive lower bounds support the following prospective changes. "+", ".join(passes)+"." if passes else "All five lower bounds were at or below zero."
    if primary[1]>0:
        result = "The lower bound exceeds zero."
    elif primary[1]>-10:
        result = "The lower bound exceeds the registered competitive margin of $-10$ BB/100."
    elif primary[2]<-10:
        result = "The registered competitive margin of $-10$ BB/100 lies above the upper bound."
    else:
        result = "The lower bound falls short of the registered competitive margin of $-10$ BB/100."
    macro_file("a-consistency.tex",{
        "RefRate":fmt(primary[0],2,True),"RefLo":fmt(primary[1],2,True),"RefHi":fmt(primary[2],2,True),
        "RefNet":fmt(y.sum(),1,True),"RefDecisions":fmt(sum(int(h["decisions"]) for h in hands),0),
        "RefWins":fmt(sum(y>0),0),"RefLosses":fmt(sum(y<0),0),"RefTies":fmt(sum(y==0),0),
        "RefPositive":str(sum(blocks>0)),"RefDraw":fmt(draw,1),"RefPeak":fmt(peak,0),"RefTrough":fmt(trough,0),
        "RefFirst":fmt(thousands[:5].mean(),2,True),"RefSecond":fmt(thousands[5:].mean(),2,True),
        "RefBB":fmt(attrs["seat"]["big_blind"]["bb100_within"],2,True),
        "RefBTN":fmt(attrs["seat"]["button_sb"]["bb100_within"],2,True),
        "RefBigBtnHands":fmt(len(big_button),0),"RefBigBtnNet":fmt(sum(big_button),1,True),
        "RefBigBlindHands":fmt(len(big_blind),0),"RefBigBlindNet":fmt(sum(big_blind),1,True),
        "RefResult":result,"RefPassed":passed})
    fig,(curve,bar) = plt.subplots(2,1,figsize=(7.0,3.9),layout="constrained",height_ratios=[1.45,1])
    curve.plot(np.arange(len(eq)),eq,color=FOREST,lw=.85)
    curve.scatter([peak,trough],[eq[peak],eq[trough]],s=15,color=COPPER,zorder=3)
    curve.set(xlabel="Hands settled",ylabel="Net big blinds",xlim=(0,len(y)))
    bar.bar(range(1,11),thousands,color=[FOREST if v>=0 else COPPER for v in thousands],width=.65)
    bar.set(xlabel="Consecutive 1,000-hand batches",ylabel="BB / 100",xticks=range(1,11))
    for ax in (curve,bar):
        ax.axhline(0,color="#435958",lw=.55)
        ax.grid(axis="y",alpha=.15)
    save(fig,"a-consistency")


if __name__=="__main__":
    rebuild()
