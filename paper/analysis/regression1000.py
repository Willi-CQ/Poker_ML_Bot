"""Reconstruct direct-deployment and stratified follow-up results from public features and settlements."""

from hashlib import sha256
import json

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t, ttest_ind

from raise_curriculum import design, numeric, read, shift
from raise_study import DATA, FOREST, COPPER, fmt, macro_file, save, table


def hand_blocks(rows, models, length, direct):
    d = {k:numeric(rows,k) for k in ("price","pot","button","opp_raise","aggression","equity","paired","flush")}
    x = design(d)
    f = {k:shift(x,models[k]) for k in ("weighted","previous","raw")}
    for key,values in f.items():
        np.testing.assert_allclose(values,numeric(rows,key if direct else key+"_fraction"),atol=1e-9)
    if direct:
        np.testing.assert_allclose(numeric(rows,"parent_raise")*(1-f["weighted"]),numeric(rows,"candidate_raise"),atol=1e-6)
    raised = np.array([r["move"]=="raise" if direct else True for r in rows],dtype=bool)
    paid = [r for r,v in zip(rows,raised) if v]
    unit = numeric(paid,"flat")-numeric(paid,"played")
    np.testing.assert_allclose(unit,numeric(paid,"gain"),atol=1e-9)
    if direct:
        unit /= 1-f["weighted"][raised]
    hands = np.array([int(r["hand"])-1 for r in paid],dtype=int)
    assert len(np.unique(hands))==len(hands) and np.all((hands>=0)&(hands<length))
    result = {}
    for name,control in (("previous",f["previous"]),("raw",f["raw"]),("minimum",np.zeros(len(rows)))):
        values = np.zeros(length)
        values[hands] = (f["weighted"]-control)[raised]*unit
        result[name] = values.reshape(-1,100).sum(axis=1)
    return result


def validate(observed,expected):
    np.testing.assert_allclose(observed,[expected["mean"],*expected["ci"]],atol=1e-8)


def sample_ci(a,level):
    center = a.mean()
    radius = a.std(ddof=1)/np.sqrt(len(a))*t.ppf((1+level)/2,len(a)-1)
    return [center,center-radius,center+radius]


def rebuild():
    path = lambda name:DATA/("regression1000_"+name)
    report = json.loads(path("report.json").read_bytes())
    manifest = json.loads(path("manifest.json").read_bytes())
    for file in ("manifest.json","opportunities.csv","hands.csv"):
        assert sha256(path(file).read_bytes()).hexdigest()==report["sha256"][file]
    for key,file in (("candidate","frequency_candidate.json"),("controls","frequency_controls.json"),("previous","curriculum_candidate.json")):
        assert sha256((DATA/file).read_bytes()).hexdigest()==manifest[key]
    models = json.loads((DATA/"frequency_controls.json").read_bytes())
    rows,hands = read(path("opportunities.csv")),read(path("hands.csv"))
    assert [int(r["seed"]) for r in hands]==list(range(5900000,5901000))
    assert [int(r["hand"]) for r in rows]==[int(r["hand"]) for r in hands if int(r["eligible"])]
    assert len(rows)==report["eligible"] and sum(r["move"]=="raise" for r in rows)==report["actual_first_raises"]
    old = hand_blocks(read(DATA/"frequency_fresh_cases.csv"),models,3000,False)
    new = hand_blocks(rows,models,1000,True)
    cash = numeric(hands,"net_bb")
    assert [int((cash>0).sum()),int((cash<0).sum()),int((cash==0).sum())]==[report[k] for k in ("wins","losses","ties")]
    absolute = sample_ci(cash.reshape(-1,100).sum(axis=1),.95)
    validate(absolute,report["observed_bb100"])
    assert cash.sum()==report["net_bb"]
    comparison = []
    for key,label in (("previous","Previous mixed policy"),("raw","Same fit without correction"),("minimum","Parent minimum raise")):
        level = .95 if key=="minimum" else .975
        fresh = sample_ci(new[key],level)
        validate(fresh,report["fresh"][key])
        a,b = .75*old[key],-.25*new[key]
        center = a.mean()-b.mean()
        if a.var()==0 and b.var()==0:
            pooled = [center,center,center]
        else:
            ci = ttest_ind(a,b,equal_var=False).confidence_interval(confidence_level=level)
            pooled = [center,ci.low,ci.high]
        validate(pooled,report["pooled"][key])
        comparison.append([label,*(fmt(v,2,True) for v in fresh+pooled)])
    table("regression1000-comparison.tex","RegRows",comparison)
    macro_file("regression1000.tex",{"RegNet":fmt(cash.sum(),1,True),"RegRate":fmt(absolute[0],2,True),
               "RegLow":fmt(absolute[1],2,True),"RegHigh":fmt(absolute[2],2,True),"RegEligible":str(len(rows)),
               "RegRaises":str(report["actual_first_raises"]),"RegDear":str(report["expensive_eligible"]),
               "RegDearRaised":str(report["expensive_raises"]),"RegMoves":fmt(report["decisions"],0)})
    fig,ax = plt.subplots(figsize=(6.8,1.95),layout="constrained")
    ax.axhline(0,color="0.55",linewidth=.7)
    ax.plot(np.arange(1001),np.r_[0.,cash.cumsum()],color=FOREST,linewidth=1)
    ax.scatter([1000],[cash.sum()],color=COPPER,s=15,zorder=3)
    ax.set(xlabel="New server deals",ylabel="Cumulative net BB",xlim=(0,1000))
    save(fig,"regression1000-bankroll")
    print("Reproduced direct 1,000-hand bankroll, both controlled comparisons and the 4,000-hand intervals")


if __name__=="__main__":
    rebuild()
