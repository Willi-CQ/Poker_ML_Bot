"""Independent reconstruction of the one-decision intervention and blocked trial."""
from pathlib import Path
import csv
import json

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit
from scipy.stats import norm, t

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"data"
GEN = ROOT/"generated"
FIG = ROOT/"figures"
FOREST, COPPER, INK, SILVER = "#126d64", "#aa4d2c", "#18373a", "#b4c8c1"
STREETS = ("flop","turn","river")


def read_csv(name):
    with (DATA/name).open(encoding="utf8",newline="") as stream:
        return list(csv.DictReader(stream))


def macro_file(name, values):
    (GEN/name).write_text("".join(r"\newcommand{"+"\\"+k+"}{"+v+"}\n" for k,v in values.items()),encoding="utf8")


def table(name, command, rows):
    body = "".join(" & ".join(map(str,row))+r" \\%"+"\n" for row in rows)
    (GEN/name).write_text(r"\newcommand{"+"\\"+command+"}{%\n"+body+"}\n",encoding="utf8")


def fmt(x, digits=2, signed=False):
    return format(x, ("+" if signed else "") + ",."+str(digits)+"f")


def save(fig,stem):
    fig.savefig(FIG/(stem+".pdf"),bbox_inches="tight",pad_inches=.075,metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


def blocked(values):
    v=np.asarray(values,dtype=float)
    h=t.ppf(.975,len(v)-1)*np.std(v,ddof=1)/np.sqrt(len(v))
    return {"estimate":float(v.mean()),"ci":[float(v.mean()-h),float(v.mean()+h)],"blocks":v.tolist()}


def unit_effect(row, model):
    x=np.array([float(row[k]) for k in model["features"]])
    q=float(model["cap"]*expit(x @ model["coefficients"]/model["temperature_bb"]))
    capacity=float(row["p_raise"])
    if row["street"]!="river":
        capacity=min(capacity,float(row["p_call"]))
    g=float(row["unit_delta_bb"])
    return q*g, model["cap"]*.5*g, q*capacity


def influence(rows, arm_difference, replay):
    """Describe sensitivity with the fixed trial and show the two extreme river calls."""
    cases = [r for r in rows if r["street"] == "river" and r["move"] == "raise"]
    if not cases:
        raise ValueError("No settled reference river raises in the sample")
    ordered = sorted(cases, key=lambda r: float(r["unit_delta_bb"]))
    illustrations = []
    for label, r in (("Lowest", ordered[0]), ("Highest", ordered[-1])):
        net = float(r["net_bb"])
        gain = float(r["unit_delta_bb"])
        illustrations.append((label, r["hand"], r["hero"], r["board"], fmt(float(r["price_bb"]), 1),
                              fmt(net, 1, True), fmt(net + gain, 1, True)))
    table("raise-cases.tex", "RaiseCases", illustrations)
    values = np.array(arm_difference["blocks"])
    omitted = (values.sum() - values) / (len(values) - 1)
    live_se = values.std(ddof=1) / np.sqrt(len(values))
    replay_se = np.std(replay["blocks"], ddof=1) / np.sqrt(len(values))
    return {"river_raises": len(cases), "river_extremes": [int(ordered[i]["hand"]) for i in (0, -1)],
            "leave_one_block_out": [float(omitted.min()), float(omitted.max())],
            "live_se": float(live_se), "replay_se": float(replay_se),
            "normal_mde80": float((norm.ppf(.975) + norm.ppf(.8)) * live_se)}


def tail_coverage(rows):
    """Count reached opportunities and preserve the winning counterparts to large losses."""
    arms = {}
    for k in ("continued", "starting"):
        group = [r for r in rows if r["arm"] == k]
        losses = [r for r in group if float(r["net_bb"]) <= -50.]
        wins = [r for r in group if float(r["net_bb"]) >= 50.]
        if any(not r["commit_move"] for r in losses + wins):
            raise ValueError("Large absolute payoff without 50 BB previously invested")
        arms[k] = {"losses": len(losses), "unreached_losses": sum(not r["street"] for r in losses),
                   "wins": len(wins), "unreached_wins": sum(not r["street"] for r in wins),
                   "losses_by_trigger_street": {s: sum(r["street"] == s for r in losses) for s in STREETS},
                   "wins_by_trigger_street": {s: sum(r["street"] == s for r in wins) for s in STREETS}}
    table("raise-coverage.tex", "RaiseCoverage", [
        (name, s["losses"], s["unreached_losses"], s["wins"], s["unreached_wins"])
        for name, s in zip(("Raise control", "Guarded reference"), arms.values(), strict=True)])
    outside = [r for r in rows if not r["street"] and r["commit_move"]]
    groups = {}
    for move in sorted({r["commit_move"] for r in outside}):
        values = np.array([float(r["net_bb"]) for r in outside if r["commit_move"] == move])
        groups[move] = {"hands": len(values), "losses": int(sum(values <= -50)), "wins": int(sum(values >= 50)),
                        "net_bb": float(sum(values))}
    assert sum(g["losses"] for g in groups.values()) == sum(a["unreached_losses"] for a in arms.values())
    table("raise-outside.tex", "RaiseOutside", [(move.title(), v["hands"], v["losses"], v["wins"], fmt(v["net_bb"], 1, True))
                                               for move, v in groups.items()])
    return {"arms": arms, "unreached_commitments": groups}


def fit_diagnostics(model):
    rows=read_csv("raise_fit_cases.csv")
    training=[r for r in rows if int(r["hand"])<=3000]
    x=np.array([[float(r[k]) for k in model["features"]] for r in training])
    y=np.array([float(r["unit_delta_bb"]) for r in training])
    coef=np.linalg.solve(x.T@x+model["ridge"]*np.eye(x.shape[1]),x.T@y)
    np.testing.assert_allclose(coef,model["coefficients"],atol=1e-6)
    names=("Intercept","Uniform equity","River","Turn","Price fraction","Facing a raise")
    table("raise-coefficients.tex","RaiseCoefficients",[(name,fmt(w,3,True)) for name,w in zip(names,coef,strict=True)])
    splits=(("train","Fit",1,3000),("validation","Validation",3001,4000),("internal_test","Internal test",4001,5000))
    display=[]
    for key,title,lo,hi in splits:
        part=[r for r in rows if lo<=int(r["hand"])<=hi]
        estimated=100*sum(unit_effect(r,model)[0] for r in part)/(hi-lo+1)
        np.testing.assert_allclose(estimated,model[key]["delta_bb100"],atol=1e-6)
        display.append((title,fmt(hi-lo+1,0),len(part),fmt(estimated,2,True)))
    table("raise-fit.tex","RaiseFitTable",display)

    fig,ax=plt.subplots(figsize=(7.1,2.7),layout="constrained")
    eq=np.linspace(0,1,101)
    for street,style,color in zip(STREETS,("--",":","-"),(COPPER,INK,FOREST)):
        mat=np.array([[1,2*u-1,street=="river",street=="turn",2*.25-1,0] for u in eq])
        q=model["cap"]*expit(mat@coef/model["temperature_bb"])
        available=.55 if street=="river" else .08
        ax.plot(100*eq,100*q*available,ls=style,color=color,lw=2.2,label=street.title())
    ax.set(xlabel="Uniform equity (%)",ylabel="Raise mass moved to call (pp)",ylim=(0,None))
    ax.legend(frameon=False,ncols=3);ax.grid(axis="y",alpha=.2)
    save(fig,"raise-surface")


def trial_figures(arm_values, contrast, replay, street_stats):
    fig,ax=plt.subplots(figsize=(8.1,2.2),layout="constrained")
    for k,title,color,style in (("continued","Raise control",FOREST,"-"),("starting","Guarded reference",COPPER,"--")):
        cumulative=np.r_[0,np.cumsum(arm_values[k])]
        ax.plot(cumulative,color=color,lw=1.15,ls=style,label=title)
        ax.scatter([len(cumulative)-1],[cumulative[-1]],c=color,s=20,zorder=3)
    ax.axhline(0,color=INK,lw=.6);ax.grid(axis="y",alpha=.17)
    ax.set(xlabel="Hands per policy",ylabel="Cumulative net (BB)",xlim=(0,len(arm_values["starting"])))
    ax.legend(frameon=False,ncols=2,fontsize=8)
    save(fig,"raise-path")

    fig,axs=plt.subplots(2,1,figsize=(7.2,3.7),sharex=True,layout="constrained")
    for ax,values,label in zip(axs,(contrast["blocks"],replay["blocks"]),("Live A − B (bb/100)","Parent replay (bb/100)")):
        v=np.array(values); ax.bar(np.arange(1,11),v,color=np.where(v<0,COPPER,FOREST),width=.62)
        ax.axhline(0,color=INK,lw=.75);ax.set_ylabel(label);ax.grid(axis="y",alpha=.18)
    axs[1].set(xticks=np.arange(1,11),xlabel="Chronological block / 500 deals, equally divided between arms")
    save(fig,"raise-blocks")

    fig,axs=plt.subplots(1,2,figsize=(7.2,2.35),layout="constrained")
    x=np.arange(3)
    for ax,key,label in ((axs[0],"mass","Expected raise-to-call switches"),(axs[1],"delta","Contribution (bb/100 dealt)")):
        vals=[street_stats[k][key] for k in STREETS]
        ax.bar(x,vals,color=[FOREST if v>=0 else COPPER for v in vals],width=.55)
        ax.axhline(0,color=INK,lw=.7);ax.set_xticks(x,[k.title() for k in STREETS])
        ax.set_ylabel(label,fontsize=8);ax.grid(axis="y",alpha=.18)
    save(fig,"raise-exposure")


def rebuild():
    model=json.loads((DATA/"raise_fit.json").read_bytes())
    fit_diagnostics(model)
    if not (DATA/"raise_trial.json").exists():
        return
    protocol=json.loads((DATA/"raise_trial.json").read_bytes())
    audit=protocol["result"]
    rows=read_csv("raise_hands.csv")
    if len(rows)!=5000 or protocol["design"]["candidate_sha256"]!=model["candidate_sha256"]:
        raise ValueError("Incomplete trial or unexpected checkpoint")
    arm_values={k:[] for k in ("continued","starting")}
    for i,r in enumerate(rows):
        expected="continued" if i%4 in (0,3) else "starting"
        split = "train" if i < 3000 else "validation" if i < 4000 else "test"
        if (r["arm"]!=expected or int(r["hand"])!=i+1 or int(r["policy_seed"])!=protocol["design"]["seed"]+i
                or r["split"]!=split):
            raise ValueError("Wrong trial order, policy seed or chronological split")
        arm_values[expected].append(float(r["net_bb"]))
    rates={k:np.array(v).reshape(10,250).mean(axis=1)*100 for k,v in arm_values.items()}
    contrast=blocked(rates["continued"]-rates["starting"])
    ref=[r for r in rows if r["arm"]=="starting"]
    eff=np.array([unit_effect(r,model) if r["street"] else (0.,0.,0.) for r in ref])
    rb=100*eff[:,:2].reshape(10,250,2).mean(axis=1)
    replay, fixed, learned=blocked(rb[:,0]),blocked(rb[:,1]),blocked(rb[:,0]-rb[:,1])
    np.testing.assert_allclose(contrast["ci"],audit["primary"]["ci95"],atol=1e-8)
    np.testing.assert_allclose(replay["ci"],audit["parent_replay"]["ci95"],atol=1e-7)
    street_stats={}
    for street in STREETS:
        idx=[i for i,r in enumerate(ref) if r["street"]==street]
        street_stats[street]={"n":len(idx),"mass":float(eff[idx,2].sum()),
                             "delta":float(eff[idx,0].sum()*100/len(ref))}
    trial_figures(arm_values,contrast,replay,street_stats)
    sensitivity = influence(ref,contrast,replay)
    result={"primary":contrast,"parent_replay":replay,"constant_rule":fixed,"learned_minus_constant":learned,
            "sensitivity":sensitivity,"tail_coverage":tail_coverage(rows),
            "reference_street":street_stats,"arms":{k:blocked(v) for k,v in rates.items()}}
    for k, v in rates.items():
        result["arms"][k]["positive_blocks"] = int(sum(v > 0))
        result["arms"][k]["half_rates"] = [float(w.mean()) for w in np.array_split(v,2)]
    (GEN/"raise-metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    totals={k:sum(v) for k,v in arm_values.items()}
    table("raise-arms.tex","RaiseArms",[(label,fmt(totals[k],1,True),fmt(rates[k].mean(),2,True),
              fmt(result["arms"][k]["ci"][0]),fmt(result["arms"][k]["ci"][1]))
              for k,label in (("continued","Raise control"),("starting","Guarded reference"))])
    table("raise-replay.tex","RaiseReplay",[(label,fmt(s["estimate"],2,True),fmt(s["ci"][0]),fmt(s["ci"][1]))
              for label,s in (("Learned controller",replay),("Constant controller",fixed),("Learned minus constant",learned))])
    table("raise-streets.tex","RaiseStreets",[(k.title(),s["n"],fmt(s["mass"]),fmt(s["delta"],2,True)) for k,s in street_stats.items()])
    decisions=sum(audit["replayed_decisions"].values())
    lo,hi=contrast["ci"]
    verdict=("The primary interval favours the candidate." if lo>0 else "The primary interval favours the reference." if hi<0
             else "The primary interval includes zero.")
    a_lo,a_hi = result["arms"]["continued"]["ci"]
    absolute = ("The candidate's interval lies above break-even." if a_lo>0 else
                "The candidate's interval lies below break-even." if a_hi<0 else
                "The candidate's interval spans both a loss and a positive return.")
    l_lo,l_hi = learned["ci"]
    tail = result["tail_coverage"]["arms"]["continued"]
    fit_verdict = ("The paired ablation favours using the fitted score." if l_lo>0 else
                   "The paired ablation favours the constant reduction." if l_hi<0 else
                   "The paired ablation leaves the contribution of fitting the score unresolved.")
    macro_file("raise-trial.tex",{"TrialDelta":fmt(contrast["estimate"],2,True),"TrialLo":fmt(lo),"TrialHi":fmt(hi),
                "TrialCandidate":fmt(rates["continued"].mean(),2,True),"TrialParent":fmt(rates["starting"].mean(),2,True),
                "TrialReplay":fmt(replay["estimate"],2,True),"TrialLearned":fmt(learned["estimate"],2,True),
                "TrialDecisions":fmt(decisions,0),"TrialReached":str(sum(s["n"] for s in street_stats.values())),
                "TrialSwitches":fmt(eff[:,2].sum(),2),"TrialVerdict":verdict,
                "TrialAbsoluteVerdict":absolute,"TrialFitVerdict":fit_verdict,
                "TrialTailLosses":str(tail["losses"]),"TrialTurnLosses":str(tail["losses_by_trigger_street"]["turn"]),
                "TrialFlopLosses":str(tail["losses_by_trigger_street"]["flop"]),
                "TrialEarlyWins":str(sum(tail["wins_by_trigger_street"][s] for s in ("flop","turn"))),
                "TrialCandidateSpots":str(sum(audit["opportunities"]["continued"].values())),
                "TrialPositive":str(sum(v>0 for v in contrast["blocks"])),
                "TrialProfitBlocks":str(result["arms"]["continued"]["positive_blocks"]),
                "TrialHalfOne":fmt(result["arms"]["continued"]["half_rates"][0],2,True),
                "TrialHalfTwo":fmt(result["arms"]["continued"]["half_rates"][1],2,True),
                "TrialRiverRaises":str(sensitivity["river_raises"]),"TrialLiveSE":fmt(sensitivity["live_se"]),
                "TrialReplaySE":fmt(sensitivity["replay_se"]),"TrialLiveMDE":fmt(sensitivity["normal_mde80"]),
                "TrialLeaveLo":fmt(sensitivity["leave_one_block_out"][0],2,True),
                "TrialLeaveHi":fmt(sensitivity["leave_one_block_out"][1],2,True),
                "TrialCandidateSB":str(audit["arms"]["continued"]["seats"].get("button_sb",0)),
                "TrialParentSB":str(audit["arms"]["starting"]["seats"].get("button_sb",0))})

