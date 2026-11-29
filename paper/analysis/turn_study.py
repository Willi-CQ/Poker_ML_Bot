"""Rebuild both turn challengers from their portable training and evaluation tables."""

import json
import matplotlib.pyplot as plt
import numpy as np

from raise_study import DATA, GEN, COPPER, FOREST, INK, blocked, fmt, macro_file, read_csv, save, table


def index(st, move):
    eq, odds, raised = st
    return (int(eq>=.35)+int(eq>=.60), int(odds>=.25-1e-9), int(raised),int(move=="raise"))


def rates_for(x, beta):
    base = beta[0] + x[1]*beta[1] + x[4]*beta[2] + x[5]*beta[3]
    return .5*np.clip((base+np.array([0.,beta[4]]))/50.,0.,1.)


def fit_check(source):
    fit, pressure = source["fit"],source["pressure"]
    rows = [r for r in source["fit_cases"] if r["hand"]<=3000 and r["move"]!="fold"]
    x = np.array([[1.,r["x"][1],r["x"][4],r["x"][5],float(r["move"]=="raise")] for r in rows])
    weight=np.array([r["parent_probability"]/r["behavior_probability"] for r in rows])
    y=np.array([r["training_gain_bb"] for r in rows])
    beta=np.linalg.solve((x.T*weight)@x+fit["ridge"]*np.eye(x.shape[1]),x.T@(weight*y))
    np.testing.assert_allclose(beta,fit["weights"])
    n=np.zeros((3,2,2,2)); total=np.zeros_like(n)
    for r in source["pressure_cases"]:
        if r["hand"]<=3000 and r["move"]!="fold":
            k=index(r["state"],r["move"])
            n[k]+=1
            total[k]+=r["training_gain_bb"]
    cells=.5*np.clip(total/((n+8.)*25.),0.,1.)
    np.testing.assert_array_equal(n,pressure["counts"])
    np.testing.assert_allclose(cells,pressure["rates"])
    split_rows=[]
    for title,key,lo,hi in (("Fit","train",1,3000),("Validation","validation",3001,4000),
                             ("Internal test","internal_test",4001,5000)):
        f=fit["splits"][key];g=pressure["splits"][key]
        late_cases=[r for r in source["fit_cases"] if lo<=r["hand"]<=hi]
        early_cases=[r for r in source["pressure_cases"] if lo<=r["hand"]<=hi]
        late=sum(rates_for(r["x"],beta)[int(r["move"]=="raise")] * r["ratio"] * r["fold_gain_bb"]
                 for r in late_cases if r["move"]!="fold")
        early=sum(cells[index(r["state"],r["move"])] * r["fold_gain_bb"] for r in early_cases if r["move"]!="fold")
        np.testing.assert_allclose([late*100/f["hands"],early*100/g["hands"]],[f["replay_bb100"],g["delta_bb100"]])
        if len(late_cases)!=f["spots"] or len(early_cases)!=g["reached"]:raise ValueError("Turn source split mismatch")
        split_rows.append((title, f["spots"],fmt(f["replay_bb100"],3,True),g["reached"],fmt(g["delta_bb100"],3,True)))
    table("turn-splits.tex","TurnSplits",split_rows)
    return beta,cells


def check_constant(beta, protocol):
    old=json.loads((DATA/"raise_fit.json").read_bytes())
    mass=capacity=0.
    for name in ("raise_fit_cases.csv","raise_hands.csv"):
        for r in read_csv(name):
            if r["street"]!="turn" or int(r["hand"])>3000: continue
            x=[float(r[k]) for k in old["features"]]
            pc,pr=float(r["p_call"]),float(r["p_raise"])
            if r.get("arm")!="continued":
                q=old["cap"]/(1+np.exp(-np.dot(x,old["coefficients"])/old["temperature_bb"]))
                shift=q*min(pc,pr)
                pc,pr=pc+shift,pr-shift
            capacity+=pc+pr
            mass+=np.dot([pc,pr],rates_for(x,beta))
    np.testing.assert_allclose([mass,capacity,mass/capacity],
                               [protocol["learned_mass"],protocol["continuation_mass"],protocol["constant_fraction"]])


def compute():
    source=json.loads((DATA/"turn_fit.json").read_bytes())
    beta,cells=fit_check(source)
    if not (DATA/"turn_trial.json").exists():
        return
    trial=json.loads((DATA/"turn_trial.json").read_bytes())
    diagnostic=json.loads((DATA/"turn_ablation_protocol.json").read_bytes())
    check_constant(beta,diagnostic)
    q0=diagnostic["constant_fraction"]
    rows=read_csv("turn_hands.csv")
    if len(rows)!=5000: raise ValueError("Incomplete turn trial")
    earlier_seeds=[int(r["policy_seed"]) for name in ("hands.csv","raise_hands.csv") for r in read_csv(name)]
    all_seeds=earlier_seeds+[int(r["seed"]) for r in rows]
    if len(all_seeds)!=34500 or len(set(all_seeds))!=len(all_seeds):
        raise ValueError("Repeated policy seed or unexpected hand count across the three study tables")
    scores={k:[] for k in ("paired","integrated","constant","learned_minus_constant","pressure")}
    net={"continued":[],"starting":[]}
    exposure={k:{"spots":0,"mass":0.,"continuations_scored":0,"nonzero_payoffs":0} for k in ("continued","starting","pressure")}
    empirical_bounds={k:np.zeros(2) for k in ("late","pressure")}
    examples=[]
    cell_stats={}
    for i,r in enumerate(rows):
        arm=r["arm"]
        expected_split="train" if i<3000 else "validation" if i<4000 else "test"
        if (r["split"]!=expected_split or arm!=("continued" if i%4 in (0,3) else "starting") or int(r["hand"])!=i+1
                or int(r["seed"])!=trial["design"]["seed"]+i):
            raise ValueError("Turn trial order differs")
        net[arm].append(float(r["net_bb"]))
        delta=integrated=constant=0.
        if r["street"]:
            st=[1.,2*float(r["equity"])-1,0.,1.,2*float(r["pot_odds"])-1,float(r["vs_raise"])]
            q=rates_for(st,beta)
            p=np.array([float(r["p_call"]),float(r["p_raise"])])
            on_new=arm=="continued"
            reach=exposure[arm]
            reach["spots"]+=1
            mass=float(np.dot(p/(1.-q) if on_new else p,q))
            reach["mass"]+=mass
            stake=float(r["invested_bb"])
            empirical_bounds["late"]+=mass*np.array([-200.-stake,200.-stake])*100/5000
            if r["move"]!="fold":
                a=int(r["move"]=="raise")
                z=1.-q[a] if on_new else 1.
                gain=float(r["raw_gain_bb"])
                delta=q[a]*gain/z
                integrated=q[a]*float(r["training_gain_bb"])/z
                constant=q0*gain/z
                reach["continuations_scored"]+=int(q[a]>0)
                reach["nonzero_payoffs"]+=int(delta!=0.)
        for k,v in (("paired",delta),("integrated",integrated),("constant",constant),("learned_minus_constant",delta-constant)):
            scores[k].append(v)
        np.testing.assert_allclose([delta,integrated],[float(r["logged_paired_bb"]),float(r["logged_integrated_bb"])],atol=1e-8)
        if arm=="starting":
            shadow=mass=0.
            if r["pressure_move"]:
                s=[float(r["pressure_equity"]),float(r["pressure_odds"]),int(r["pressure_vs_raise"])]
                m=r["pressure_move"]
                pc,pr=float(r["pressure_p_call"]),float(r["pressure_p_raise"])
                mass=pc*cells[index(s,"call")]+pr*cells[index(s,"raise")]
                q=cells[index(s,m)] if m!="fold" else 0.
                gain=float(r["pressure_gain_bb"])
                shadow=q*gain
                reach=exposure["pressure"]
                reach["spots"]+=1
                reach["mass"]+=float(mass)
                stake=float(r["pressure_invested_bb"])
                empirical_bounds["pressure"]+=mass*np.array([-200.-stake,200.-stake])*100/2500
                reach["continuations_scored"]+=int(q>0)
                reach["nonzero_payoffs"]+=int(shadow!=0.)
                if q>0:
                    category="/".join(map(str,index(s,m)))
                    group=cell_stats.setdefault(category,{"cases":0,"positive":0,"negative":0,"weighted_delta_bb":0.})
                    group["cases"]+=1
                    group["positive"]+=int(shadow>0)
                    group["negative"]+=int(shadow<0)
                    group["weighted_delta_bb"]+=float(shadow)
                if shadow!=0:
                    examples.append({"hand":int(r["hand"]),"move":m,"q":float(q),"gain_bb":gain,"weighted_bb":float(shadow)})
            np.testing.assert_allclose([shadow,mass],[float(r["pressure_secondary_bb"]),float(r["pressure_mass"])],atol=1e-8)
            scores["pressure"].append(shadow)
    estimates={}
    for key,items in {**scores,**net}.items():
        estimates[key]=blocked(100*np.asarray(items).reshape(10,-1).mean(axis=1))
    estimates["difference"]=blocked(np.subtract(estimates["continued"]["blocks"],estimates["starting"]["blocks"]))
    estimates["pressure_absolute"]=blocked(np.add(estimates["starting"]["blocks"],estimates["pressure"]["blocks"]))
    previous=json.loads((DATA/"raise_trial.json").read_bytes())
    if previous["design"]["candidate_sha256"]!=trial["design"]["parent_sha256"]:
        raise ValueError("Different raise-control checkpoints across the two runs")
    pooled=blocked(previous["result"]["arms"]["continued"]["block_rates"]+estimates["starting"]["blocks"])
    for key,g in trial["result"]["metrics"].items():
        np.testing.assert_allclose(estimates[key]["blocks"],g["block_rates"],atol=1e-7)
        np.testing.assert_allclose(estimates[key]["ci"],g["ci95"],atol=1e-7)
    np.testing.assert_allclose(estimates["pressure"]["ci"],trial["pressure"]["paired"]["ci95"],atol=1e-7)
    extreme=sorted(examples,key=lambda c:c["weighted_bb"])
    cases=[extreme[0],extreme[-1]] if extreme else []
    distinct_cases={v["hand"]:v for v in cases}
    table("turn-cases.tex","TurnCases",[(v["hand"],v["move"].title(),fmt(100*v["q"],1),
          fmt(v["gain_bb"],1,True),fmt(v["weighted_bb"],2,True)) for v in distinct_cases.values()])
    result={"metrics":estimates,"exposure":exposure,"pressure_extremes":cases,"pressure_cells":cell_stats,
            "pooled_raise_control":pooled,
            "state_conditional_bounds":{k:v.tolist() for k,v in empirical_bounds.items()},
            "positive_candidate_blocks":sum(v>0 for v in estimates["continued"]["blocks"]),
            "nonzero_primary_blocks":sum(v!=0 for v in estimates["paired"]["blocks"]),
            "constant_fraction":q0,"total_decisions":sum(trial["result"]["verified_decisions"].values())}
    (GEN/"turn-metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    keys=(("paired","Late filter, paired"),("integrated","Integrated river"),("constant","Constant reduction"),
          ("learned_minus_constant","Learned minus constant"),("pressure","Earlier filter, shadow"))
    table("turn-results.tex","TurnResults",[(title,fmt(estimates[k]["estimate"],3,True),
          fmt(estimates[k]["ci"][0],3,True),fmt(estimates[k]["ci"][1],3,True)) for k,title in keys])
    table("turn-arms.tex","TurnArms",[(title,fmt(sum(net[k]),1,True),fmt(estimates[k]["estimate"],2,True),
          fmt(estimates[k]["ci"][0]),fmt(estimates[k]["ci"][1])) for k,title in (("continued","Late turn filter"),("starting","Raise control"))])
    es=exposure
    p=estimates["paired"]; sh=estimates["pressure"]
    macro_file("turn-numbers.tex",{"TurnPrimary":fmt(p["estimate"],3,True),"TurnLo":fmt(p["ci"][0],3,True),
               "TurnHi":fmt(p["ci"][1],3,True),"TurnDeals":fmt(len(rows),0),"TurnRaw":fmt(estimates["difference"]["estimate"],2,True),
               "TurnExposure":fmt(es["continued"]["mass"]+es["starting"]["mass"],3),
               "TurnRefExposure":fmt(es["starting"]["mass"],3),"TurnActive":str(sum(es[k]["continuations_scored"] for k in net)),
               "TurnBlocks":str(result["nonzero_primary_blocks"]),"TurnVerified":fmt(result["total_decisions"],0),
               "TurnShadow":fmt(sh["estimate"],3,True),"TurnShadowN":str(es["pressure"]["spots"]),
               "TurnShadowValue":fmt(estimates["pressure_absolute"]["estimate"],2,True),
               "TurnShadowAbsLo":fmt(estimates["pressure_absolute"]["ci"][0],2,True),
               "TurnShadowAbsHi":fmt(estimates["pressure_absolute"]["ci"][1],2,True),
               "TurnPooled":fmt(pooled["estimate"],2,True),"TurnPooledLo":fmt(pooled["ci"][0],2,True),
               "TurnPooledHi":fmt(pooled["ci"][1],2,True),
               "TurnShadowMass":fmt(es["pressure"]["mass"],2),"TurnShadowActive":str(es["pressure"]["continuations_scored"]),
               "TurnPositive":str(result["positive_candidate_blocks"]),"TurnConstant":fmt(100*q0,3),
               "TurnFloor":fmt(empirical_bounds["late"][0],3,True),"TurnCeil":fmt(empirical_bounds["late"][1],3,True)})
    fig,axs=plt.subplots(2,1,figsize=(7.4,3.35),layout="constrained")
    for ax,k,title in zip(axs,("paired","pressure"),("Late filter / both arms","Earlier filter / reference hands")):
        vals=np.array(estimates[k]["blocks"])
        ax.bar(range(1,11),vals,color=np.where(vals<0,COPPER,FOREST),width=.63)
        ax.axhline(0,color=INK,lw=.7);ax.set_ylabel("bb/100");ax.set_title(title,loc="left",fontsize=9)
        ax.set_xticks(range(1,11));ax.grid(axis="y",alpha=.18)
    axs[1].set_xlabel("Chronological block of 500 server deals")
    save(fig,"turn-blocks")
    fig,ax=plt.subplots(figsize=(8.2,2.35),layout="constrained")
    for k,title,color,style in (("continued","Late turn filter",FOREST,"-"),("starting","Raise control",COPPER,"--")):
        cum=np.r_[0,np.cumsum(net[k])]
        ax.plot(cum,ls=style,color=color,lw=1.1,label=title)
    ax.axhline(0,color=INK,lw=.65);ax.set(xlabel="Hands played per policy",ylabel="Cumulative net (BB)")
    ax.legend(frameon=False,ncols=2,fontsize=8);ax.grid(axis="y",alpha=.18)
    save(fig,"turn-path")
