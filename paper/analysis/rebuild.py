"""Rebuild the paper's vector figures, numerical tables and machine-readable results."""
from pathlib import Path
import csv
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm, rankdata, t


ROOT = Path(__file__).resolve().parents[1]
DATA, FIG, GEN = [ROOT/p for p in ("data","figures","generated")]
TEAL, INK, RED, GOLD, LIGHT = "#126d64","#18373a","#aa4d2c","#99721e","#bdd7cb"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.edgecolor":"#899394","axes.labelcolor":INK,
                     "text.color":INK,"xtick.color":INK,"ytick.color":INK,"pdf.fonttype":42,
                     "lines.linewidth":1.7,"axes.axisbelow":True,"savefig.facecolor":"white"})
LABELS = {"targeted":"Targeted reward","synthetic":"Synthetic fold head","potpilot":"Pot control / pilot","archive":"Pot control / archive",
          "direct":"Direct 4× reward","guarded":"Guarded 4× reward","prospective":"Guarded / frozen trial"}
PROBES = {"fold_weak_offsuit_first_reraise":"Preflop offsuit fold","check_back_first_river":"River check behind",
          "suppress_first_expensive_river_raise":"Replace large river raise",
          "favor_first_flop_turn_check":"Check more on flop / turn","favor_first_flop_turn_call":"Call more on flop / turn",
          "flat_first_small_river_raise":"Flat small river raise"}


def number(x, digits=2):
    return f"{x:,.{digits}f}"


def csv_rows(name):
    with (DATA/(name+".csv")).open(encoding="utf8",newline="") as stream:
        return list(csv.DictReader(stream))


def finish(fig, name):
    fig.savefig(FIG/(name+".pdf"), bbox_inches="tight", pad_inches=.06, metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


def interval(y, size):
    b = y.reshape(-1,size).mean(axis=1)*100
    delta = t.ppf(.975,len(b)-1)*b.std(ddof=1)/np.sqrt(len(b))
    return [float(b.mean()-delta),float(b.mean()+delta)]


def summary(rows):
    y = np.array([float(h["net_bb"]) for h in rows])
    p = np.array([float(h["matched_bb"]) for h in rows])
    n = len(y)
    m = y.mean()
    path = np.r_[0.,np.cumsum(y)]
    dd = np.maximum.accumulate(path)-path
    end = int(np.argmax(dd))
    start = int(np.argmax(path[:end+1]))
    se = y.std(ddof=1)/np.sqrt(n)
    tails = []
    for lo,hi in ((0,10),(10,40),(40,100),(100,401)):
        mask = (p>=lo)&(p<hi)
        tails.append({"n":int(mask.sum()),"net":float(y[mask].sum()),"contribution":float(100*y[mask].sum()/n),
                      "variance_share":float(((y[mask]-m)**2).sum()/((y-m)**2).sum())})
    k = math.ceil(.05*n)
    return {"n":n, "net":float(y.sum()),"rate":float(100*m),"sd":float(y.std(ddof=1)),
            "iid":[float(100*(m-1.96*se)),float(100*(m+1.96*se))],"block":interval(y,500),
            "halves":[float(100*v.mean()) for v in np.array_split(y,2)],
            "block_rates":(100*y.reshape(-1,500).mean(axis=1)).tolist(),"tails":tails,
            "es":float(-np.sort(y)[:k].mean()),"es_k":k,"mdd":float(dd[end]),"peak":start,"trough":end,
            "wins":int((y>0).sum()),"losses":int((y<0).sum()),"ties":int((y==0).sum()),
            "win_mean":float(y[y>0].mean()),"loss_mean":float(y[y<0].mean()),
            "full_loss":int((y==-200).sum()),"full_win":int((y==200).sum()),
            "expensive_losses":int((y<=-50).sum()),"n25":math.ceil((1.96*100*y.std(ddof=1)/25)**2)}


def cohorts_plot(stats):
    keys = [k for k in LABELS if k in stats]
    fig, ax = plt.subplots(figsize=(7.25,2.7),layout="constrained")
    for j,k in enumerate(keys):
        s=stats[k]; x=s["rate"]; a,b=s["iid"]
        ax.errorbar(x,j,xerr=[[x-a],[b-x]],fmt="o",color=TEAL if k=="prospective" else INK,capsize=3)
    ax.axvline(0,color=RED,lw=.8)
    ax.set_yticks(range(len(keys)),[f"{LABELS[k]}  ·  n = {number(stats[k]['n'],0)}" for k in keys])
    ax.invert_yaxis(); ax.grid(axis="x",alpha=.2); ax.set_xlabel("Net return and pointwise hand-level 95% interval (bb/100)")
    finish(fig,"kohorten")


def risk_plot(rows,name):
    s=summary(rows); x=np.arange(4)
    fig,axs=plt.subplots(1,2,figsize=(7.2,2.5),layout="constrained")
    c=[a["contribution"] for a in s["tails"]]
    axs[0].bar(x,c,color=[TEAL if v>=0 else RED for v in c]); axs[0].axhline(0,color=INK,lw=.7)
    axs[0].set_ylabel("Contribution (bb/100)")
    axs[1].bar(x-.19,[100*a["n"]/len(rows) for a in s["tails"]],.37,color=LIGHT,label="Hands")
    axs[1].bar(x+.19,[100*a["variance_share"] for a in s["tails"]],.37,color=INK,label="Squared variation")
    axs[1].legend(frameon=False,fontsize=8); axs[1].set_ylabel("Share (%)")
    for ax in axs:
        ax.set_xticks(x,["<10","10–<40","40–<100","≥100"]); ax.set_xlabel("Final matched pot (BB)")
        ax.grid(axis="y",alpha=.18)
    finish(fig,name)


def path_plot(rows,name):
    y=np.array([float(r["net_bb"]) for r in rows]); v=np.r_[0,y.cumsum()]
    fig,axs=plt.subplots(2,1,figsize=(7.2,3.6),layout="constrained",sharex=True,
                         gridspec_kw={"height_ratios":[1.8,1]})
    axs[0].plot(v,color=TEAL,lw=1.2); axs[0].axhline(0,lw=.6,color=INK); axs[0].set_ylabel("Net result (BB)")
    d=np.maximum.accumulate(v)-v
    axs[1].fill_between(np.arange(len(v)),0,d,color=RED,alpha=.8); axs[1].set_ylabel("Drawdown (BB)")
    axs[1].set_xlabel("Hands in dealing order")
    for ax in axs: ax.margins(x=0); ax.grid(axis="y",alpha=.18)
    finish(fig,name)


def probes_plot(d):
    rows=sorted(d.items(),key=lambda kv:kv[1]["bb100"],reverse=True)
    fig,ax=plt.subplots(figsize=(7.2,2.75),layout="constrained")
    for j,(k,s) in enumerate(rows):
        m=s["bb100"]; a,b=s["block_adjusted_interval"]
        ax.errorbar(m,j,xerr=[[m-a],[b-m]],fmt="o",color=TEAL,capsize=3)
    ax.set_yticks(range(len(rows)),[PROBES[k] for k,s in rows]); ax.invert_yaxis()
    ax.axvline(0,color=RED,lw=.8); ax.grid(axis="x",alpha=.18)
    ax.set_xlabel("Difference in bb/100 with simultaneous 95% intervals")
    finish(fig,"gegenproben")


def auc(pos,neg):
    ranks=rankdata(np.r_[pos,neg]); n=len(pos)
    return float((ranks[:n].sum()-n*(n+1)/2)/(n*len(neg)))


def first_stop_replay(hands, spots):
    n = len(hands)
    gains = np.zeros(n)
    reached = np.zeros(n, dtype=bool)
    for spot in spots:
        i = int(spot["hand"]) - 1
        if not 0 <= i < n or reached[i] or int(hands[i]["hand"]) != i + 1:
            raise ValueError("Invalid or repeated first opportunity")
        gains[i] = float(spot["gain_bb"])
        reached[i] = True
    severe = np.array([float(hand["net_bb"]) <= -50 for hand in hands])
    counts = {"severe_reached": int((severe & reached).sum()), "severe_missed": int((severe & ~reached).sum())}
    weights = .20 * gains
    by_street = {}
    for street in ("flop", "turn", "river"):
        values = np.array([weights[int(spot["hand"])-1] for spot in spots if spot["street"] == street])
        by_street[street] = {"n": len(values), "saved": float(100 * values[values>0].sum()/n),
                             "forgone": float(100 * values[values<0].sum()/n)}
    return {**counts, "n": len(spots), "equal": int(((gains==0) & reached).sum()),
            "better": int((gains>0).sum()), "worse": int((gains<0).sum()),
            "rate": float(100*weights.mean()), "ci": interval(weights,500), "streets": by_street}


def first_stop_plot(streets):
    fig, ax = plt.subplots(figsize=(7.15,2.2),layout="constrained")
    y = np.arange(len(streets))
    ax.barh(y, [s["saved"] for s in streets.values()], color=TEAL, label="Losses avoided")
    ax.barh(y, [s["forgone"] for s in streets.values()], color=RED, label="Value forgone")
    ax.set_yticks(y, [s.capitalize() for s in streets])
    ax.invert_yaxis()
    ax.axvline(0,color=INK,lw=.8)
    ax.set_xlabel("Additional 20% fold / contribution per 100 dealt hands")
    ax.grid(axis="x",alpha=.18)
    ax.legend(frameon=False,ncols=2,loc="lower center",bbox_to_anchor=(.5,1))
    finish(fig,"erster-fold")


def suit_diagnostics(rows):
    groups = {}
    for row in rows:
        groups.setdefault(int(row["hand"]), []).append(row)
    margins, spans, thresholds = [], [], []
    for group in groups.values():
        if len({r["perm"] for r in group}) != 24 or len({r["threshold"] for r in group}) != 1:
            raise ValueError("Incomplete or inconsistent suit permutations")
        equity = np.array([float(r["equity"]) for r in group])
        threshold = float(group[0]["threshold"])
        margins.append((equity.min()-threshold,equity.max()-threshold,equity.mean()-threshold))
        spans.append(np.ptp(equity))
        thresholds.append(threshold)
    low, high, center = np.array(margins).T
    mixed = (low<=0)&(high>0)
    near = np.argsort(np.abs(center),kind="stable")[:32]
    near = near[np.argsort(center[near],kind="stable")]
    fig, ax = plt.subplots(figsize=(7.15,2.45),layout="constrained")
    ax.axhline(0,color=INK,ls="--",lw=.8)
    ax.vlines(np.arange(len(near)),100*low[near],100*high[near],
              color=[RED if mixed[i] else TEAL for i in near],lw=2)
    ax.scatter(np.arange(len(near)),100*center[near],s=10,color=INK,zorder=3)
    ax.set_ylabel("Distance to cutoff (percentage points)")
    ax.set_xlabel("32 near-cutoff archive hands, ordered by mean distance")
    ax.grid(axis="y",alpha=.18)
    finish(fig,"farbsymmetrie")
    return {"hands":len(groups), "flips":int(mixed.sum()), "span_median":float(np.median(spans)),
            "span_max":float(max(spans)), "permutations_per_hand":24,
            "by_threshold":{str(t):{"n":int(np.sum(np.array(thresholds)==t)),
                                     "flips":int(np.sum(mixed & (np.array(thresholds)==t)))} for t in sorted(set(thresholds))}}


def gate_plot(rows):
    fig,axs=plt.subplots(1,2,figsize=(7.2,2.75),layout="constrained",sharey=True)
    result={}
    for which,ax in zip(("archive","fresh"),axs):
        group=[r for r in rows if (r["cohort"]=="archive")==(which=="archive")]
        tails=[[r for r in group if sign*float(r["gain_bb"])>=20] for sign in (1,-1)]
        arrays=[np.array([float(r["q_guarded"]) for r in subset]) for subset in tails]
        for values,color,ls,label in zip(arrays,(TEAL,RED),("-","--"),("Costly","Profitable")):
            xs=np.r_[0,np.sort(values),1]; ys=np.r_[0,np.arange(1,len(values)+1)/len(values),1]
            ax.step(xs,ys,where="post",color=color,ls=ls,label=f"{label} (n={len(values)})")
        result[which]={"auc":auc(*arrays),"loss_n":len(arrays[0]),"win_n":len(arrays[1])}
        ax.set_title("Archive holdout" if which=="archive" else "Fresh reference arms",fontsize=10)
        ax.set_xlabel("Additional fold probability q"); ax.legend(fontsize=8,frameon=False); ax.grid(alpha=.18)
    axs[0].set_ylabel("Empirical cumulative fraction")
    finish(fig,"selektion")
    return result


def abba_plot(reports):
    fig,ax=plt.subplots(figsize=(7.25,2.6),layout="constrained")
    labels=[]
    j=0
    for k,lab in (("direct","Direct reward"),("guarded","Guarded")):
        a=reports["live_"+k]["comparison"]
        b=reports["paired"][k]["models"]["weighted"]["delta"]
        for tag,x,ci,color in (("Live",a["continued_minus_starting_bb_per_100"],a["approx_ci95_bb_per_100"],INK),
                               ("Shared reference hands",b["bb100"],b["block_ci95"],TEAL)):
            ax.errorbar(x,j,xerr=[[x-ci[0]],[ci[1]-x]],fmt="o",color=color,capsize=4)
            labels.append(lab+" · "+tag); j+=1
    ax.set_yticks(range(j),labels); ax.invert_yaxis(); ax.axvline(0,color=RED,lw=.7); ax.grid(axis="x",alpha=.16)
    ax.set_xlabel("Difference from reference (bb/100)")
    finish(fig,"kontraste")


def range_diagnostics(rivers):
    train=[r for r in rivers if r["cohort"]=="archive"]
    test=[r for r in rivers if r["cohort"]=="prospective"]
    def band(r):
        u=float(r["equity"]); return 0 if u<.2 else 2 if u>.8 else 1
    def key(r):
        p,c=float(r["pot"]),float(r["price"])
        return band(r),r["line"],c>p-c
    def shrink(rows, prior):
        return (sum(float(r["share"]) for r in rows)+12*prior)/(len(rows)+12)
    pooled=np.mean([float(r["share"]) for r in train])
    bg={b:shrink([r for r in train if band(r)==b],pooled) for b in range(3)}
    cell={key(r):shrink([v for v in train if key(v)==key(r)],bg[band(r)]) for r in train}
    if not test: return {}
    y=np.array([float(r["share"]) for r in test])
    price=np.array([float(r["price"]) for r in test]); pot=np.array([float(r["pot"]) for r in test])
    preds=np.array([[float(r["equity"]),bg[band(r)],cell.get(key(r),bg[band(r)])] for r in test])
    errors=(preds-y[:,None])**2
    diff=errors[:,2]-errors[:,1]
    block=(np.array([int(r["hand"]) for r in test])-1)//500
    total=np.bincount(block,weights=diff,minlength=10); size=np.bincount(block,minlength=10)
    draw=np.random.default_rng(3500101).integers(0,10,(10000,10))
    den=size[draw].sum(axis=1); mask=den>0
    ci=np.quantile(total[draw].sum(axis=1)[mask]/den[mask],[.025,.975])
    threshold=price/(pot+price); call=y*(pot+price)-price
    groups=[]
    fig,ax=plt.subplots(figsize=(7.15,2.65),layout="constrained")
    for j,b in enumerate(range(3)):
        idx=np.array([band(r)==b for r in test])
        if not idx.any(): continue
        means=np.r_[preds[idx].mean(axis=0),y[idx].mean()]
        for offset,x,color in zip((-.27,-.09,.09,.27),means,(LIGHT,GOLD,TEAL,INK)):
            ax.bar(j+offset,x,.17,color=color)
        groups.append({"band":b,"n":int(idx.sum()),"means":means.tolist()})
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c,label=l) for c,l in zip((LIGHT,GOLD,TEAL,INK),("Uniform","Equity band","Betting line","Observed"))],
              ncols=4,frameon=False,fontsize=8,loc="upper left")
    ax.set_xticks(range(3),["< 20%","20–80%","> 80%"]); ax.set_ylim(0,1.12)
    ax.set(xlabel="Equity against uniform holdings",ylabel="Mean showdown share"); ax.grid(axis="y",alpha=.18)
    finish(fig,"riverkalibrierung")
    return {"training_spots":len(train),"test_spots":len(test),"mse":errors.mean(axis=0).tolist(),
            "paired_delta":float(diff.mean()),"bootstrap_ci":ci.tolist(),"groups":groups,
            "calls":[int((preds[:,j]>threshold).sum()) for j in range(3)],
            "decision_disagreements":int(np.count_nonzero((preds[:,1]>threshold)!=(preds[:,2]>threshold))),
            "call_gain_vs_allfold_bb100":[float(100*np.sum(call*(preds[:,j]>threshold))/5000) for j in range(3)]}


def save_macros(s, current, r, reports):
    suits=s["suits"]
    data={"ArchivAUC":number(s["auc"]["archive"]["auc"],3),"FrischAUC":number(s["auc"]["fresh"]["auc"],3),
          "FarbWechsel":str(suits["flips"]), "FarbMedian":number(100*suits["span_median"]),
          "FarbMax":number(100*suits["span_max"])}
    if current:
        m=s["cohorts"]["prospective"]; primary=reports["prospective"]
        b=m["block"]; h=m["iid"]; ys=m["block_rates"]
        data.update({"NeuRate":number(m["rate"]),"NeuNetto":number(m["net"],1),"NeuSD":number(m["sd"]),
                     "NeuLo":number(b[0]),"NeuHi":number(b[1]),"NeuIidLo":number(h[0]),"NeuIidHi":number(h[1]),
                     "NeuDraw":number(m["mdd"],1),"NeuPeak":number(m["peak"],0),"NeuTrog":number(m["trough"],0),
                     "NeuES":number(m["es"]),"NeuWin":number(m["wins"],0),"NeuLoss":number(m["losses"],0),
                     "NeuTie":number(m["ties"],0),"NeuWM":number(m["win_mean"]),"NeuLM":number(m["loss_mean"]),
                     "NeuBPos":str(sum(v>0 for v in ys)),"NeuHalbA":number(m["halves"][0]),"NeuHalbB":number(m["halves"][1]),
                     "NeuNplan":number(m["n25"],0),"NeuDec":number(primary["replayed_decisions"],0),
                     "NeuTarget":str(sum(primary["target_actions"].values())),
                     "RiverN":str(r["test_spots"]),"RiverTrain":str(r["training_spots"]),
                     "RiverUniform":number(r["mse"][0],4),"RiverBand":number(r["mse"][1],4),"RiverLine":number(r["mse"][2],4),
                     "RiverDelta":number(r["paired_delta"],4),"RiverLo":number(r["bootstrap_ci"][0],6),"RiverHi":number(r["bootstrap_ci"][1],6)})
        data["NeuUrteil"] = ("The entire block interval is below zero." if b[1]<0 else
                              "The entire block interval is above zero." if b[0]>0 else "The block interval includes zero.")
        river_lo, river_hi = r["bootstrap_ci"]
        if river_hi < 0:
            data["RiverUrteil"] = "The interval favours the more detailed model."
        elif river_lo > 0:
            data["RiverUrteil"] = "The interval favours the simpler model."
        else:
            data["RiverUrteil"] = "The interval includes zero."
        rule_values = r["call_gain_vs_allfold_bb100"]
        data["RiverRegeldelta"] = number(rule_values[2]-rule_values[1])
        data["RiverWechsel"] = str(r["decision_disagreements"])
        f = s["first_stop"]
        data.update({"StopRate":number(f["rate"]), "StopLo":number(f["ci"][0]), "StopHi":number(f["ci"][1]),
                     "StopN":number(f["n"],0), "StopPlus":str(f["better"]), "StopMinus":str(f["worse"]),
                     "StopGleich":str(f["equal"]), "StopErreicht":str(f["severe_reached"]),
                     "StopAusserhalb":str(f["severe_missed"])})
        prior=s["cohorts"]["archive"]
        variance=np.array([m["sd"]**2/m["n"],prior["sd"]**2/prior["n"]])
        df=variance.sum()**2/(variance**2/[m["n"]-1,prior["n"]-1]).sum()
        delta=m["rate"]-prior["rate"]
        margin=100*t.ppf(.975,df)*np.sqrt(variance.sum())
        leave_out=[(sum(ys)-v)/(len(ys)-1) for v in ys]
        data.update({"NeuHistorDelta":number(delta),"NeuHistorLo":number(delta-margin),"NeuHistorHi":number(delta+margin),
                     "NeuLooLo":number(min(leave_out)),"NeuLooHi":number(max(leave_out)),
                     "NeuPool":number((5*m["rate"]+s["cohorts"]["guarded"]["rate"])/6),
                     "NeuMde":number((norm.ppf(.975)+norm.ppf(.8))*100*m["sd"]/np.sqrt(m["n"])),
                     "NeuGrosse":str(m["expensive_losses"]), "NeuStackWin":str(m["full_win"]),"NeuStackLoss":str(m["full_loss"]),
                     "NeuTrainSpots":str(primary["split_spots"]["train"]),"NeuValSpots":str(primary["split_spots"]["validation"]),
                     "NeuTestSpots":str(primary["split_spots"]["test"])})
    (GEN/"zahlen.tex").write_text("".join("\\newcommand{\\"+k+"}{"+str(v)+"}\n" for k,v in data.items()),encoding="utf8")


def tablefile(name, rows):
    body = "".join(" & ".join(row)+r" \\%"+"\n" for row in rows)
    (GEN/(name+".tex")).write_text(r"\newcommand{\Tabelle"+name+"}{%\n"+body+"}\n",encoding="utf8")


def main():
    FIG.mkdir(exist_ok=True); GEN.mkdir(exist_ok=True)
    hands=csv_rows("hands"); gates=csv_rows("gates"); rivers=csv_rows("rivers")
    reports=json.loads((DATA/"reports.json").read_bytes())
    groups={k:[r for r in hands if r["cohort"]==k] for k in sorted({r["cohort"] for r in hands})}
    stats={k:summary(v) for k,v in groups.items()}
    cohorts_plot(stats); risk_plot(groups["archive"],"risiko-archiv"); probes_plot(reports["archive"]["confirmed_probes"])
    abba_plot(reports); path_plot(groups["archive"],"verlauf-archiv")
    s={"cohorts":stats,"auc":gate_plot(gates),"suits":suit_diagnostics(csv_rows("suits"))}
    current="prospective" in groups
    r=range_diagnostics(rivers); s["river"]=r
    if current:
        rr=groups["prospective"]; y=np.array([float(x["net_bb"]) for x in rr])
        s["first_stop"] = first_stop_replay(rr,csv_rows("first_spots"))
        first_stop_plot(s["first_stop"]["streets"])
        commitments = csv_rows("commitments")
        if sum(float(c["net_bb"])<=-50 for c in commitments) != s["first_stop"]["severe_missed"]:
            raise ValueError("Out-of-scope severe losses disagree with commitment replay")
        tablefile("kapital",[[move.capitalize(),str(len(group)),str(sum(x<=-50 for x in group)),number(sum(group),1)]
                             for move in ("bet","call","raise")
                             for group in [[float(c["net_bb"]) for c in commitments if c["move"]==move]]])
        path_plot(rr,"verlauf-neu"); risk_plot(rr,"risiko-neu")
        m=stats["prospective"]
        if not np.allclose(m["block"],reports["prospective"]["primary"]["block_ci95"]) or m["net"]!=reports["prospective"]["net_bb"]:
            raise ValueError("Portable calculations disagree with audited run")
        tablefile("neurisiko",[[k,number(a["n"],0),number(a["net"],1),number(a["contribution"]),number(100*a["variance_share"],1)]
                               for k,a in zip(("$<10$","$10$ to $<40$","$40$ to $<100$",r"$\geq 100$"),m["tails"])])
        tablefile("sensitivitaet",[[str(k),str(5000//k),number(interval(y,k)[0]),number(interval(y,k)[1])]
                                   for k in (50,100,250,500,1000)])
        tablefile("riverwert",[[l,str(n),number(g)] for l,n,g in zip(("Uniform equity","Equity band","Betting line and price"),r["calls"],r["call_gain_vs_allfold_bb100"])])
        tablefile("neusitze",[[seat,number(len(v),0),number(sum(v),1),number(100*np.mean(v))] for seat,v in
                              [(l,[float(h["net_bb"]) for h in rr if h["seat"]==k]) for l,k in (("Button / Small Blind","button_sb"),("Big Blind","big_blind"))]])
        x=np.geomspace(500,250000,180)
        fig,ax=plt.subplots(figsize=(7.15,2.5),layout="constrained")
        ax.plot(x,1.96*100*m["sd"]/np.sqrt(x),color=TEAL)
        ax.scatter([5000],[1.96*100*m["sd"]/np.sqrt(5000)],color=RED,zorder=3,label="5,000 hands")
        ax.axhline(25,color=INK,ls="--",lw=.8,label="Target half-width ±25")
        ax.set(xscale="log",xlabel="Number of future hands (log scale)",ylabel="95% half-width (bb/100)")
        ax.legend(frameon=False); ax.grid(alpha=.18); finish(fig,"praezision")
    save_macros(s,current,r,reports)
    if (DATA/"raise_fit.json").is_file():
        from raise_study import rebuild as rebuild_raise_study
        rebuild_raise_study()
    if (DATA/"turn_fit.json").is_file():
        from turn_study import compute as rebuild_turn_study
        rebuild_turn_study()
    if (DATA/"priority_archive.json").is_file():
        from priority_study import compute as rebuild_priority_study
        rebuild_priority_study()
    if (DATA/"equity_audit.json").is_file():
        from equity_study import rebuild as rebuild_equity_study
        rebuild_equity_study()
    if (DATA/"continuation_study.json").is_file():
        from continuation_study import rebuild as rebuild_continuation_study
        rebuild_continuation_study()
    if (DATA/"call_calibration.json").is_file():
        from call_calibration import rebuild as rebuild_call_calibration
        rebuild_call_calibration()
    if (DATA/"pilot500.json").is_file():
        from small_pot_pilot import rebuild as rebuild_pilot
        rebuild_pilot()
    if (DATA/"river_reward.json").is_file():
        from river_reward_study import rebuild as rebuild_river_reward
        rebuild_river_reward()
    if (DATA/"river_consistency.json").is_file():
        from river_consistency import rebuild as rebuild_river_consistency
        rebuild_river_consistency()
    if (DATA/"overnight.json").is_file():
        from overnight_study import rebuild as rebuild_overnight
        rebuild_overnight()
    if (DATA/"curriculum.json").is_file():
        from raise_curriculum import rebuild as rebuild_curriculum
        rebuild_curriculum()
    if (DATA/"frequency.json").is_file():
        from river_frequency import rebuild as rebuild_frequency
        rebuild_frequency()
    if (DATA/"regression1000_report.json").is_file():
        from regression1000 import rebuild as rebuild_regression
        rebuild_regression()
    if (DATA/"flop_opening_confirmation.json").is_file():
        from flop_opening import rebuild as rebuild_flop_opening
        rebuild_flop_opening()
    if (DATA/"flop_response_validation.json").is_file():
        from flop_response import rebuild as rebuild_flop_response
        rebuild_flop_response()
    if (DATA/"a_consistency_report.json").is_file():
        from a_consistency import rebuild as rebuild_a_consistency
        rebuild_a_consistency()
    (GEN/"metrics.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("Published figures and tables for",list(groups))


if __name__=="__main__":
    main()

