"""Refit the overnight candidates and reconstruct the independent 1,000- and 6,000-deal tests."""

import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

from overnight_math import fit_penalty, fit_supervised, predict, score, synthetic_score
from raise_study import DATA, FOREST, COPPER, fmt, macro_file, read_csv, save, table


def rows(name):
    parsed=read_csv("overnight_"+name+".csv")
    for row in parsed:
        for key,value in row.items():
            if key in ("seed","hand","block","step"):
                row[key]=int(value)
            else:
                try:
                    row[key]=float(value)
                except (ValueError,TypeError):
                    pass
    return parsed


def ci(v,confidence=.95):
    m=np.mean(v)
    d=np.std(v,ddof=1)*t.ppf((1+confidence)/2,len(v)-1)/np.sqrt(len(v))
    return [m,m-d,m+d]


def rebuild():
    data=json.loads((DATA/"overnight.json").read_bytes())
    for name,digest in data["tables"].items():
        assert hashlib.sha256((DATA/name).read_bytes()).hexdigest()==digest
    train,valid,hold,syn,syn_test=[rows(n) for n in ("discovery","validation","holdout","synthetic_train","synthetic_test")]
    for group,lo,hi in ((train,1,7000),(valid,7001,9000),(hold,9001,10000)):
        assert all(lo<=r["hand"]<=hi for r in group)
    models=data["models"]
    lines=[]
    for name,label in (("unit","Unit weight"),("penalty","Cost penalty"),("supervised","Supervised")):
        model=models[name]
        coef=(fit_supervised(train,model["ridge"]) if name=="supervised" else
              fit_penalty(train,syn,model["ridge"],model["synthetic_scale"],model["price_extra"]))
        np.testing.assert_allclose(coef,model["coef"],atol=1e-5)
        evidence=score(hold,model,9001,1000)
        diff=evidence["vs_parent_bb100"]
        ref=data["holdout"]["scores"][name]["vs_parent_bb100"]
        np.testing.assert_allclose([diff["mean"],*diff["ci95"]],[ref["mean"],*ref["ci95"]])
        check=synthetic_score(syn_test,model)
        audited=data["frozen"]["synthetic_test"][name]
        np.testing.assert_allclose(check["bb_per_spot"],audited["bb_per_spot"])
        lines.append([label,fmt(check["strong_call_shift"]*100,1,True),fmt(check["weak_call_shift"]*100,1,True),
                      fmt(check["bb_per_spot"],3,True),fmt(diff["mean"],2,True),fmt(diff["ci95"][0],2,True),fmt(diff["ci95"][1],2,True)])
    table("overnight-holdout.tex","OverHoldRows",lines)

    hands,river=rows("fresh_hands"),rows("fresh_river")
    names=data["fresh_manifest"]["arms"]
    assert len(hands)==6000 and [h["seed"] for h in hands]==list(range(5300000,5306000))
    family=1-.05/(len(names)-1)
    rates={}
    rates_rows=[]
    for name in names:
        rates[name]=np.array([50*sum(np.mean([h["net_bb"] for h in hands
                             if h["block"]==b and h["arm"]==name and h["seat"]==seat])
                             for seat in ("big_blind","button_sb")) for b in range(50)])
        raw=[h["net_bb"] for h in hands if h["arm"]==name]
        direct=data["fresh"]["direct"][name]
        np.testing.assert_allclose(ci(rates[name]),[direct["absolute"]["mean"],*direct["absolute"]["ci"]])
        rates_rows.append([name.title(),len(raw),fmt(sum(raw),1,True),*[fmt(z,2,True) for z in ci(rates[name])]])
    table("overnight-rates.tex","OverRateRows",rates_rows)
    figure,axes=plt.subplots(1,2,figsize=(7.3,1.8),layout="constrained")
    for i,name in enumerate(names[1:]):
        model=models[name]
        calls,_=predict(river,model)
        np.testing.assert_allclose(calls,[r[name+"_call"] for r in river],atol=1e-6)
        value=(calls-[r["base_call"] for r in river])*np.array([r["gain"] for r in river])
        paired=np.bincount([(r["hand"]-1)//120 for r in river],weights=value,minlength=50)*100/120
        for ax,series,ref in ((axes[0],rates[name]-rates["parent"],data["fresh"]["direct"][name]),
                              (axes[1],paired,data["fresh"]["matched"][name])):
            m,lo,hi=ci(series,family)
            cmp=ref["vs_parent_family"]
            np.testing.assert_allclose([m,lo,hi],[cmp["mean"],*cmp["ci"]])
            ax.plot([lo,hi],[i,i],c=FOREST)
            ax.scatter(m,i,color=COPPER,zorder=3)
    for ax,title in zip(axes,("Randomised bankroll difference","Matched closing decisions")):
        ax.axvline(0,color="0.5",lw=.7)
        ax.set_yticks(range(len(names)-1),[n.title() for n in names[1:]])
        ax.set_xlabel("Gain versus parent (bb/100)")
        ax.set_title(title,fontsize=9)
    save(figure,"overnight-confirmation")
    branches=rows("upstream")
    upstream=[]
    for key,label,branch in (("flat","Call instead of first raise","flat_instead_of_first_sampled_raise"),
                             ("check","Check behind instead of bet","check_behind_instead_of_bet")):
        contrasts=[]
        for split,first,n,block in (("discovery",1,7000,100),("blind",9001,1000,100),("fresh",1,6000,120)):
            chosen=[r for r in branches if r["split"]==split and r["branch"]==branch]
            hand=[r["hand"] for r in chosen]
            assert len(hand)==len(set(hand))
            alt=np.array([r["alternative_above_fold_bb"]-r["played_above_fold_bb"] for r in chosen])
            np.testing.assert_allclose(alt,[r["alternative_gain_bb"] for r in chosen])
            block_id=(np.array(hand,dtype=int)-first)//block
            estimates=ci(np.bincount(block_id,weights=alt,minlength=n//block)*100/block)
            ref=data["upstream"]["estimates"][split][key]
            np.testing.assert_allclose(estimates,[ref["mean"],*ref["ci"]])
            contrasts.extend(estimates if split=="fresh" else estimates[:1])
        upstream.append([label,*[fmt(z,2,True) for z in contrasts]])
    table("overnight-upstream.tex","OverUpstreamRows",upstream)
    cells={r["group"]:r for r in rows("calibration")}
    large=cells["price_50plus"]
    macros={"Spots":str(len(train)),"ExpCount":str(int(large["decisions"])),"ExpCalls":str(int(large["actual_calls"])),
            "ExpPred":fmt(100*large["mean_equity"],1),"ExpActual":fmt(100*large["revealed_share"],1),
            "ExpGain":fmt(large["call_gain_bb"],1,True),"CheapGain":fmt(cells["price_under10"]["call_gain_bb"],1,True),
            "HoldSpots":str(len(hold)),"FreshSpots":str(len(river)),"Confidence":fmt(family*100,1)}
    direct=data["fresh"]["direct"]["penalty"]["vs_parent_family"]
    local=data["fresh"]["matched"]["penalty"]["vs_parent_family"]
    for label,contrast in (("PenaltyDirect",direct),("PenaltyLocal",local)):
        macros[label]=fmt(contrast["mean"],2,True)
        macros[label+"Lo"]=fmt(contrast["ci"][0],2,True)
        macros[label+"Hi"]=fmt(contrast["ci"][1],2,True)
    control=data["card_control"]
    for kind,metric in (("raw","Raw"),("adjusted","Adjusted")):
        series=[b[kind+"_bb100"] for b in control["blocks"]]
        expected=control[kind]["contrast"]
        np.testing.assert_allclose(ci(series),[expected["mean"],*expected["ci"]])
        sd=np.std(series,ddof=1)
        np.testing.assert_allclose(sd,control[kind]["block_sd_bb100"])
        macros["Card"+metric]=fmt(sd,2)
    shadow,probability=predict(river,models["supervised"])
    actual=np.eye(3)[[("win","tie","loss").index(r["target"]) for r in river]]
    before=np.array([[r[k] for k in ("win","tie","loss")] for r in river])
    values=(shadow-np.array([r["base_call"] for r in river]))*np.array([r["gain"] for r in river])
    blocks=np.array([(r["hand"]-1)//120 for r in river])
    for group,mask in (("all",np.ones(len(river),dtype=bool)),("50plus",np.array([r["price"]>=50 for r in river]))):
        ref=data["upstream"]["supervised_by_price"]["fresh"][group]
        delta=ci(np.bincount(blocks[mask],weights=values[mask],minlength=50)*100/120)
        scores=[((p[mask]-actual[mask])**2).sum(axis=1).mean() for p in (before,probability)]
        np.testing.assert_allclose([*delta,*scores],[ref["matched_bb100"],*ref["matched_ci95"],ref["brier_before"],ref["brier_after"]])
        if group=="all":
            macros.update(ShadowGain=fmt(delta[0],2,True),ShadowLo=fmt(delta[1],2,True),ShadowHi=fmt(delta[2],2,True),
                          ShadowBrierOld=fmt(scores[0],4),ShadowBrierNew=fmt(scores[1],4))
        else:
            macros["ShadowExp"]=fmt(delta[0],2,True)
    for key,cases,n,block in (("source",train+valid+hold,10000,100),("fresh",river,6000,120)):
        extra=[max(r["base_fold"]*r["gain"],-r["base_call"]*r["gain"]) for r in cases]
        ids=[(r["hand"]-1)//block for r in cases]
        ceiling=ci(np.bincount(ids,weights=extra,minlength=n//block)*100/block)
        ref=data["upstream"]["hindsight_ceiling"][key]
        np.testing.assert_allclose(ceiling,[ref["mean"],*ref["ci"]])
        macros["Ceiling"+key.title()]=fmt(ceiling[0],2,True)
    if "fallback" in data:
        fh,fr=rows("fallback_hands"),rows("fallback_river")
        for key,branch in (("Flat","flat_instead_of_first_sampled_raise"),("Check","check_behind_instead_of_bet")):
            chosen=[r for r in branches if r["split"]=="supervised_live" and r["branch"]==branch]
            ids=[(r["hand"]-1)//100 for r in chosen]
            val=[r["alternative_above_fold_bb"]-r["played_above_fold_bb"] for r in chosen]
            est=ci(np.bincount(ids,weights=val,minlength=50))
            ref=data["upstream"]["estimates"]["supervised_live"][key.lower()]
            np.testing.assert_allclose(est,[ref["mean"],*ref["ci"]])
            macros.update({key+"Cases":str(len(chosen)),key+"Gain":fmt(est[0],2,True),key+"Lo":fmt(est[1],2,True),key+"Hi":fmt(est[2],2,True)})
        assert [r["seed"] for r in fh]==list(range(5400000,5405000))
        absolute=ci(np.array([h["net_bb"] for h in fh]).reshape(50,100).sum(axis=1))
        ref=data["fallback"]
        np.testing.assert_allclose(absolute,[ref["absolute"]["mean"],*ref["absolute"]["ci"]])
        called,probs=predict(fr,models["supervised"])
        np.testing.assert_allclose(called,[r["supervised_call"] for r in fr],atol=1.e-6,rtol=0.)
        np.testing.assert_allclose(probs,[[r["supervised_"+k] for k in ("win","tie","loss")] for r in fr],atol=1.e-6,rtol=0.)
        matched=score(fr,models["supervised"],1,5000)
        for name in ("vs_parent_bb100","brier_reduction"):
            computed,recorded=matched[name],ref["matched"][name]
            np.testing.assert_allclose([computed["mean"],*computed["ci95"]],[recorded["mean"],*recorded["ci95"]])
        m=matched["vs_parent_bb100"]
        macros.update(FallbackNet=fmt(ref["net_bb"],1,True),FallbackRate=fmt(absolute[0],2,True),
                      FallbackLo=fmt(absolute[1],2,True),FallbackHi=fmt(absolute[2],2,True),
                      FallbackSpots=str(len(fr)),FallbackGain=fmt(m["mean"],2,True),
                      FallbackGainLo=fmt(m["ci95"][0],2,True),FallbackGainHi=fmt(m["ci95"][1],2,True),
                      FallbackOld=fmt(matched["brier_parent"],4),FallbackNew=fmt(matched["brier_candidate"],4))
    zero={**models["supervised"],"coef":np.zeros_like(models["supervised"]["coef"]).tolist()}
    contrasts=[]
    samples=[("fresh",river,120,50,"Initial 6,000")]
    if "fallback" in data:
        samples.append(("supervised_live",fr,100,50,"Supervised 5,000"))
    for key,cases,block,nblocks,label in samples:
        rule,_=predict(cases,zero)
        full,_=predict(cases,models["supervised"])
        gains=np.array([r["gain"] for r in cases])
        ids=[(r["hand"]-1)//block for r in cases]
        row=[label]
        for name,shift in (("rule_only",rule-[r["base_call"] for r in cases]),("calibration_only",full-rule)):
            est=ci(np.bincount(ids,weights=shift*gains,minlength=nblocks)*100/block)
            ref=data["upstream"]["supervised_by_price"][key]["all"][name]
            np.testing.assert_allclose(est,[ref["mean"],*ref["ci"]])
            row.extend([fmt(v,2,True) for v in est])
        contrasts.append(row)
    table("overnight-attribution.tex","OverAttributionRows",contrasts)
    if "fallback" in data:
        fig,ax=plt.subplots(figsize=(6.9,2.05),layout="constrained")
        bands=(("under10","Under 10 BB"),("10to49","10 to under 50 BB"),("50plus","At least 50 BB"))
        for (key,cases,block,nblocks,label),offset,color in zip(samples,(-.10,.10),(FOREST,COPPER),strict=True):
            p,_=predict(cases,models["supervised"])
            effect=(p-np.array([r["base_call"] for r in cases]))*np.array([r["gain"] for r in cases])
            price=np.array([r["price"] for r in cases])
            ids=np.array([(r["hand"]-1)//block for r in cases])
            for i,((band,_),mask) in enumerate(zip(bands,(price<10,(price>=10)&(price<50),price>=50),strict=True)):
                mean,lo,hi=ci(np.bincount(ids[mask],weights=effect[mask],minlength=nblocks)*100/block)
                ref=data["upstream"]["supervised_by_price"][key][band]
                np.testing.assert_allclose([mean,lo,hi],[ref["matched_bb100"],*ref["matched_ci95"]])
                ax.plot([lo,hi],[i+offset,i+offset],color=color)
                ax.scatter(mean,i+offset,color=color,s=20,label=label if i==0 else None,zorder=2)
        ax.axvline(0,color=".55",lw=.7)
        ax.set(yticks=range(len(bands)),yticklabels=[label for _,label in bands],
               xlabel="Contribution to supervised gain over the source agent (bb/100 dealt)")
        ax.legend(loc="best",frameon=False,fontsize=8)
        save(fig,"overnight-price")
    macro_file("overnight.tex",{"Over"+k:v for k,v in macros.items()})


if __name__=="__main__":
    rebuild()
