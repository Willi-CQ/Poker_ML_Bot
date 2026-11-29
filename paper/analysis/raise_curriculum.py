"""Rebuild the first-raise curriculum from the portable case banks and randomized settlements."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from raise_study import DATA, GEN, COPPER, FOREST, blocked, fmt, macro_file, save, table


def read(path):
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def numeric(rows, field):
    return np.array([float(row[field]) for row in rows])


def real(rows):
    return {key:numeric(rows,key) for key in ("price","pot","button","opp_raise","aggression","equity","paired","flush","gain")}


def synthetic(base, bank):
    ids = bank["template"]
    return {**{key:base[key][ids] for key in ("pot","price","button","opp_raise","aggression")},
            **{key:bank[key] for key in ("paired","flush","gain")},"equity":bank["equity_units"]/1980}


def design(d):
    e = 2*d["equity"]-1
    p = np.log1p(d["price"])/4
    r,b,a = d["opp_raise"],d["button"],d["aggression"]/3
    return np.column_stack((np.ones(len(e)),e,e**2,p,np.log1p(d["pot"])/5,d["price"]/(d["price"]+d["pot"]),
                            r,b,a,d["flush"],d["paired"],e*p,e*r,e*b,p*r,e*a))


def shift(x, model):
    return np.clip(4*(x@model["coef"]),0,.8)


def moments(d):
    x = design(d)
    scale = d["price"]+d["pot"]+10
    w = np.clip(scale/40,.5,4.)
    return (x.T*w)@x/w.sum(), x.T@(w*d["gain"]/scale)/w.sum()


def summarize(rows, value, deals):
    ids = np.array([int(r["hand"])-1 for r in rows])
    if len(np.unique(ids))!=len(ids) or min(ids)<0 or max(ids)>=deals:
        raise ValueError("Invalid case indices")
    return blocked(np.bincount(ids//100,weights=value,minlength=deals//100))


def check_ci(calculated, recorded):
    np.testing.assert_allclose([calculated["estimate"],*calculated["ci"]],[recorded["mean"],*recorded["ci"]],atol=2e-8)


def card_check(root, prefix="curriculum_"):
    """Independent showdown audit. Enumerate exactly 990 compatible holdings for every synthetic hero."""
    from phevaluator import Card
    paths = lambda name:root/(prefix+name)
    training = read(paths("train.csv"))
    used = {tuple(sorted(Card.to_id(c) for c in row["board"].split())) for split in ("train","validation","test")
            for row in read(paths(split+".csv"))}
    verify_card_files(training,used,[(paths("synthetic-"+s+".npz"),n) for s,n in (("train",1000000),("test",100000))])


def verify_card_files(training, used, banks):
    from phevaluator import evaluate_cards
    base = {k:numeric(training,k) for k in ("pot","price","showdown","end_pot","payment","played","hero_rank","opp_rank")}
    tier = lambda ranks:np.digitize(ranks,[1610,3326,6186])
    tiers = 4*tier(base["hero_rank"])+tier(base["opp_rank"])
    pairs = np.array(list(combinations(range(47),2)),dtype=np.int16)
    disjoint = np.array([np.flatnonzero(~np.isin(pairs,pair).any(axis=1)) for pair in pairs])
    if disjoint.shape!=(1081,990):
        raise ValueError("Wrong cardinality for blocker-compatible opponents")
    pair_id = np.full((52,52),-1,dtype=np.int16)
    for path,n in banks:
        with np.load(path,allow_pickle=False) as src:
            d = {k:src[k] for k in src.files}
        if d["cards"].shape!=(n,4) or d["boards"].shape!=(n//100,5):
            raise ValueError("Unexpected synthetic bank size")
        for i,board in enumerate(d["boards"]):
            board = tuple(map(int,board))
            if len(set(board))!=5 or board!=tuple(sorted(board)) or board in used:
                raise ValueError("Repeated board or board overlap between data splits")
            used.add(board)
            sl = slice(i*100,(i+1)*100)
            deck = np.array(sorted(set(range(52))-set(board)),dtype=np.uint8)
            cards = d["cards"][sl]
            if np.isin(cards,board).any() or (np.diff(np.sort(cards,axis=1),axis=1)==0).any():
                raise ValueError("Illegal cards")
            holdings = deck[pairs]
            pair_id[holdings[:,0],holdings[:,1]] = pair_id[holdings[:,1],holdings[:,0]] = np.arange(len(pairs))
            h,v = pair_id[cards[:,0],cards[:,1]],pair_id[cards[:,2],cards[:,3]]
            if len(np.unique(h))!=100:
                raise ValueError("Duplicate hero holding on board")
            ranks = np.fromiter((evaluate_cards(*board,int(c),int(s)) for c,s in holdings),np.int16,count=1081)
            against = ranks[disjoint[h]]
            eq = 2*(against>ranks[h,None]).sum(axis=1)+(against==ranks[h,None]).sum(axis=1)
            ids = d["template"][sl]
            if ids.min()<0 or ids.max()>=len(training):
                raise ValueError("Synthetic labels must use training donors")
            np.testing.assert_array_equal(eq,d["equity_units"][sl])
            np.testing.assert_array_equal(4*tier(ranks[h])+tier(ranks[v]),tiers[ids])
            np.testing.assert_array_equal(d["paired"][sl],len({c//4 for c in board})<5)
            np.testing.assert_array_equal(d["flush"][sl],max(Counter(c%4 for c in board).values())>=3)
            share = ((ranks[v]>ranks[h]).astype(float)+.5*(ranks[v]==ranks[h]))
            close = share*(base["pot"][ids]+base["price"][ids])-base["price"][ids]
            raise_return = np.where(base["showdown"][ids],share*base["end_pot"][ids]-base["payment"][ids],base["played"][ids])
            np.testing.assert_allclose(close-raise_return,d["gain"][sl],atol=1e-5,rtol=1e-7)
        print("Verified cards, equity and prices for",n,"cases in",path.name,flush=True)


def rebuild():
    study = json.loads((DATA/"curriculum.json").read_bytes())
    for name,digest in study["files"].items():
        if sha256((DATA/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(f"Source checksum differs: {name}")
    fit, pilot = study["training"],study["pilot"]
    load = lambda name:read(DATA/("curriculum_"+name+".csv"))
    train,valid,test,cases,hands = map(load,("train","validation","test","pilot_cases","pilot_hands"))
    paths = load("paths")
    assert len(paths)==len(train) and all(int(r["template"])==i and r["history"]==train[i]["history"]
           and r["complete_history"].startswith(r["history"]+"b") for i,r in enumerate(paths))
    assert [int(r["seed"]) for r in hands]==list(range(5600000,5602000))
    assert set(int(r["hand"]) for r in cases)=={int(r["hand"]) for r in hands if int(r["trigger"])}
    assert Counter(r["branch"] for r in cases)==pilot["branch_counts"]
    replies = load("pilot_responses")
    assert [(r["hand"],r["branch"]) for r in replies]==[(r["hand"],r["branch"]) for r in cases]
    assert all(r["settled"].startswith(r["history"]+r["wire"]) for r in replies)
    counts = Counter((r["branch"],r["reply"]) for r in replies)
    source = real(train)
    raw = moments(source)
    with np.load(DATA/"curriculum_synthetic-train.npz",allow_pickle=False) as bank:
        syn = moments(synthetic(source,bank))
        ids = bank["template"]
        usage = np.bincount(ids,minlength=len(train))
        sums = np.bincount(ids,weights=bank["gain"],minlength=len(train))
        template_gains = sums[usage>0]/usage[usage>0]
        coverage = {"used_templates":int((usage>0).sum()),"largest_template_share":float(usage.max()/usage.sum()),
                    "kish_templates":float(usage.sum())**2/(usage.astype(float)@usage),
                    "dear_cases":int((source["price"][ids]>=50).sum()),"dear_templates":int((source["price"]>=50).sum()),
                    "archived_flat_gain_per_case":float(source["gain"].mean()),
                    "synthetic_flat_gain_per_case":float(np.mean(bank["gain"],dtype=float)),
                    "synthetic_equal_donor_gain_per_case":float(template_gains.mean())}
    for label,(g,v) in (("real",raw),("synthetic",syn)):
        np.testing.assert_allclose(g,fit["sufficient"][label]["gram"],atol=1e-10)
        np.testing.assert_allclose(v,fit["sufficient"][label]["rhs"],atol=1e-10)
    valid_data,test_data = real(valid),real(test)
    xv,xt = design(valid_data),design(test_data)
    archive = {}
    groups = (("real","Live only",[0]),("mixed","Mixed",[.25,.5,.75]),("synthetic","Synthetic only",[1]))
    lines = []
    with np.load(DATA/"curriculum_synthetic-test.npz",allow_pickle=False) as bank:
        unseen = synthetic(source,bank)
    xs = design(unseen)
    for key,label,weights in groups:
        options = []
        for w in weights:
            g,v = [(1-w)*a+w*b for a,b in zip(raw,syn)]
            for ridge in (.002,.02,.2):
                reg = ridge*np.eye(len(v))
                reg[0,0] = 0
                m = {"coef":np.linalg.solve(g+reg,v),"ridge":ridge,"synthetic_weight":w}
                options.append((summarize(valid,shift(xv,m)*valid_data["gain"],6000)["ci"][0],m))
        m = max(options,key=lambda a:a[0])[1]
        expected = fit["models"][key]
        for k in m:
            np.testing.assert_allclose(m[k],expected[k],atol=1e-8)
        archive[key] = summarize(test,shift(xt,m)*test_data["gain"],5000)
        sims = blocked((shift(xs,m)*unseen["gain"]).reshape(-1,100).mean(axis=1))
        check_ci(archive[key],fit["test"][key])
        check_ci(sims,fit["synthetic_test"][key]["bb_per_case"])
        lines.append([label,fmt(100*m["synthetic_weight"],0),fmt(sims["estimate"],3,True),
                      fmt(archive[key]["estimate"],2,True),*(fmt(z,2,True) for z in archive[key]["ci"])])
    table("curriculum-fits.tex","CurrFits",lines)
    strata = {}
    for price,group in (("Below 10",lambda p:p<10),("10 to below 50",lambda p:10<=p<50),("50 or more",lambda p:p>=50)):
        values = numeric([r for r in train if group(float(r["price"]))],"gain")
        strata[price] = [len(values),int(sum(values>0)),int(sum(values<0)),int(sum(values==0)),float(values.sum())]
    table("curriculum-prices.tex","CurrPrices",[[k,*v[:4],fmt(v[4],1,True)] for k,v in strata.items()])
    cells = load("categories")
    for split,total in (("live_train",len(train)),("live_validation",len(valid)),("live_test",len(test)),
                        ("synthetic_train",1000000),("synthetic_test",100000)):
        data = [r for r in cells if r["split"]==split]
        assert sum(int(r["opportunities"]) for r in data)==total
        assert all(sum(int(r[k]) for k in ("call_better","raise_better","tie"))==int(r["opportunities"]) for r in data)
    fresh = {}
    paid,gain = numeric(cases,"played"),numeric(cases,"flat")-numeric(cases,"played")
    minima = np.array([row["branch"]=="min" for row in cases])
    halves = np.array([row["branch"]=="half" for row in cases])
    qmin,qhalf = numeric(cases,"p_min"),numeric(cases,"p_half")
    features = {k:numeric(cases,k) for k in source if k!="gain"}
    mixed,real_only = (shift(design(features),fit["models"][k]) for k in ("mixed","real"))
    np.testing.assert_allclose(mixed,numeric(cases,"mixed_fraction"),atol=1e-10)
    np.testing.assert_allclose(real_only,numeric(cases,"real_fraction"),atol=1e-10)
    np.testing.assert_allclose(numeric(cases,"p_flat"),mixed/3,atol=1e-10)
    np.testing.assert_allclose(qmin+qhalf+mixed/3,1,atol=1e-10)
    np.testing.assert_allclose(qhalf,(numeric(cases,"min_chips")!=numeric(cases,"half_chips"))/3)
    np.testing.assert_allclose(gain[~(minima|halves)],0.)
    coverage["fresh_mixed_positive"] = int((mixed>0).sum())
    coverage["fresh_priced_minimum"] = int(((mixed>0)&minima).sum())
    flat_over_min = minima*gain/qmin
    larger_over_flat = np.divide(-halves.astype(float)*gain,qhalf,out=np.zeros_like(paid),where=qhalf>0)
    for k,values in (("mixed_vs_parent",mixed*flat_over_min),("real_vs_parent",real_only*flat_over_min),
                     ("mixed_vs_real",(mixed-real_only)*flat_over_min),("half_vs_min",(qhalf>0)*flat_over_min+larger_over_flat)):
        np.testing.assert_allclose(values,numeric(cases,k),atol=1e-8)
        fresh[k] = summarize(cases,values,len(hands))
        check_ci(fresh[k],pilot[k])
    cash = blocked(numeric(hands,"net_bb").reshape(-1,100).sum(axis=1))
    check_ci(cash,pilot["absolute_exploration"])
    names = {"mixed_vs_parent":"Mixed vs. minimum","real_vs_parent":"Live-only vs. minimum",
             "mixed_vs_real":"Mixed vs. live-only","half_vs_min":"Half pot vs. minimum"}
    table("curriculum-live.tex","CurrLive",[[v,fmt(fresh[k]["estimate"],2,True),
          *(fmt(z,2,True) for z in fresh[k]["ci"])] for k,v in names.items()])
    fig,ax = plt.subplots(figsize=(6.85,2.3),layout="constrained")
    for i,(key,label,_) in enumerate(groups):
        for offset,data,color in ((-.12,archive[key],FOREST),(.12,fresh.get(key+"_vs_parent"),COPPER)):
            if data:
                x = data["estimate"]
                lo,hi = data["ci"]
                ax.errorbar(x,i+offset,xerr=[[x-lo],[hi-x]],fmt="o",color=color,capsize=3,
                            label=("Archive" if offset<0 else "New deals") if i==0 else None)
    ax.axvline(0,color="#566764",lw=.8)
    ax.set(yticks=range(3),yticklabels=[g[1] for g in groups],xlabel="Mean gain over minimum raises (BB per 100 dealt)")
    ax.invert_yaxis()
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(frameon=False,loc="best")
    save(fig,"raise-curriculum")
    macro_file("curriculum.tex",{**{"Curr"+b.title()+k.title():str(counts[b,k]) for b in ("min","half")
                                      for k in ("call","fold","raise")},
               "CurrTrain":str(len(train)),"CurrValid":str(len(valid)),"CurrTest":str(len(test)),
               "CurrUsed":str(coverage["used_templates"]),"CurrMaxShare":fmt(100*coverage["largest_template_share"],1),
               "CurrLargeSynth":fmt(coverage["dear_cases"],0),"CurrLargeReal":str(coverage["dear_templates"]),
               "CurrSourceFlat":fmt(coverage["archived_flat_gain_per_case"],2,True),
               "CurrSynthFlat":fmt(coverage["synthetic_flat_gain_per_case"],2,True),
               "CurrEqualFlat":fmt(coverage["synthetic_equal_donor_gain_per_case"],2,True),
               "CurrPositive":str(coverage["fresh_mixed_positive"]),"CurrInformative":str(coverage["fresh_priced_minimum"]),
               "CurrMixedWeight":fmt(100*fit["models"]["mixed"]["synthetic_weight"],0),
               "CurrCases":str(len(cases)),"CurrDistinct":str(pilot["distinct_sizes"]),
               "CurrFlat":str(pilot["branch_counts"].get("flat",0)),"CurrMin":str(pilot["branch_counts"].get("min",0)),
               "CurrHalf":str(pilot["branch_counts"].get("half",0)),"CurrAbsolute":fmt(cash["estimate"],2,True),
               "CurrAbsLo":fmt(cash["ci"][0],2,True),"CurrAbsHi":fmt(cash["ci"][1],2,True)})
    metrics = {"archive":archive,"fresh":fresh,"coverage":coverage,"exploration":cash,"training_prices":strata}
    (GEN/"curriculum-metrics.json").write_text(json.dumps(metrics,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("Independently refitted all curriculum arms and checked 2,000 new settlements")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards",action="store_true")
    parser.add_argument("--workspace-bank",type=Path)
    args = parser.parse_args()
    if args.workspace_bank:
        card_check(args.workspace_bank,"")
    elif args.cards:
        card_check(DATA)
    else:
        rebuild()
