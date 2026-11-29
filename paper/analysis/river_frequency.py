"""Independently refit the frequency-corrected model and reconstruct the paired chip effects."""

import argparse
from collections import Counter
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from raise_curriculum import check_ci, design, numeric, read, real, shift, synthetic, verify_card_files
from raise_study import DATA, GEN, FOREST, COPPER, blocked, fmt, macro_file, save, table


def cases(name):
    return read(DATA/(name+".csv"))


def gram_matrix(x, data, mass):
    scale = 10+data["pot"]+data["price"]
    weights = np.clip(scale/40,.5,4)*mass
    weights /= weights.sum()
    return (x.T*weights)@x, x.T@(weights*data["gain"]/scale)


def solve(live, simulated, mix, ridge):
    gram = (1-mix)*live[0]+mix*simulated[0]
    target = (1-mix)*live[1]+mix*simulated[1]
    penalty = np.diag([0.]+[ridge]*(len(target)-1))
    return {"coef":np.linalg.solve(gram+penalty,target),"ridge":ridge,"synthetic_weight":mix}


def block_effect(rows,values,n):
    ids = np.array([int(r["hand"])-1 for r in rows])
    assert len(set(ids))==len(ids) and all(0<=i<n for i in ids)
    deals = np.zeros(n)
    deals[ids] = values
    return blocked(deals.reshape(-1,100).sum(axis=1))


def estimates(rows, models, n, expected):
    data = real(rows)
    x = design(data)
    moves = {k:shift(x,m) for k,m in models.items()}
    moves["minimum"] = np.zeros(len(rows))
    result = {}
    for key,summary in expected.items():
        first,second = key.split("_vs_")
        result[key] = block_effect(rows,(moves[first]-moves[second])*data["gain"],n)
        check_ci(result[key],summary)
    return result,moves


def cards():
    from phevaluator import Card
    train = cases("frequency_templates")
    held = cases("curriculum_validation")+cases("curriculum_test")
    excluded = {tuple(sorted(Card.to_id(c) for c in r["board"].split())) for r in train+held}
    for split in ("train","test"):
        with np.load(DATA/("curriculum_synthetic-"+split+".npz")) as bank:
            excluded.update(tuple(map(int,b)) for b in bank["boards"])
    verify_card_files(train,excluded,[(DATA/"frequency_practice.npz",1000000)])


def rebuild():
    evidence = json.loads((DATA/"frequency.json").read_bytes())
    for name,digest in evidence["files"].items():
        assert hashlib.sha256((DATA/name).read_bytes()).hexdigest()==digest
    fit,trial = evidence["fit"],evidence["trial"]
    templates = cases("frequency_templates")
    seed = [int(r["seed"]) for r in templates]
    sources = json.loads((DATA/"frequency_sources.json").read_bytes())
    assert len(seed)==len(set(seed))==fit["templates"] and max(seed)<5300000
    assert sum(s["rows"] for s in sources)==fit["source_deals"]
    counts = Counter(r["source"] for r in templates)
    assert all(counts[s["path"]]==s["cases"] for s in sources)
    assert len({(r["hole"],r["board"],r["opponent"],r["complete_history"]) for r in templates})==len(templates)
    valid = cases("curriculum_validation")
    historical = cases("curriculum_test")
    new,hands = cases("frequency_fresh_cases"),cases("frequency_fresh_hands")
    assert [int(r["seed"]) for r in hands]==list(range(5800000,5800000+trial["hands"]))
    assert set(int(r["seed"]) for r in new)=={int(r["seed"]) for r in hands if int(r["first_raise"])}
    assert len(set(seed).intersection(int(r["seed"]) for r in valid+historical+hands))==0
    live = real(templates)
    real_stats = gram_matrix(design(live),live,np.ones(len(templates)))
    with np.load(DATA/"frequency_practice.npz",allow_pickle=False) as bank:
        indices = bank["template"]
        practice = synthetic(live,bank)
    freq = np.bincount(indices,minlength=len(templates))
    assert len(freq)==len(templates) and np.all(freq>0)
    masses = 1/freq[indices]
    np.testing.assert_allclose(np.bincount(indices,weights=masses),np.ones(len(freq)),atol=1e-10)
    x = design(practice)
    adjusted = gram_matrix(x,practice,masses)
    raw = gram_matrix(x,practice,np.ones(len(indices)))
    template_returns = {"observed":float(live["gain"].mean()),"raw":float(np.mean(practice["gain"],dtype=float)),
                        "weighted":float(np.average(practice["gain"],weights=masses))}
    fitted = json.loads((DATA/"frequency_controls.json").read_bytes())
    validation = real(valid)
    xv = design(validation)
    choices = []
    for item in fit["options"]:
        w,r = item["model"]["synthetic_weight"],item["model"]["ridge"]
        m = solve(real_stats,adjusted,w,r)
        np.testing.assert_allclose(m["coef"],item["model"]["coef"],atol=1e-9)
        checked = block_effect(valid,shift(xv,m)*validation["gain"],6000)
        check_ci(checked,item["validation"])
        choices.append((checked["ci"][0],m))
    assert {(m["synthetic_weight"],m["ridge"]) for _,m in choices}=={
        (w,r) for w in (.25,.5,.75) for r in (.002,.02,.2)}
    best = max(choices,key=lambda a:a[0])[1]
    mix,ridge = best["synthetic_weight"],best["ridge"]
    models = {"weighted":best,"raw":solve(real_stats,raw,mix,ridge),"real":solve(real_stats,raw,0,ridge),
              "previous":json.loads((DATA/"curriculum_candidate.json").read_bytes())}
    for k,m in models.items():
        np.testing.assert_allclose(m["coef"],fitted[k]["coef"],atol=1e-9)
    candidate = json.loads((DATA/"frequency_candidate.json").read_bytes())
    np.testing.assert_allclose(best["coef"],candidate["coef"],atol=1e-9)
    archived,_ = estimates(historical,models,5000,fit["historical"])
    fresh,moves = estimates(new,models,len(hands),trial["contrasts"])
    for k in models:
        np.testing.assert_allclose(moves[k],numeric(new,k+"_fraction"),atol=1e-9)
    np.testing.assert_allclose(numeric(new,"flat")-numeric(new,"played"),numeric(new,"gain"))
    bankroll = blocked(numeric(hands,"net_bb").reshape(-1,100).sum(axis=1))
    check_ci(bankroll,trial["reference_absolute"])
    assert all(fresh[k]["ci"][0]>0 for k in ("weighted_vs_previous","weighted_vs_minimum"))==trial["advance"]
    labels = {"weighted_vs_previous":"Previous mixed model","weighted_vs_minimum":"Minimum raise",
              "weighted_vs_raw":"Raw practice frequencies","weighted_vs_real":"Expanded live cases only"}
    out = []
    for k,label in labels.items():
        row = [label]
        for comparison in (archived[k],fresh[k]):
            row += [fmt(comparison["estimate"],2,True),*(fmt(y,2,True) for y in comparison["ci"])]
        out.append(row)
    table("frequency-comparison.tex","FreqComparisons",out)
    prices = np.array([float(r["price"]) for r in templates])
    cost_weight = np.clip((10+prices+live["pot"])/40,.5,4)
    high = prices>=50
    costly = cases("frequency_expensive-replies")
    assert {int(r["seed"]) for r in costly}=={int(r["seed"]) for r,t in zip(templates,high) if t}
    reply_count = Counter(r["reply"] for r in costly)
    reply_gain = {a:sum(float(r["gain"]) for r in costly if r["reply"]==a) for a in reply_count}
    cells = cases("frequency_category-weights")
    assert sum(int(r["practice_rows"]) for r in cells)==len(indices)
    np.testing.assert_allclose([float(r["corrected_mass"]) for r in cells],
                               [int(r["live_raises"])/len(templates) for r in cells],atol=1e-12)
    fp = numeric(new,"price")
    price_rows, shares, actions = [],[],[]
    for idx,(key,lo,hi) in enumerate((("Below 10",0,10),("10 to below 50",10,50),("50 or more",50,np.inf))):
        mask = (prices>=lo)&(prices<hi)
        rows = (fp>=lo)&(fp<hi)
        hist_share = np.mean(mask)
        practice_share = np.mean(mask[indices])
        fit_share = np.average(mask[indices],weights=masses)
        np.testing.assert_allclose(fit_share,hist_share,atol=1e-10)
        diff = ((moves["weighted"]-moves["previous"])*numeric(new,"gain"))[rows].sum()*100/len(hands)
        np.testing.assert_allclose(diff,trial["price_bands"][idx]["weighted_minus_previous_bb100"],atol=1e-9)
        assert int(rows.sum())==trial["price_bands"][idx]["raises"]
        price_rows.append([key,int(mask.sum()),fmt(mask[indices].sum(),0),fmt(100*practice_share,2),
                           fmt(100*fit_share,2),rows.sum(),fmt(diff,2,True)])
        shares.append((key,practice_share,fit_share))
        actions.append({"price":key,"new_cases":int(rows.sum()),"weighted_expected_calls":float(moves["weighted"][rows].sum()),
                        "previous_expected_calls":float(moves["previous"][rows].sum()),"contribution_bb100":float(diff)})
    table("frequency-prices.tex","FreqPrices",price_rows)
    expensive_examples = [[r["hand"],r["hole"],r["board"],fmt(float(r["price"]),1),
                           fmt(float(r["gain"]),1,True),fmt(100*float(r["previous_fraction"]),1),
                           fmt(100*float(r["weighted_fraction"]),1)] for r in new if float(r["price"])>=50]
    table("frequency-examples.tex","FreqExamples",expensive_examples)
    fig,ax = plt.subplots(figsize=(6.7,2.0),layout="constrained")
    y = np.arange(3)
    ax.barh(y+.17,[100*v[1] for v in shares],.3,label="Generated practice cases",color=COPPER)
    ax.barh(y-.17,[100*v[2] for v in shares],.3,label="Frequency-corrected mass",color=FOREST)
    ax.set(yticks=y,yticklabels=[v[0]+" BB" for v in shares],xlabel="Share of synthetic training mass before pot weighting (%)")
    ax.invert_yaxis()
    ax.legend(frameon=False,loc="lower right")
    save(fig,"river-frequency")
    macro_file("frequency.tex",{"FreqTemplates":fmt(len(seed),0),"FreqExpensive":str(int(sum(prices>=50))),
               "FreqRaised":str(len(new)),"FreqDear":str(int(sum(fp>=50))),"FreqSynth":fmt(sum(prices[indices]>=50),0),
               "FreqMix":fmt(mix*100,0),"FreqRidge":fmt(ridge,3),"FreqFresh":fmt(fresh["weighted_vs_previous"]["estimate"],2,True),
               "FreqLower":fmt(fresh["weighted_vs_previous"]["ci"][0],2,True),"FreqUpper":fmt(fresh["weighted_vs_previous"]["ci"][1],2,True),
               "FreqExpCalls":fmt(actions[-1]["weighted_expected_calls"],2),
               "FreqExpOld":fmt(actions[-1]["previous_expected_calls"],2),
               "FreqCostRaw":fmt(100*np.average(high[indices],weights=cost_weight[indices]),2),
               "FreqCostFit":fmt(100*np.average(high,weights=cost_weight),2),
               "FreqCallCount":str(reply_count["call"]),"FreqFoldCount":str(reply_count["fold"]),
               "FreqCallGain":fmt(reply_gain.get("call",0),1,True),"FreqFoldGain":fmt(reply_gain.get("fold",0),1,True),
               "FreqObservedTarget":fmt(template_returns["observed"],2,True),"FreqRawTarget":fmt(template_returns["raw"],2,True),
               "FreqWeightedTarget":fmt(template_returns["weighted"],2,True),
               "FreqDecision":("Both prospective lower limits were positive." if trial["advance"] else
                               "The prospective comparison did not meet both conditions for adoption.")})
    (GEN/"frequency-metrics.json").write_text(json.dumps({"archived":archived,"fresh":fresh,"source_price_shares":shares,
        "price_actions":actions,"expensive_training_reply_counts":reply_count,"expensive_training_flat_gain_bb":reply_gain,
        "training_flat_minus_minimum":template_returns,"realized_parent":bankroll,"advance":trial["advance"]},indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("Reconstructed 1,000,000 practice weights, nine validation fits and all prospective contrasts")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards",action="store_true")
    if parser.parse_args().cards:
        cards()
    else:
        rebuild()
