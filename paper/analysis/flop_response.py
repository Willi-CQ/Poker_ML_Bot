"""Rebuild the response fit, conditional strong-hand values and the held-out chip contrast."""

import csv
import json
from hashlib import sha256

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from flop_response_math import distribution, policy_tables, sufficient
from raise_study import DATA, GEN, FOREST, COPPER, blocked, fmt, macro_file, save, table


def read(name):
    path = DATA/("flop_response_"+name)
    if path.suffix==".json":
        return json.loads(path.read_bytes())
    with path.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def rebuild():
    model,prior,result,receipt = map(read,("model.json","prior.json","validation.json","freeze.json"))
    for name,digest in (("training.csv",receipt["cases_sha256"]),("model.json",receipt["model"]),
                         ("prior.json",receipt["prior_sha256"]),("design.json",receipt["design"]),
                         ("hands.csv",result["sha256"]["hands.csv"]),("cases.csv",result["sha256"]["cases.csv"])):
        assert sha256((DATA/("flop_response_"+name)).read_bytes()).hexdigest()==digest
    train = [{k:(int(r[k]) if k in ("block","bucket","action","reply","seed") else float(r[k]))
              for k in ("block","bucket","action","reply","propensity","net_bb","seed")} for r in read("training.csv")]
    ends = np.cumsum([0,*prior["blocks"]])
    splits = [np.arange(i,j) for i,j in zip(ends[:-1],ends[1:])]
    fitted = policy_tables(np.array(prior["mass"]),np.array(prior["conditional_chips"]),sufficient(train,ends[-1]),splits)
    for k,v in fitted.items():
        np.testing.assert_allclose(v,model[k],atol=1e-10)
    hands,cases = read("hands.csv"),read("cases.csv")
    assert len(train)==receipt["cases"] and len(hands)==result["hands"] and len(cases)==result["cases"]
    assert {r["seed"] for r in train}.isdisjoint(int(r["seed"]) for r in hands)
    by_hand = {int(r["hand"]):r for r in cases}
    assert len(by_hand)==len(cases)
    contributions = []
    briers = []
    brier_blocks = np.zeros((len(hands)//100,2))
    by_size = {i:[] for i in range(3)}
    strong_blocks = np.zeros((len(hands)//100,3))
    for h in hands:
        r = by_hand.get(int(h["hand"]))
        scores = [0.]*3
        if r:
            a,b,y,p0 = int(r["action"]),int(r["bucket"]),float(h["net_bb"]),float(r["base_check"])
            base = np.array([p0,1-p0,0.])
            guard = b==4 and fitted["protect_strong"]
            q = np.asarray(fitted["action_values"][b])
            candidate,raw,free = (distribution(np.asarray(fitted[key][b]),p0,limit)
                                  for key,limit in (("advantage",guard),("uncalibrated_advantage",guard),("advantage",False)))
            behavior = .75*candidate+.25/3
            assert np.isclose(behavior[a],float(r["p"+str(a)])) and float(r["net_bb"])==y
            for j,control in enumerate((base,raw,free)):
                delta = candidate-control
                scores[j] = np.dot(delta,q) + delta[a]/behavior[a]*(y-q[a])
            obs = np.eye(3)[int(r["reply"])]
            briers.append([np.sum((np.array(fitted[k][b][a])-obs)**2) for k in ("uncalibrated_replies","replies")])
            brier_blocks[(int(h["hand"])-1)//100] += [briers[-1][1]-briers[-1][0],1.]
            by_size[a].append([obs[0],fitted["uncalibrated_replies"][b][a][0],fitted["replies"][b][a][0],*briers[-1]])
            if b==4:
                corrections = q.copy()
                corrections[a] += (y-q[a])/behavior[a]
                strong_blocks[(int(h["hand"])-1)//100] += [corrections[0]-corrections[1],corrections[2]-corrections[1],1]
        np.testing.assert_allclose(scores,[float(h[k]) for k in ("gain","calibration_gain","guard_gain")],atol=1e-8)
        contributions.append(scores)
    metrics = []
    for column,key in enumerate(("gain","calibration_gain","guard_gain")):
        stat = blocked(np.array(contributions)[:,column].reshape(-1,100).sum(axis=1))
        np.testing.assert_allclose([stat["estimate"],*stat["ci"]],[result["metrics"][key]["mean"],*result["metrics"][key]["ci"]])
        metrics.append([("D over A","Response calibration","Strong-hand check limit")[column],
                        *(fmt(v,2,True) for v in (stat["estimate"],*stat["ci"]))])
    brier = np.mean(briers,axis=0)
    np.testing.assert_allclose(brier,[result["reply_brier"][k] for k in ("old","new")])
    change = brier[1]-brier[0]
    linearized = change+(brier_blocks[:,0]-change*brier_blocks[:,1])/brier_blocks[:,1].mean()
    np.testing.assert_allclose(blocked(linearized)["ci"],result["reply_brier"]["difference"]["ci"])
    sizes = {str(k):dict(zip(("n","observed_check_or_fold","original","calibrated","old_brier","new_brier"),
                             [len(v),*np.mean(v,axis=0).tolist()])) for k,v in by_size.items() if v}
    policies = {}
    for b in range(5):
        reached = [r for r in cases if int(r["bucket"])==b]
        if reached:
            policies[str(b)] = {"spots":len(reached),"base_check":np.mean([float(r["base_check"]) for r in reached]),
                                "D":np.mean([[float(r["d"+str(a)]) for a in range(3)] for r in reached],axis=0).tolist()}
    strong = {}
    if strong_blocks[:,2].sum():
        for j,key in enumerate(("check_minus_1BB","2.67BB_minus_1BB")):
            estimate = strong_blocks[:,j].sum()/strong_blocks[:,2].sum()
            linear = estimate+(strong_blocks[:,j]-estimate*strong_blocks[:,2])/strong_blocks[:,2].mean()
            strong[key] = {k:v for k,v in blocked(linear).items() if k!="blocks"}
    table("flop-response-live.tex","ResponseRows",metrics)
    macro_file("flop-response.tex",{"ResponseN":str(result["cases"]),"ResponseStrongN":str(result["strong_n"]),
               "ResponseOldBrier":fmt(brier[0],3),"ResponseNewBrier":fmt(brier[1],3),
               "ResponseDisposition":"D met the registered adoption rule." if result["promote"] else "A remains the reference."})
    # Show what the observed training sizes taught the response model about folds.
    freq = np.bincount([r["bucket"] for r in train],minlength=5)
    changes = np.array([np.average(np.asarray(fitted[k])[:,1:,0],axis=0,weights=freq)
                        for k in ("uncalibrated_replies","replies")])
    fig,ax = plt.subplots(figsize=(6.2,2.15),layout="constrained")
    for i,(label,color) in enumerate((("Simulator",COPPER),("Trained on live replies",FOREST))):
        ax.bar(np.arange(2)+(i-.5)*.34,changes[i],.34,label=label,color=color)
    ax.set(xticks=[0,1],xticklabels=["Bet 1 BB","Bet 2.67 BB"],ylabel="Predicted fold probability",ylim=(0,.65))
    ax.legend(frameon=False,loc="upper left")
    save(fig,"flop-response-folds")
    (GEN/"flop-response-metrics.json").write_text(json.dumps({"predicted_fold":changes.tolist(),
        "strong_values":fitted["action_values"][4],"strong_check_minus_small_lower":fitted["strong_check_minus_small_lower_bb"],
        "live_brier":brier.tolist(),"validation_by_size":sizes,"fresh_policy_by_equity":policies,
        "exploratory_high_equity_bb_per_spot":strong},indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    rebuild()
