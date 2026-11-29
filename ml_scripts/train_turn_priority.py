"""Train and confirm cost-sensitive turn responses from the full Slumbot hand census."""

import argparse
from collections import Counter
import csv
import json

import numpy as np
import torch

from slumbot_turn_archive import FIT, TRIAL, category, flow, multipliers, turn_rows, write_atomic
from train_turn_fold import PARENT, interval, reference, sha
from turn_pressure import CAP, SCALE, SHAPE, TurnPressurePolicy, cell
from audit_slumbot_pipeline import verify_policy
from evaluate_slumbot import SlumbotClient, write_json
from run_guarded_5000 import finetuning_row
from train_slumbot_pilot import collect, read_hands

FORMAT="turn-priority-pooled-v1"
RIDGE, PRIOR, MIN_SUPPORT=32.,16.,4
N, BLOCK, SEED=5000,500,4100000
KEYS=list(np.ndindex(SHAPE))
FOCAL=(1,1,1,1)


def features(k):
    e,p,v,a=k
    return [1.,float(e==0),float(e==2),float(p),float(v),float(a),float(v*a),
            *[float(other==k) for other in KEYS]]


def fit_rates(rows, prioritized):
    # Other policies estimate a prior. The exact parent's continuations calibrate the deployed action values.
    old_n=np.zeros(SHAPE);old_sum=np.zeros(SHAPE)
    parent_n=np.zeros(SHAPE);parent_sum=np.zeros(SHAPE)
    for row in rows:
        if not row["fit_action"] or row["split"]!="train":continue
        k=tuple(row["cell"])
        n,y=(parent_n,parent_sum) if row["parent"] else (old_n,old_sum)
        weight=row["multiplier"] if prioritized else 1
        n[k]+=1
        y[k]+=row["fold_reward"] if prioritized else row["training_gain_bb"]
        if prioritized and row["fold_reward"]!=-row["continue_reward"]:raise ValueError("Asymmetric action reward")
        if prioritized and abs(row["fold_reward"]-weight*row["training_gain_bb"])>1e-8:raise ValueError("Wrong reward scale")
    x=np.array([features(k) for k in KEYS])
    w=np.array([multipliers(k) if prioritized else 1 for k in KEYS]).reshape(SHAPE)
    gram=x.T@((w*old_n).reshape(-1,1)*x)
    beta=np.linalg.solve(gram+RIDGE*np.eye(x.shape[1]),x.T@old_sum.ravel())
    prior=(x@beta).reshape(SHAPE)
    estimates=(parent_sum+PRIOR*prior)/(w*parent_n+PRIOR)
    rates=CAP*np.clip(estimates/SCALE,0,1)
    rates[:,:,0,:]=0.  # Opening bets are matched training controls.
    rates[parent_n<MIN_SUPPORT]=0.
    return rates,{"old_n":old_n.tolist(),"parent_n":parent_n.tolist(),"old_reward_sum":old_sum.tolist(),
                 "parent_reward_sum":parent_sum.tolist(),"prior_bb":prior.tolist(),"gain_bb":estimates.tolist()}


def deploy(base,path,parent_sha):
    saved=torch.load(path,map_location="cpu",weights_only=True)
    if (saved["format"]!=FORMAT or saved["parent_sha256"]!=parent_sha or saved["cap"]!=CAP
            or saved["scale"]!=SCALE or saved["shape"]!=list(SHAPE)):
        raise ValueError("Incompatible turn priority checkpoint")
    return TurnPressurePolicy(base,saved["rates"].numpy())


def scored(spot,rates):
    if not spot or not spot["eligible"]:return 0.,0.
    state=spot["state"];p=spot["probabilities"]
    qc,qr=(rates[cell(state,m)] for m in ("call","raise"))
    delta=rates[tuple(spot["cell"])]*spot["fold_gain_bb"] if spot["fit_action"] else 0.
    return float(delta),float(qc*p["call"]+qr*p["raise"])


def train():
    inv=json.loads((FIT/"inventory.json").read_bytes())
    if any(sha(FIT/f)!=v for f,v in inv["outputs"].items()):raise ValueError("Archive checksum mismatch")
    with (FIT/"turn-decisions.jsonl").open(encoding="utf8") as f:
        rows=[s for s in map(json.loads,f) if s["eligible"]]
    with (FIT/"hands.csv").open(encoding="utf8") as f:
        parent_splits=Counter(r["split"] for r in csv.DictReader(f) if r["parent"]=="1")
    models={}; checks={}
    for name,prioritized in (("weighted",True),("uniform",False)):
        rates,stats=fit_rates(rows,prioritized)
        saved={"format":FORMAT,"rates":torch.tensor(rates),"parent_sha256":sha(PARENT),"cap":CAP,"scale":SCALE,
               "shape":list(SHAPE),"prioritized":prioritized,"inventory_sha256":sha(FIT/"inventory.json")}
        path=FIT/(name+".pt")
        if path.exists():
            old=torch.load(path,weights_only=True)
            if any(not torch.equal(old[k],v) if isinstance(v,torch.Tensor) else old[k]!=v for k,v in saved.items()):
                raise ValueError("Frozen priority checkpoint differs")
        else:
            tmp=path.with_suffix(".partial")
            torch.save(saved,tmp);tmp.replace(path)
        stats.update(rates=rates.tolist(),sha256=sha(path))
        models[name]=stats
        checks[name]={}
        for split,n in parent_splits.items():
            ss=[s for s in rows if s["parent"] and s["split"]==split]
            ev,mass=map(sum,zip(*(scored(s,rates) for s in ss)))
            checks[name][split]={"hands":n,"spots":len(ss),"bb100":ev*100/n,"expected_switches":mass}
    counts=Counter(s["multiplier"] for s in rows if s["split"]=="train" and s["fit_action"])
    report={"parent_sha256":sha(PARENT),"inventory_sha256":sha(FIT/"inventory.json"),"hands":inv["hands"],
            "eligible":len(rows),"training_examples":dict(counts),"models":models,"parent_splits":checks,
            "ridge":RIDGE,"prior":PRIOR,"min_support":MIN_SUPPORT,"cap":CAP,"scale":SCALE}
    write_atomic(FIT/"training.json",report)
    print(json.dumps({"training_examples":counts,"parent_splits":checks,
                      "focal_rates":{k:np.array(v["rates"])[FOCAL] for k,v in models.items()}}),flush=True)


def protocol():
    return {"hands":N,"seed":SEED,"block":BLOCK,"parent_sha256":sha(PARENT),
            "training_sha256":sha(FIT/"training.json"),"weighted_sha256":sha(FIT/"weighted.pt"),
            "uniform_sha256":sha(FIT/"uniform.pt"),"design":"5000 new server hands, all played by frozen Raise-Control. Both candidates evaluated in shadow.",
            "primary":"All-deal paired weighted minus parent chip gain; ten consecutive equal blocks; two-sided t(9) interval.",
            "secondary":"Weighted minus identically fitted unit-weight candidate, same deals; focal-cell contribution, ordinary return, turn and preflop capital allocation.",
            "split":"Chronological 60/20/20 for later training. No fresh hands used in these fits."}


def audit(hands,base,policies):
    plan=protocol()
    if len(hands)!=N or any((h["hand"],h["policy_seed"])!=(i+1,SEED+i) for i,h in enumerate(hands)):
        raise ValueError("Incomplete prospective series")
    verified=verify_policy(hands,base)
    blocks=[];mass=Counter();exposure=Counter();training=Counter()
    tmp=TRIAL/"finetuning.partial"
    with tmp.open("w",encoding="utf8") as f:
        for start in range(0,N,BLOCK):
            sums=Counter()
            for h in hands[start:start+BLOCK]:
                row=finetuning_row(h)
                net=row["net_bb"]
                matched,st=flow(h,net)
                turn=turn_rows(h,net,matched,"raise-control")
                target=next((r for r in turn if r["eligible"]),None)
                tag=category(turn,h)
                training[tag]+=1
                scores={}
                for name,model in policies.items():
                    gain,switch=scored(target,model.rates)
                    sums[name]+=gain;mass[name]+=switch
                    scores[name]={"gain_bb":gain,"mass":switch}
                sums["parent"]+=net;sums["preflop"]+=st["preflop"];sums["turn"]+=st["turn"]
                if target and target["fit_action"]:
                    label=target["multiplier"];exposure[str(label)]+=1
                    if label==4:
                        sums["focal"]+=scores["weighted"]["gain_bb"]
                row.update(parent_sha256=plan["parent_sha256"],turn_category=tag,street_net=st,
                           pot_bb=2*sum(matched.values()),turn_decisions=turn,scores=scores)
                f.write(json.dumps(row,allow_nan=False)+"\n")
            sums["weighting"]=sums["weighted"]-sums["uniform"]
            sums["weighted_absolute"]=sums["parent"]+sums["weighted"]
            blocks.append({k:sums[k]*100/BLOCK for k in ("weighted","uniform","weighting","parent","weighted_absolute","preflop","turn","focal")})
    tmp.replace(TRIAL/"finetuning.jsonl")
    outcome={"hands":N,"verified_decisions":verified,"seats":dict(Counter(h["position"] for h in hands)),
             "metrics":{k:interval([b[k] for b in blocks]) for k in blocks[0]},
             "expected_switches":dict(mass),"reward_categories":dict(exposure),"hand_categories":dict(training),
             "sha256":{n:sha(TRIAL/n) for n in ("manifest.json","hands.jsonl","finetuning.jsonl")}}
    write_atomic(TRIAL/"summary.json",outcome)
    print(json.dumps(outcome),flush=True)


def live(offline):
    plan=protocol()
    base=reference()
    policies={k:deploy(base,FIT/(k+".pt"),sha(PARENT)) for k in ("weighted","uniform")}
    TRIAL.mkdir(exist_ok=True)
    manifest=TRIAL/"manifest.json"
    if not offline and not manifest.exists():write_json(manifest,plan,"x")
    if json.loads(manifest.read_bytes())!=plan:raise ValueError("Frozen protocol differs")
    if not offline:
        client=SlumbotClient(.20)
        try: hands=collect(client,base,TRIAL,N,1,SEED)
        finally:client.close()
    else:
        hands=read_hands(TRIAL/"hands.jsonl",N,1,SEED)
    audit(hands,base,policies)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("train","live","audit"))
    cmd=parser.parse_args().command
    torch.set_num_threads(1)
    if cmd=="train":train()
    else:live(cmd=="audit")
