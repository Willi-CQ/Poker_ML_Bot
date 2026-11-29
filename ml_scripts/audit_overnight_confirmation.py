"""Audit fresh assignments, complete candidate trajectories, direct returns and matched river effects."""

from collections import Counter, defaultdict
import json

import numpy as np
from scipy.stats import t
import torch

from run_overnight_confirmation import BLOCK, N, SEED, TRIAL, design, models, select_arm
from run_river_consistency import records, sha
from audit_equity_observer import csv_table
from audit_slumbot_pipeline import terminal_payout, verify_policy
from overnight_diagnostics import labelled_row
from overnight_policy import CALL, FOLD, OUTCOMES, predict
from slumbot import POSITIONS, information_state, parse_action, to_wire_action
from slumbot_turn_archive import write_atomic


def interval(values, confidence=.95):
    v=np.asarray(values,dtype=float)
    mean=v.mean()
    half=t.ppf((1+confidence)/2,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v))
    return {"mean":float(mean),"ci":[float(mean-half),float(mean+half)],"confidence":confidence}


def summarize(hands, rows, names):
    k=N//BLOCK
    family=1-.05/(len(names)-1)
    by=defaultdict(list)
    for h in hands:
        by[h["block"],h["arm"],h["seat"]].append(h["net_bb"])
    direct={}
    blocks=[]
    for b in range(k):
        row={"block":b+1}
        for name in names:
            groups=[by[b,name,s] for s in POSITIONS]
            if any(not g for g in groups):
                raise ValueError("Missing arm/seat cell")
            row[name]=float(50*sum(np.mean(g) for g in groups))
        blocks.append(row)
    rates={name:np.array([b[name] for b in blocks]) for name in names}
    for name in names:
        subset=[h for h in hands if h["arm"]==name]
        net=sum(h["net_bb"] for h in subset)
        direct[name]={"hands":len(subset),"seats":dict(Counter(h["seat"] for h in subset)),"net_bb":net,
                      "raw_bb100":100*net/len(subset),"absolute":interval(rates[name]),
                      "positive_blocks":int((rates[name]>0).sum()),"absolute_family":interval(rates[name],family)}
        if name!="parent":
            diff=rates[name]-rates["parent"]
            direct[name].update(vs_parent=interval(diff),vs_parent_family=interval(diff,family))
    matched={}
    for name in names[1:]:
        effects=np.zeros(k)
        for r in rows:
            effects[(r["hand"]-1)//BLOCK]+=(r[name+"_call"]-r["base_call"])*r["gain"]*100/BLOCK
        result={"vs_parent":interval(effects),"vs_parent_family":interval(effects,family)}
        if name=="supervised" and rows:
            groups=np.array([(r["hand"]-1)//BLOCK for r in rows])
            target=np.eye(3)[[OUTCOMES.index(r["target"]) for r in rows]]
            def brier(prefix):
                p=np.array([[r[prefix+o] for o in OUTCOMES] for r in rows])
                return np.sum((p-target)**2,axis=1)
            old,new=brier(""),brier("supervised_")
            sums=np.bincount(groups,weights=old-new,minlength=k)
            counts=np.bincount(groups,minlength=k)
            mu=sums.sum()/counts.sum()
            result.update(parent_brier=float(old.mean()),supervised_brier=float(new.mean()),
                          brier_reduction=interval(mu+(sums-mu*counts)/counts.mean()))
        matched[name]=result
    return {"hands":len(hands),"decisions":sum(h["decisions"] for h in hands),
            "eligible_river_spots":len(rows),"direct":direct,"matched":matched},blocks


@torch.inference_mode()
def audit():
    policies,digests=models()
    names=list(policies)
    parent=policies["parent"]
    manifest=json.loads((TRIAL/"manifest.json").read_bytes())
    if json.loads((TRIAL/"design.json").read_bytes())!=design() or manifest["arms"]!=names or manifest["weights"]!=digests:
        raise ValueError("Frozen confirmation lineage differs")
    counts=Counter()
    hands,rows=[],[]
    for i,h in enumerate(records(TRIAL),1):
        key=((i-1)//BLOCK,h["position"])
        arm=select_arm(names,*key,counts[key])
        if ((i,SEED+i-1,arm)!=(h["hand"],h["policy_seed"],h["arm"]) or i>N
                or terminal_payout(h)!=h["winnings_chips"] or h["server_frames"][-1]["winnings"]!=h["winnings_chips"]):
            raise ValueError(f"Hand {i} assignment or settlement mismatch")
        counts[key]+=1
        n=verify_policy([h],policies[arm])
        hands.append({"hand":i,"seed":h["policy_seed"],"block":key[0],"arm":arm,"seat":h["position"],
                      "net_bb":h["winnings_chips"]/100,"decisions":n})
        for j,(d,f,next_frame) in enumerate(zip(h["decisions"],h["server_frames"][:-1],h["server_frames"][1:],strict=True)):
            state=parse_action(f["action"])
            wire=to_wire_action(state,d["action_kind"])
            if (d["step"]!=j or f.get("bot_hole_cards") or wire!=d["wire_action"]
                    or not next_frame["action"].startswith(f["action"]+wire)):
                raise ValueError("Invalid public state or wire action")
            eligible=state.street==3 and "call" in state.legal_actions()
            if ("overnight_repair" in d)!=(arm!="parent" and eligible):
                raise ValueError("Candidate support differs from logged decisions")
            if not eligible:
                continue
            info=information_state(state,state.actor,f["hole_cards"],f["board"])
            p=parent.action_logits(info).softmax(0)
            row=labelled_row(h,d,f,parent,float(p[CALL]),float(p[FOLD]))
            row["arm"]=arm
            for name in names[1:]:
                calls,forecast=predict([row],policies[name].model)
                row[name+"_call"]=float(calls[0])
                if forecast is not None:
                    row.update({"supervised_"+o:float(v) for o,v in zip(OUTCOMES,forecast[0])})
            expected=row["base_call"] if arm=="parent" else row[arm+"_call"]
            if abs(d["action_probabilities"]["call"]-expected)>1.e-6:
                raise ValueError("Candidate river call mass mismatch")
            rows.append(row)
    if len(hands)!=N:
        raise ValueError("Fresh ledger is incomplete")
    summary,blocks=summarize(hands,rows,names)
    for name,values in (("hands",hands),("river",rows),("blocks",blocks)):
        if values:
            csv_table(TRIAL/(name+".csv"),list(values[0]),values)
    evidence = [TRIAL/name for name in ("design.json","manifest.json","hands.csv","blocks.csv","river.csv","interruptions.jsonl")]
    evidence.extend(sorted(TRIAL.glob("hands-*.jsonl.gz")))
    summary["sha256"]={p.name:sha(p) for p in evidence if p.is_file()}
    write_atomic(TRIAL/"summary.json",summary)
    print(json.dumps({n:summary["direct"][n]["raw_bb100"] for n in names}),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    audit()
