"""Fit a public large-raise control on guarded-policy logs, then run a frozen ABBA trial."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.stats import t
import torch

from audit_slumbot_pipeline import river_share, verify_policy
from evaluate_slumbot import SlumbotClient, write_json
from loss_replay_policy import load_loss_replay
from raise_control_policy import CAP, FEATURES, FORMAT, TEMPERATURE_BB, features, load_raise_control
from run_guarded_5000 import MODEL, finetuning_row
from slumbot import BIG_BLIND, information_state, parse_action
from slumbot_error_batch import HEAD
from train_loss_replay import baseline
from train_pot_control import EVAL
from train_slumbot_pilot import collect, read_hands, test_variant
from train_slumbot_targeted import sha

SOURCE = EVAL/"slumbot-guarded-5000-3500000"
FIT = EVAL/"raise-control-3600000"
TRIAL = EVAL/"slumbot-raise-control-3700000"
N, SEED = 5000, 3700000
RIDGE = 12.


def parent():
    return load_loss_replay(baseline(),MODEL,sha(HEAD))


def opportunity(hand):
    for frame,d in zip(hand["server_frames"][:-1],hand["decisions"],strict=True):
        state = parse_action(frame["action"])
        info = information_state(state,state.actor,frame["hole_cards"],frame["board"])
        x = features(info)
        if x is None:
            continue
        seat = state.actor
        pr, pc = (d["action_probabilities"][a] for a in ("raise","call"))
        move = d["action_kind"]
        net = hand["winnings_chips"]/BIG_BLIND
        spent = state.spent[seat]/BIG_BLIND
        price = (max(state.bets)-min(state.bets))/BIG_BLIND
        if info.street == "river":
            flat = river_share(hand,frame)*(state.pot/BIG_BLIND+price)-spent-price
            unit = flat-net if move=="raise" else 0.
        else:
            mass = min(pr,pc)
            unit = 0.
            if move=="raise" and pr>0:
                unit = -(net+spent)*mass/pr
            elif move=="call" and pc>0:
                unit = (net+spent)*mass/pc
        return {"step":d["step"],"street":info.street,"line":frame["action"],"x":x,
                "price_bb":price,"invested_bb":spent,"move":move,"p_raise":pr,"p_call":pc,"unit_delta_bb":unit}
    return None


def interval(blocks):
    v = np.asarray(blocks,dtype=float)
    m = v.mean()
    h = t.ppf(.975,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v))
    return {"bb100":float(m),"ci95":[float(m-h),float(m+h)],"block_rates":v.tolist()}


def transfer(s, weights):
    q = CAP / (1 + np.exp(-np.dot(s["x"],weights)/TEMPERATURE_BB))
    return float(q*s["unit_delta_bb"])


def describe(rows, weights):
    reached = [r for r in rows if r]
    estimated = [transfer(r,weights) if r else 0. for r in rows]
    return {"hands":len(rows),"opportunities":len(reached),"moves":dict(Counter(r["move"] for r in reached)),
            "streets":dict(Counter(r["street"] for r in reached)),"delta_bb100":100*sum(estimated)/len(rows)}


def train():
    ledger = SOURCE/"hands.jsonl"
    audit = json.loads((SOURCE/"summary.json").read_bytes())
    design = json.loads((SOURCE/"manifest.json").read_bytes())
    if sha(ledger)!=audit["ledger_sha256"] or design["candidate_sha256"] != sha(MODEL):
        raise ValueError("Guarded source or behavior checkpoint mismatch")
    data = read_hands(ledger,5000,1,3500000)
    if len(data)!=5000:
        raise ValueError("Incomplete source")
    rows = [opportunity(h) for h in data[:3000]]
    fit = [s for s in rows if s]
    x = np.array([s["x"] for s in fit])
    y = np.array([s["unit_delta_bb"] for s in fit])
    weights = np.linalg.solve(x.T@x + RIDGE*np.eye(len(FEATURES)),x.T@y)
    saved = {"format":FORMAT,"features":list(FEATURES),"parent_sha256":sha(MODEL),"cap":CAP,
             "temperature_bb":TEMPERATURE_BB,"ridge":RIDGE,"coefficients":torch.tensor(weights,dtype=torch.float32),
             "source_sha256":sha(ledger)}
    FIT.mkdir(exist_ok=True)
    checkpoint = FIT/"candidate.pt"
    if checkpoint.exists():
        existing = torch.load(checkpoint,weights_only=True)
        if not all(torch.equal(v,existing[k]) if isinstance(v,torch.Tensor) else existing[k]==v for k,v in saved.items()):
            raise ValueError("Existing fitted checkpoint is different")
    else:
        tmp = checkpoint.with_suffix(".partial")
        torch.save(saved,tmp)
        tmp.replace(checkpoint)
    weights = saved["coefficients"].numpy()
    valid = [opportunity(h) for h in data[3000:4000]]
    test = [opportunity(h) for h in data[4000:]]
    report = {"source_sha256":sha(ledger),"candidate_sha256":sha(checkpoint),"parent_sha256":sha(MODEL),
              "features":list(FEATURES),"coefficients":weights.tolist(),"ridge":RIDGE,"cap":CAP,"temperature_bb":TEMPERATURE_BB,
              "train":describe(rows,weights),"validation":describe(valid,weights),"internal_test":describe(test,weights)}
    write_json(FIT/"training.json",report,"w")
    print(json.dumps(report),flush=True)


def protocol():
    return {"hands":N,"seed":SEED,"block_size":500,"sequence":"ABBA; A=candidate; B=guarded parent",
            "parent_sha256":sha(MODEL),"candidate_sha256":sha(FIT/"candidate.pt"),"source_sha256":sha(SOURCE/"hands.jsonl"),
            "primary":"A minus B raw bb/100, ten chronological 500-hand blocks, two-sided t(9) interval",
            "secondary":"absolute arm rates and single-intervention replay on the 2500 parent hands",
            "features":list(FEATURES),"request_interval_seconds":.20,
            "future_data":"Per-arm chronological 60/20/20 split by trial hand number. Outcomes held fixed until all hands settle."}


def evaluate(hands,policies):
    if len(hands)!=N or any(h["policy_variant"]!=test_variant(i) for i,h in enumerate(hands)):
        raise ValueError("Trial incomplete or arm order differs")
    arms = {k:[h for h in hands if h["policy_variant"]==k] for k in ("continued","starting")}
    replayed = {k:verify_policy(arms[k],policies[k]) for k in arms}
    weights = policies["continued"].coefficients.numpy()
    rates = {k:[] for k in (*arms,"difference","parent_replay")}
    exposure = {k:Counter() for k in arms}
    with (TRIAL/"finetuning.partial").open("w",encoding="utf8") as out:
        for start in range(0,N,500):
            sums = Counter()
            for h in hands[start:start+500]:
                k = h["policy_variant"]
                row = finetuning_row(h)
                s = opportunity(h)
                row.update(policy_variant=k, raise_control=s)
                out.write(json.dumps(row)+"\n")
                sums[k] += row["net_bb"]
                if s:
                    exposure[k][s["street"]] += 1
                    if k=="starting":
                        sums["parent_replay"] += transfer(s,weights)
            for k in (*arms,"parent_replay"):
                rates[k].append(sums[k]*100/250)
            rates["difference"].append(rates["continued"][-1]-rates["starting"][-1])
    (TRIAL/"finetuning.partial").replace(TRIAL/"finetuning.jsonl")
    result = {"hands":N,"primary":interval(rates["difference"]),"parent_replay":interval(rates["parent_replay"]),
              "replayed_decisions":replayed,"opportunities":exposure,"arms":{}}
    for k,group in arms.items():
        result["arms"][k] = {**interval(rates[k]),"hands":len(group),"net_bb":sum(h["winnings_chips"] for h in group)/BIG_BLIND,
                             "seats":dict(Counter(h["position"] for h in group))}
    result["sha256"] = {f:sha(TRIAL/f) for f in ("hands.jsonl","finetuning.jsonl","manifest.json")}
    write_json(TRIAL/"summary.partial",result,"w")
    (TRIAL/"summary.partial").replace(TRIAL/"summary.json")
    print(json.dumps(result),flush=True)


def live(offline):
    TRIAL.mkdir(exist_ok=True)
    plan = protocol()
    path = TRIAL/"manifest.json"
    if not path.exists() and not offline:
        write_json(path,plan,"x")
    if json.loads(path.read_bytes()) != plan:
        raise ValueError("Trial design changed")
    base = parent()
    candidate = load_raise_control(base,FIT/"candidate.pt",sha(MODEL))
    if offline:
        hands = read_hands(TRIAL/"hands.jsonl",N,1,SEED)
    else:
        client = SlumbotClient(plan["request_interval_seconds"])
        try:
            hands = collect(client,candidate,TRIAL,N,1,SEED,starting_policy=base)
        finally:
            client.close()
    evaluate(hands,{"continued":candidate,"starting":base})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("train","live","audit"))
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.command=="train":
        train()
    else:
        live(args.command=="audit")

