"""Play a supported fresh validation, replay the wire decisions and estimate the frozen policy gain."""

import argparse
from collections import Counter
from pathlib import Path

from filelock import FileLock
import numpy as np
import torch

from train_flop_response import DEST, VALIDATION, REPLIES, load, read, sha
from run_river_consistency import collect_fixed, records
from audit_slumbot_pipeline import terminal_payout
from audit_overnight_confirmation import interval
from run_equity_observer import freeze
from slumbot import parse_action, information_state, to_wire_action
from slumbot_equity_forecast import card_ids
from train_river_raise_curriculum import write_csv


N, SEED = 1000, 6_400_000


def manifest():
    return {"hands":N,"first_seed":SEED,"freeze":sha(DEST/"freeze.json"),"model":sha(DEST/"model.json"),
            "design":sha(DEST/"design.json"),"runner":sha(Path(__file__)),
            "analysis":read(DEST/"design.json")["validation"]}


def contrast(p,control,action,behavior,y,q):
    d = p-control
    return float(d@q + d[action]*(y-q[action])/behavior[action])


def audit(model):
    if read(VALIDATION/"manifest.json") != manifest():
        raise ValueError("Changed validation registration")
    deployed = model.deployed(explore=True)
    hands,cases = [],[]
    for i,h in enumerate(records(VALIDATION),1):
        chips = terminal_payout(h)
        if (h["hand"],h["policy_seed"],h["winnings_chips"],h["server_frames"][-1]["winnings"]) != (i,SEED+i-1,chips,chips):
            raise ValueError("Deal order or chip settlement differs")
        y = chips/100
        row = {"hand":i,"seed":h["policy_seed"],"net_bb":y,"seat":h["position"],"decisions":len(h["decisions"]),
               "gain":0.,"calibration_gain":0.,"guard_gain":0.}
        deployed.begin_episode(h["policy_seed"])
        replay = []
        for d,f,nxt in zip(h["decisions"],h["server_frames"][:-1],h["server_frames"][1:],strict=True):
            if f.get("bot_hole_cards"):
                raise ValueError("Early opponent reveal")
            state = parse_action(f["action"])
            info = information_state(state,state.actor,f["hole_cards"],f["board"])
            move = deployed(info,decision_records=replay)
            r = replay[-1]
            wire = to_wire_action(state,move,r.get("raise_to_chips"))
            if any(d.get(k)!=v for k,v in r.items()) or wire!=d["wire_action"] or not nxt["action"].startswith(f["action"]+wire):
                raise ValueError(f"Replay differs at {i}/{d['step']}")
            if "flop_opening" not in r:
                continue
            hit = r["flop_opening"]
            if f["action"]!="b200c/" or ("target" in row):
                raise ValueError("Unexpected target")
            hero,board = map(card_ids,(f["hole_cards"],f["board"]))
            b = model.features.bucket(0,hero,board)
            p0 = hit["base_check"]
            base = np.array([p0,1-p0,0])
            p,raw,free = [model.probabilities(b,p0,v) for v in ("D","uncalibrated","unguarded")]
            a = hit["action"]
            behavior = np.array(hit["probabilities"])
            np.testing.assert_allclose(behavior,.75*p+.25/3)
            q = np.array(model.model["action_values"][b])
            reply = REPLIES[a].index(h["action_history"][3]["action_kind"])
            outcome = np.eye(3)[reply]
            old,cal = [np.array(model.model[key][b][a]) for key in ("uncalibrated_replies","replies")]
            row.update(target=1,gain=contrast(p,base,a,behavior,y,q),
                       calibration_gain=contrast(p,raw,a,behavior,y,q),guard_gain=contrast(p,free,a,behavior,y,q))
            cases.append({"hand":i,"seed":h["policy_seed"],"bucket":b,"action":a,"reply":reply,"net_bb":y,
                          "base_check":p0,"strong_check_guard":int(b==4 and model.model["protect_strong"]),
                          "old_brier":float(np.sum((old-outcome)**2)),"new_brier":float(np.sum((cal-outcome)**2)),
                          **{f"{k}{j}":float(vec[j]) for k,vec in (("d",p),("raw",raw),("free",free),("q",q),("p",behavior))
                             for j in range(3)}})
        row.setdefault("target",0)
        hands.append(row)
    if len(hands)!=N or not cases:
        raise ValueError(f"Incomplete validation: {len(hands)}/{N} hands")
    estimates = {k:interval(np.asarray([r[k] for r in hands]).reshape(-1,100).sum(axis=1))
                 for k in ("gain","calibration_gain","guard_gain","net_bb")}
    # Paired Brier difference per reached decision, with deal-block cluster uncertainty.
    blocks = np.zeros((N//100,2))
    for r in cases:
        blocks[(r["hand"]-1)//100] += [r["new_brier"]-r["old_brier"],1]
    diff = blocks[:,0].sum()/len(cases)
    brier = interval(diff+(blocks[:,0]-diff*blocks[:,1])/blocks[:,1].mean())
    strong = [r for r in cases if r["bucket"]==4]
    write_csv(VALIDATION/"hands.csv",hands)
    write_csv(VALIDATION/"cases.csv",cases)
    result = {"hands":N,"cases":len(cases),"decisions":sum(h["decisions"] for h in hands),"metrics":estimates,
              "reply_brier":{"old":np.mean([r["old_brier"] for r in cases]),"new":np.mean([r["new_brier"] for r in cases]),"difference":brier},
              "actions":dict(Counter(str(r["action"]) for r in cases)),"strong_n":len(strong),
              "strong_mean_check_A_D":([np.mean([r[k] for r in strong]) for k in ("base_check","d0")] if strong else []),
              "promote":estimates["gain"]["mean"]>=5 and estimates["gain"]["ci"][0]>0,
              "sha256":{name:sha(VALIDATION/name) for name in ("hands-00001.jsonl.gz","hands.csv","cases.csv","manifest.json")}}
    freeze(VALIDATION/"report.json",result)
    print(result,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("live","audit"))
    stage = p.parse_args().stage
    torch.set_num_threads(1)
    VALIDATION.mkdir(exist_ok=True)
    with torch.inference_mode(), FileLock(str(VALIDATION/"workflow.lock"),timeout=0):
        model = load()
        if stage=="live":
            collect_fixed(VALIDATION,1,N,N,SEED,manifest(),lambda:model.deployed(explore=True))
        audit(model)
