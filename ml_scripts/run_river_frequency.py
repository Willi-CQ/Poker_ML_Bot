"""Collect new Slumbot deals under the fixed parent and price every first river raise."""

import argparse
import json
from pathlib import Path
from collections import Counter

from filelock import FileLock
import numpy as np
import torch

from train_river_frequency import (DESIGN, N, OUT, PREVIOUS, SEED, TRIAL, contrasts, digest,
                                  first_raise, numeric, read_rows, register)
from audit_slumbot_pipeline import terminal_payout, verify_policy
from river_raise_curriculum import feature_matrix, fraction, load_candidate
from run_equity_observer import freeze
from run_river_consistency import collect_fixed, records
from run_supervised_confirmation import policy
from slumbot import BIG_BLIND, parse_action, to_wire_action
from slumbot_turn_archive import write_atomic
from train_river_raise_curriculum import interval, write_csv


def manifest():
    register()
    fit = json.loads((OUT/"fit.json").read_bytes())
    if (digest(OUT/"candidate.json")!=fit["candidate_sha256"] or digest(OUT/"controls.json")!=fit["controls_sha256"]
            or any(digest(OUT/name)!=value for name,value in fit["registered_files"].items())):
        raise ValueError("Training artifacts differ from the sealed fit")
    return {"design":digest(OUT/"design.json"),"fit":digest(OUT/"fit.json"),"candidate":fit["candidate_sha256"],
            "controls":fit["controls_sha256"],"previous":digest(PREVIOUS/"candidate.json"),
            "parent":json.loads((OUT/"candidate.json").read_bytes())["parent_sha256"],
            "runner":digest(Path(__file__)),"trainer":digest(Path(__file__).with_name("train_river_frequency.py")),
            "hands":N,"first_seed":SEED,"primary":DESIGN["primary"]}


@torch.inference_mode()
def audit():
    if json.loads((TRIAL/"manifest.json").read_bytes())!=manifest():
        raise ValueError("Live manifest mismatch")
    parent = policy()
    candidate = load_candidate(OUT/"candidate.json")
    models = json.loads((OUT/"controls.json").read_bytes())
    hands,cases = [],[]
    for i,hand in enumerate(records(TRIAL),1):
        net = terminal_payout(hand)
        if (hand["hand"],hand["policy_seed"],hand["winnings_chips"],hand["server_frames"][-1]["winnings"])!=(i,SEED+i-1,net,net):
            raise ValueError("Fresh hand index or chip payoff mismatch")
        moves = verify_policy([hand],parent)
        for decision,frame,nxt in zip(hand["decisions"],hand["server_frames"][:-1],hand["server_frames"][1:],strict=True):
            state = parse_action(frame["action"])
            wire = to_wire_action(state,decision["action_kind"])
            if frame.get("bot_hole_cards") or decision["wire_action"]!=wire or not nxt["action"].startswith(frame["action"]+wire):
                raise ValueError("Invalid public observation or outgoing action")
        row = first_raise(hand,net)
        if row:
            x = feature_matrix(numeric([row]))
            shifts = {k:float(fraction(x,m)[0]) for k,m in models.items()}
            frame = hand["server_frames"][row["step"]]
            actual = candidate.replacement(parse_action(frame["action"]),frame["hole_cards"],frame["board"])
            np.testing.assert_allclose(actual,shifts["weighted"],atol=1e-10)
            cases.append({**row,**{k+"_fraction":v for k,v in shifts.items()}})
        hands.append({"hand":i,"seed":hand["policy_seed"],"seat":hand["position"],"net_bb":net/BIG_BLIND,
                      "decisions":moves,"first_raise":int(row is not None)})
    if len(hands)!=N:
        raise ValueError(f"Trial requires {N} settled hands, found {len(hands)}")
    # Empty expensive subgroups have zero contribution per dealt hand and no per-case estimate.
    data = numeric(cases)
    result = contrasts(data,models,N)
    bands = []
    for label,mask in (("under10",data["price"]<10),("10to49",(data["price"]>=10)&(data["price"]<50)),
                       ("50plus",data["price"]>=50)):
        d = {k:a[mask] for k,a in data.items()}
        bands.append({"price":label,"raises":int(mask.sum()),"replies":dict(Counter(r["reply"] for r,m in zip(cases,mask) if m)),
                      "weighted_minus_previous_bb100":float(
                          ((fraction(feature_matrix(d),models["weighted"])-fraction(feature_matrix(d),models["previous"]))*d["gain"]).sum()*100/N)})
    report = {"hands":N,"raises":len(cases),"decisions":sum(r["decisions"] for r in hands),"contrasts":result,
              "price_bands":bands,"reference_absolute":interval(np.array([r["net_bb"] for r in hands]).reshape(-1,100).sum(axis=1)),
              "advance":all(result["weighted_vs_"+k]["ci"][0]>0 for k in ("previous","minimum"))}
    for name,rows in (("cases",cases),("hands",hands)):
        write_csv(TRIAL/(name+".csv"),rows)
    report["sha256"] = {p.name:digest(p) for p in TRIAL.iterdir() if p.suffix in (".csv",".gz",".jsonl") or p.name=="manifest.json"}
    write_atomic(TRIAL/"report.json",report)
    print(json.dumps(report,indent=2),flush=True)


@torch.inference_mode()
def example():
    directory = OUT.parent/"river-frequency-random-5810000"
    directory.mkdir(exist_ok=True)
    def factory():
        return load_candidate(OUT/"candidate.json")
    with FileLock(str(directory/"study.lock"),timeout=0):
        collect_fixed(directory,1,1,1,5810000,{"candidate":manifest()["candidate"],"seed":5810000},factory)
        h, = records(directory)
        net = terminal_payout(h)
        if net!=h["winnings_chips"]:
            raise ValueError("Single-deal settlement differs")
        result = {"seed":h["policy_seed"],"hole":h["hole_cards"],"board":h["board"],"net_bb":net/BIG_BLIND,
                  "decisions":verify_policy([h],factory()),"action":h["server_frames"][-1]["action"]}
        write_atomic(directory/"report.json",result)
        print(result,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("live","audit","example"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command=="example":
        example()
    else:
        TRIAL.mkdir(exist_ok=True)
        with FileLock(str(TRIAL/"study.lock"),timeout=0):
            if args.command=="live":
                collect_fixed(TRIAL,1,N,N,SEED,manifest(),policy)
            audit()
