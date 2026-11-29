"""Train, seal and compare the two overnight corrections with chronological hand boundaries."""

import argparse
import csv
from datetime import datetime, timezone
import json
import random
from pathlib import Path

import torch

from overnight_diagnostics import DIAG, FIT, base, read_split, river_rows
from overnight_math import FEATURES, OUTCOMES, blocked_effect, fit_penalty, fit_supervised, predict, score, synthetic_score
from overnight_policy import CALL, FOLD, FORMAT, public_row
from audit_equity_observer import csv_table
from run_equity_observer import freeze
from run_river_consistency import HEAD, MODEL, sha
from slumbot import information_state, parse_action
from slumbot_call_fold import DECK
from slumbot_turn_archive import write_atomic


def read_rows(path):
    text_fields = {"history", "move", "target", "hole", "board"}
    ints = {"seed","hand","step","button","turn_call","facing_raise"}
    with path.open(encoding="utf8") as stream:
        return [{k: (v if k in text_fields else int(v) if k in ints else float(v)) for k,v in row.items()}
                for row in csv.DictReader(stream)]


@torch.inference_mode()
def fixtures(training, parent, seed, n):
    """New cards on training lines. Price the closing call against all 990 legal uniform holdings."""
    rng = random.Random(seed)
    rows=[]
    for i in range(n):
        history = rng.choice(training)["history"]
        state = parse_action(history)
        cards = rng.sample(DECK,7)
        info = information_state(state,state.actor,cards[:2],cards[2:])
        p = parent.action_logits(info).softmax(0)
        row = public_row(state,cards[:2],cards[2:],parent,float(p[CALL]),float(p[FOLD]))
        gain = row["uniform"]*(row["pot"]+row["price"])-row["price"]
        rows.append({**row,"hand":i+1,"history":history,"hole":" ".join(cards[:2]),"board":" ".join(cards[2:]),"gain":gain})
    return rows


def model(kind,coef,**settings):
    return {"format":FORMAT,"features":list(FEATURES),"parent_sha256":sha(HEAD),"range_sha256":sha(MODEL),
            "kind":kind,"coef":coef,"strength":.65,"temperature_equity":.08,**settings}


def select_penalty(real, validation, training, development, trials, attempt):
    choices=[]
    for scale in (.5,2.,8.,32.,128.):
        for ridge in (.012,.06):
            fitted=fit_penalty(real,training,ridge,scale)
            m=model("penalty",fitted,ridge=ridge,synthetic_scale=scale,price_extra=3.)
            synth=synthetic_score(development,m)
            actual=score(validation,m,7001,2000)
            trials.append({"attempt":attempt,"kind":"penalty","ridge":ridge,"scale":scale,
                           "development":synth,"validation":actual})
            if synth["direction_pass"]:
                choices.append((actual["vs_parent_bb100"]["ci95"][0],m))
    return max(choices,key=lambda c:c[0])[1] if choices else None


def train():
    if json.loads((DIAG/"summary.json").read_bytes())["source_hands"]!=7000:
        raise ValueError("Complete the 7000-hand discovery export first")
    real=read_rows(DIAG/"closing-river.csv")
    p=base()
    valid=list(river_rows(read_split(7001,9000),p))
    csv_table(FIT/"validation.csv",list(valid[0]),valid)
    banks={}
    for name,seed,count in (("train",5200001,320),("development",5200002,256)):
        banks[name]=fixtures(real,p,seed,count)
    selected={}
    trials=[]
    synthetic_checks=[]
    for attempt in range(4):
        m=select_penalty(real,valid,banks["train"],banks["development"],trials,attempt+1)
        test_seed=5200003+attempt
        banks["test"]=fixtures(real,p,test_seed,512)
        check=None if m is None else synthetic_score(banks["test"],m)
        synthetic_checks.append({"attempt":attempt+1,"test_seed":test_seed,"result":check})
        if check and check["direction_pass"]:
            selected["penalty"]=m
            break
        # An unsuccessful synthetic check becomes development data. The next
        # verification draws different holdings/boards before real test access.
        banks["train"].extend(banks["test"])
    if "penalty" not in selected:
        raise ValueError("Independent synthetic direction failed; real holdout remains unopened")
    for name,bank in banks.items():
        csv_table(FIT/f"synthetic-{name}.csv",list(bank[0]),bank)
    choices=[]
    for ridge in (.003,.03,.15):
        m=model("supervised",fit_supervised(real,ridge),ridge=ridge)
        actual=score(valid,m,7001,2000)
        trials.append({"kind":"supervised","ridge":ridge,"validation":actual})
        choices.append((actual["brier_candidate"],m))
    selected["supervised"]=min(choices,key=lambda c:c[0])[1]
    k=selected["penalty"]
    unit=model("penalty",fit_penalty(real,banks["train"],k["ridge"],k["synthetic_scale"],price_extra=0.),
               ridge=k["ridge"],synthetic_scale=k["synthetic_scale"],price_extra=0.)
    selected["unit"]=unit
    provenance={"design_sha256":sha(FIT/"study-design.json"),"discovery_cases_sha256":sha(DIAG/"closing-river.csv"),
                "validation_sha256":sha(FIT/"validation.csv"),"synthetic_train_sha256":sha(FIT/"synthetic-train.csv"),
                "training_deals":7000,"validation_deals":2000,"training_spots":len(real),"validation_spots":len(valid)}
    for name,m in selected.items():
        freeze(FIT/(name+".json"),{**m,**provenance})
    freeze(FIT/"freeze.json",{**provenance,"models":{name:sha(FIT/(name+".json")) for name in selected},
        "code_sha256":{file:sha(Path(__file__).with_name(file)) for file in
            ("overnight_math.py","overnight_policy.py","overnight_diagnostics.py","train_overnight_repair.py")},
        "validation_trials":trials,"synthetic_checks":synthetic_checks,
        "synthetic_test":{name:synthetic_score(banks["test"],m) for name,m in selected.items()}})
    receipt=FIT/"freeze-receipt.json"
    if not receipt.exists():
        write_atomic(receipt,{"sealed_at_utc":datetime.now(timezone.utc).isoformat(),
                              "freeze_sha256":sha(FIT/"freeze.json"),"last_source_label_used":9000})
    print("Sealed before holdout:",list(selected),flush=True)


def holdout():
    sealed=json.loads((FIT/"freeze.json").read_bytes())
    receipt=json.loads((FIT/"freeze-receipt.json").read_bytes())
    if receipt["freeze_sha256"]!=sha(FIT/"freeze.json") or receipt["last_source_label_used"]!=9000:
        raise ValueError("Unexpected pre-holdout freeze receipt")
    if any(sha(FIT/(k+".json"))!=digest for k,digest in sealed["models"].items()):
        raise ValueError("Frozen model checksum mismatch")
    if any(sha(Path(__file__).with_name(k))!=v for k,v in sealed["code_sha256"].items()):
        raise ValueError("Frozen training or inference code differs")
    rows=list(river_rows(read_split(9001,10000),base()))
    scores={}
    for name in sealed["models"]:
        m=json.loads((FIT/(name+".json")).read_bytes())
        scores[name]=score(rows,m,9001,1000)
        calls,forecast=predict(rows,m)
        for i,r in enumerate(rows):
            r[name+"_call"]=float(calls[i])
            if forecast is not None:
                r.update({name+"_"+k:float(p) for k,p in zip(OUTCOMES,forecast[i])})
    csv_table(FIT/"holdout-cases.csv",list(rows[0]),rows)
    active=["parent","penalty"]
    if scores["penalty"]["vs_parent_bb100"]["ci95"][0]<=0 or not sealed["synthetic_test"]["penalty"]["direction_pass"]:
        active.append("supervised")
    freeze(FIT/"holdout.json",{"hands":1000,"first":9001,"scores":scores,"fresh_arms":active,
                              "freeze_sha256":sha(FIT/"freeze.json"),"cases_sha256":sha(FIT/"holdout-cases.csv")})
    print("Active fresh arms",active,flush=True)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command",choices=("train","holdout"))
    torch.set_num_threads(1)
    if cli.parse_args().command=="train":
        train()
    else:
        holdout()
