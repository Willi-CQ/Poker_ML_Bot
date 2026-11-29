"""Verify and package the frequency-corrected practice bank and its prospective test."""

import argparse
import json
import shutil
import sys

import numpy as np

from train_river_frequency import (OUT, PREVIOUS, ROOT, SPLITS, TRIAL, digest, ledger, read_rows, source_inventory)
from train_river_raise_curriculum import made, write_csv
from audit_slumbot_pipeline import terminal_payout
from overnight_diagnostics import closing_alternatives
from slumbot import BIG_BLIND
from slumbot_equity_forecast import card_ids
from slumbot_turn_archive import write_atomic


PAPER = ROOT/"paper"


def coverage():
    training = read_rows(OUT/"templates.csv")
    labels = np.array(["straight_or_better","two_pair_or_trips","one_pair","high_card"])
    strength = labels[made([int(r["hero_rank"]) for r in training])]
    names,group = np.unique([r["category"]+"/"+s for r,s in zip(training,strength)],return_inverse=True)
    price = np.array([float(r["price"]) for r in training])
    pot = np.array([float(r["pot"]) for r in training])
    gain = np.array([float(r["gain"]) for r in training])
    weight = np.clip((10+pot+price)/40,.5,4.)
    with np.load(OUT/"practice.npz") as bank:
        repetitions = np.bincount(bank["template"],minlength=len(training))
    if np.any(repetitions==0):
        raise ValueError("Missing practice cards for a live template")
    rows = []
    for i,name in enumerate(names):
        mask = group==i
        rows.append({"category":name,"live_raises":int(mask.sum()),"practice_rows":int(repetitions[mask].sum()),
                     "raw_mass":float(repetitions[mask].sum()/repetitions.sum()),"corrected_mass":float(mask.mean()),
                     "raw_mass_after_pot_weight":float(np.dot(repetitions[mask],weight[mask])/np.dot(repetitions,weight)),
                     "corrected_mass_after_pot_weight":float(weight[mask].sum()/weight.sum()),
                     "live_flat_better":int((gain[mask]>0).sum()),"live_raise_better":int((gain[mask]<0).sum()),
                     "equal_payoff":int((gain[mask]==0).sum())})
    write_csv(OUT/"category-weights.csv",rows)
    costly = [{**r,"own_hand_class":s,"practice_rows":int(n)} for r,s,n in zip(training,strength,repetitions)
              if float(r["price"])>=50]
    write_csv(OUT/"expensive-replies.csv",costly)


def verify():
    sys.path.insert(0,str(PAPER/"analysis"))
    from raise_curriculum import verify_card_files
    fit = json.loads((OUT/"fit.json").read_bytes())
    for name,h in fit["registered_files"].items():
        if digest(OUT/name)!=h:
            raise ValueError("Training bank differs from its fit")
    training = read_rows(OUT/"templates.csv")
    index = {int(r["seed"]):r for r in training}
    if len(index)!=len(training):
        raise ValueError("Duplicate historical continuation")
    training_paths = {ROOT/r["path"] for r in source_inventory()}
    paths = sorted(training_paths)+[d/"hands-00001.jsonl.gz" for _,d,_,_ in SPLITS[1:]]
    boards, found = set(), set()
    other_sizes = 0
    for path in paths:
        for hand in ledger(path):
            if len(hand["board"])==5:
                boards.add(tuple(sorted(card_ids(hand["board"]))))
            seed = hand["policy_seed"]
            row = index.get(seed)
            if path in training_paths:
                first = next((d for d in hand["decisions"] if d["information_state"]["street"]=="river"
                              and d["action_kind"]=="raise"),None)
                matches = first is not None and first["wire_action"]=="b"+str(first["raise_to_bounds_chips"][0])
                other_sizes += int(first is not None and not matches)
                if (row is not None)!=matches or (matches and first["step"]!=int(row["step"])):
                    raise ValueError("The independent census found a missing or ineligible training case")
            if row is None:
                continue
            final = hand["server_frames"][-1]
            action = hand["decisions"][int(row["step"])]
            frame = hand["server_frames"][int(row["step"])]
            if (seed in found or (ROOT/row["source"])!=path or row["complete_history"]!=final["action"]
                    or row["history"]!=frame["action"] or not final["action"].startswith(row["history"]+action["wire_action"])
                    or action["wire_action"]!="b"+str(action["raise_to_bounds_chips"][0])):
                raise ValueError("Trace or first raise differs from archive")
            alt = next(a for a in closing_alternatives(hand,terminal_payout(hand)/BIG_BLIND)
                       if a["branch"]=="flat_instead_of_first_sampled_raise")
            np.testing.assert_allclose([float(row[k]) for k in ("price","pot","played","flat","gain")],
                [alt[k] for k in ("price","pot","played_above_fold_bb","alternative_above_fold_bb","alternative_gain_bb")])
            found.add(seed)
    if found!=set(index):
        raise ValueError("Missing observed training trace")
    for name in ("synthetic-train.npz","synthetic-test.npz"):
        with np.load(PREVIOUS/name) as b:
            boards.update(tuple(map(int,board)) for board in b["boards"])
    excluded = len(boards)
    verify_card_files(training,boards,[(OUT/"practice.npz",1000000)])
    write_atomic(OUT/"verification.json",{"verified_templates":len(found),"excluded_boards":excluded,
                 "nonminimum_first_raises_excluded":other_sizes,
                 "verified_synthetic_cases":1000000,"practice_sha256":digest(OUT/"practice.npz"),
                 "verified":["cards","all 990 compatible opponents per case","minimum-raise provenance",
                             "both made-hand tiers","complete continuation","repriced chip target","disjoint boards"]})


def export():
    coverage()
    fit = json.loads((OUT/"fit.json").read_bytes())
    trial = json.loads((TRIAL/"report.json").read_bytes())
    single = OUT.parent/"river-frequency-random-5810000"/"report.json"
    files = {}
    for folder,names,prefix in (
            (OUT,("templates.csv","practice.npz","sources.json","controls.json","candidate.json","design.json",
                  "verification.json","category-weights.csv","expensive-replies.csv"),"frequency_"),
            (TRIAL,("cases.csv","hands.csv","manifest.json"),"frequency_fresh_"),
            (single.parent,(single.name,),"frequency_random_")):
        for n in names:
            path, target = folder/n,PAPER/"data"/(prefix+n)
            value = digest(path)
            if folder==TRIAL and value!=trial["sha256"][n]:
                raise ValueError("Prospective evidence differs")
            if folder==OUT:
                expected = {**fit["registered_files"],"controls.json":fit["controls_sha256"],"candidate.json":fit["candidate_sha256"]}
                if (n in expected and value!=expected[n]) or (
                    n=="verification.json" and json.loads(path.read_bytes())["practice_sha256"]!=fit["registered_files"]["practice.npz"]):
                    raise ValueError("Fit or bank certificate differs")
            shutil.copyfile(path,target)
            files[target.name] = value
    write_atomic(PAPER/"data"/"frequency.json",{"fit":fit,"trial":trial,"files":files})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("coverage","verify","export"))
    args = parser.parse_args()
    {"coverage":coverage,"verify":verify,"export":export}[args.command]()
