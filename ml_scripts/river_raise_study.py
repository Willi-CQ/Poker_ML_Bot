"""Play the sealed agent directly or export the complete river-raise study."""

import argparse
import csv
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from phevaluator import evaluate_cards
import torch

from audit_slumbot_pipeline import terminal_payout, verify_policy
from river_raise_curriculum import feature_matrix, fraction, load_candidate
from run_river_consistency import collect_fixed, records, sha
from run_river_raise_pilot import TRIAL
from slumbot import BIG_BLIND, parse_action
from slumbot_equity_forecast import card_ids
from slumbot_turn_archive import write_atomic
from train_river_raise_curriculum import OUT, SPLITS, made, synthetic_columns, write_csv


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT/"paper"/"data"
SMOKE = OUT.parent/"river-raise-random-5610000"


def verify_banks():
    sys.path.insert(0,str(ROOT/"paper"/"analysis"))
    from raise_curriculum import card_check
    sources = json.loads((OUT/"report.json").read_bytes())["sources"]
    boards, seeds, summary = set(), set(), {}
    for split,directory,total,start in SPLITS:
        if sha(directory/"hands-00001.jsonl.gz")!=sources[split]["sha256"]:
            raise ValueError("Archive checksum mismatch")
        with (OUT/(split+".csv")).open(encoding="utf8",newline="") as stream:
            rows = {int(r["hand"]):r for r in csv.DictReader(stream)}
        num = 0
        for num,h in enumerate(records(directory),1):
            seed = h["policy_seed"]
            if seed!=start+num-1 or seed in seeds or h["hand"]!=num or terminal_payout(h)!=h["winnings_chips"]:
                raise ValueError("Overlapping data splits, wrong seed or invalid chip settlement")
            seeds.add(seed)
            if len(h["board"])==5:
                boards.add(tuple(sorted(card_ids(h["board"]))))
            d = next((d for d in h["decisions"] if d["action_kind"]=="raise" and
                      d["information_state"]["street"]=="river"),None)
            if (num in rows)!=(d is not None):
                raise ValueError("A sampled first raise was omitted or wrongly included")
            if d is None:
                continue
            r = rows[num]
            step = d["step"]
            frame,settled = h["server_frames"][step],h["server_frames"][-1]
            state = parse_action(frame["action"])
            end = parse_action(settled["action"])
            hero,villain,board = map(card_ids,(frame["hole_cards"],settled["bot_hole_cards"],frame["board"]))
            ranks = (evaluate_cards(*hero,*board),evaluate_cards(*villain,*board))
            share = (ranks[0]<ranks[1])+.5*(ranks[0]==ranks[1])
            price = (max(state.bets)-state.bets[state.actor])/BIG_BLIND
            flat = share*(state.pot/BIG_BLIND+price)-price
            played = (h["winnings_chips"]+state.spent[state.actor])/BIG_BLIND
            if (frame.get("bot_hole_cards") or len(set(hero+villain+board))!=9 or
                    (int(r["step"]),int(r["seed"]),r["history"])!=(step,seed,frame["action"]) or
                    d["wire_action"]!=f"b{state.raise_bounds()[0]}"):
                raise ValueError("Template or public observation differs from its source")
            np.testing.assert_allclose([float(r[k]) for k in ("price","flat","played","gain","payment","end_pot")],
                [price,flat,played,flat-played,(end.spent[state.actor]-state.spent[state.actor])/BIG_BLIND,end.pot/BIG_BLIND])
        if num!=total:
            raise ValueError("Source archive incomplete")
        summary[split] = {"deals":num,"first_raises":len(rows),"archive_sha256":sources[split]["sha256"]}
    for split in ("train","test"):
        with np.load(OUT/("synthetic-"+split+".npz"),allow_pickle=False) as data:
            if any(tuple(map(int,b)) in boards for b in data["boards"]):
                raise ValueError("Synthetic board was observed in an archived deal")
    card_check(OUT,"")
    certificate = {"sources":summary,"unique_policy_seeds":len(seeds),"distinct_exposed_archive_boards":len(boards),
                   "synthetic_train_verified":1000000,"synthetic_test_verified":100000,
                   "synthetic_checks":["legal cards","unique boards and hero holdings","all 990 opposing holdings per case",
                                       "both template strength tiers","chip targets","archive board exclusion"],
                   "files":{n:sha(OUT/n) for n in ("candidate.json","train.csv","validation.csv","test.csv",
                                                    "synthetic-train.npz","synthetic-test.npz")}}
    write_atomic(OUT/"verification.json",certificate)
    print("All archived hands and synthetic banks verified",summary,flush=True)


def categories():
    model = json.loads((OUT/"candidate.json").read_bytes())
    report = []
    def record(split, names, groups, data):
        gains = data["gain"]
        change = fraction(feature_matrix(data),model)
        counts = np.bincount(groups,minlength=len(names))
        def totals(values):
            return np.bincount(groups,weights=values,minlength=len(names))
        metrics = {"call_better":totals(gains>0),"raise_better":totals(gains<0),"tie":totals(gains==0),
                   "flat_better_bb":totals(np.maximum(0,gains)),"raise_better_bb":totals(np.maximum(0,-gains)),
                   "expected_flat_count":totals(change),"mixed_minus_min_bb":totals(change*gains)}
        for i,name in enumerate(names):
            if counts[i]:
                report.append({"split":split,"category":name,"opportunities":int(counts[i]),
                               **{k:(int(v[i]) if k in ("call_better","raise_better","tie") else float(v[i]))
                                  for k,v in metrics.items()}})
    for split,_,_,_ in SPLITS:
        with (OUT/(split+".csv")).open(encoding="utf8",newline="") as stream:
            rows = list(csv.DictReader(stream))
        data = {key:np.array([float(r[key]) for r in rows]) for key in
                ("price","pot","opp_raise","button","aggression","equity","flush","paired","gain","hero_rank")}
        labels = np.array(["straight_or_better","two_pair_or_trips","one_pair","high_card"])[made(data["hero_rank"])]
        names,groups = np.unique([r["category"]+"/"+s for r,s in zip(rows,labels)],return_inverse=True)
        record("live_"+split,names,groups,data)
        if split=="train":
            for synth in ("train","test"):
                with np.load(OUT/("synthetic-"+synth+".npz"),allow_pickle=False) as bank:
                    record("synthetic_"+synth,names,groups[bank["template"]],synthetic_columns(data,bank))
    write_csv(OUT/"training-categories.csv",report)


@torch.inference_mode()
def play(output, count, seed):
    model = OUT/"candidate.json"
    if sha(model)!=json.loads((OUT/"report.json").read_bytes())["candidate_sha256"]:
        raise ValueError("Candidate differs from the completed training run")
    factory = lambda:load_candidate(model)
    collect_fixed(output,1,count,count,seed,{"policy":sha(model),"count":count,"seed":seed,
                  "mode":"Deploy the frozen mixed model directly on every deal"},factory)
    policy = factory()
    rows = []
    for hand in records(output):
        moves = verify_policy([hand],policy)
        net = terminal_payout(hand)
        if net!=hand["winnings_chips"]:
            raise ValueError("Candidate settlement differs")
        rows.append({"hand":hand["hand"],"seed":hand["policy_seed"],"hole":" ".join(hand["hole_cards"]),
                     "board":" ".join(hand["board"]),"seat":hand["position"],"decisions":moves,
                     "line":hand["server_frames"][-1]["action"],"net_bb":net/BIG_BLIND})
    if len(rows)!=count:
        raise ValueError("Candidate evaluation interrupted before its target")
    write_csv(output/"hands.csv",rows)
    print("Direct candidate deals:",len(rows),"last hand:",rows[-1],flush=True)


def export():
    training = json.loads((OUT/"report.json").read_bytes())
    pilot = json.loads((TRIAL/"report.json").read_bytes())
    categories()
    destinations = {}
    for directory,files in ((OUT,training["files"]),(TRIAL,pilot["sha256"])):
        prefix = "curriculum_" if directory==OUT else "curriculum_pilot_"
        for name,digest in files.items():
            source = directory/name
            if sha(source)!=digest:
                raise ValueError(f"Provenance mismatch: {source}")
            if source.suffix in (".json",".csv",".npz"):
                target = PAPER/(prefix+name)
                shutil.copyfile(source,target)
                destinations[target.name] = digest
    with (OUT/"train.csv").open(encoding="utf8",newline="") as stream:
        templates = {int(row["hand"]):(i,row) for i,row in enumerate(csv.DictReader(stream))}
    paths = []
    for hand in records(SPLITS[0][1]):
        if hand["hand"] in templates:
            i,r = templates[hand["hand"]]
            trace = hand["server_frames"][-1]["action"]
            if not trace.startswith(r["history"]+hand["decisions"][int(r["step"])]["wire_action"]):
                raise ValueError("Template does not match settled betting trace")
            paths.append({"template":i,"seed":r["seed"],"history":r["history"],
                          "complete_history":trace,"reply":r["reply"]})
    if [r["template"] for r in paths]!=list(range(len(templates))):
        raise ValueError("Incomplete indexed training templates")
    name = "curriculum_paths.csv"
    write_csv(PAPER/name,paths)
    destinations[name] = sha(PAPER/name)
    responses = []
    for hand in records(TRIAL):
        for d in hand["decisions"]:
            trigger = d.get("first_river_raise")
            if trigger is None:
                continue
            frame = hand["server_frames"][d["step"]]
            size = len(parse_action(frame["action"]).history)
            reply = hand["action_history"][size+1:] if trigger["branch"]!="flat" else []
            if reply and reply[0]["position"]==hand["position"]:
                raise ValueError("Expected the opponent to act first after a raise")
            responses.append({"hand":hand["hand"],"branch":trigger["branch"],"wire":d["wire_action"],
                              "history":frame["action"],"settled":hand["server_frames"][-1]["action"],
                              "reply":reply[0]["action_kind"] if reply else "closed"})
    name = "curriculum_pilot_responses.csv"
    write_csv(PAPER/name,responses)
    destinations[name] = sha(PAPER/name)
    name = "curriculum_categories.csv"
    shutil.copyfile(OUT/"training-categories.csv",PAPER/name)
    destinations[name] = sha(PAPER/name)
    name = "curriculum_verification.json"
    shutil.copyfile(OUT/"verification.json",PAPER/name)
    destinations[name] = sha(PAPER/name)
    smoke = SMOKE/"hands.csv"
    if not smoke.is_file():
        raise ValueError("Standalone random hand missing")
    name = "curriculum_random.csv"
    shutil.copyfile(smoke,PAPER/name)
    destinations[name] = sha(smoke)
    write_atomic(PAPER/"curriculum.json",{"training":training,"pilot":pilot,"files":destinations})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_subparsers(dest="mode",required=True)
    play_args = mode.add_parser("play")
    play_args.add_argument("--output",type=Path,default=SMOKE)
    play_args.add_argument("--hands",type=int,default=1)
    play_args.add_argument("--seed",type=int,default=5610000)
    mode.add_parser("export")
    mode.add_parser("categories")
    mode.add_parser("verify")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.mode=="play":
        play(args.output,args.hands,args.seed)
    elif args.mode=="categories":
        categories()
    elif args.mode=="verify":
        verify_banks()
    else:
        export()
