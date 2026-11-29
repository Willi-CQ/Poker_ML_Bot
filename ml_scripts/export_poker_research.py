"""Build portable research tables from the original Slumbot hand ledgers."""

import argparse
import csv
from itertools import permutations
import json
from pathlib import Path

import torch

from audit_slumbot_pipeline import river_share, terminal_payout
from loss_replay_deals import extract
from loss_replay_policy import load_loss_replay
from slumbot import BIG_BLIND, POSITIONS, parse_action
from slumbot_call_fold import uniform_equity
from slumbot_error_batch import HEAD
from train_loss_replay import baseline
from train_pot_control import EVAL
from train_slumbot_targeted import sha


ROOT = EVAL.parent
PAPER = ROOT/"paper"
ARCHIVE = EVAL/"slumbot-errors-10000-3100000"
CURRENT = EVAL/"slumbot-guarded-5000-3500000"
GUARDED = EVAL/"loss-replay-guarded-3210011"
DIRECT = EVAL/"loss-replay-3210010"


def dump_csv(path, rows):
    if not rows:
        raise ValueError(f"Empty table {path}")
    with path.open("w",newline="",encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def first_river(hand, cohort, index):
    for f, move in zip(hand["server_frames"][:-1],hand["decisions"],strict=True):
        if len(f["board"]) != 5:
            continue
        state = parse_action(f["action"])
        c = (max(state.bets)-min(state.bets))/BIG_BLIND
        if c >= 10:
            return {"cohort":cohort, "hand":index, "equity":uniform_equity(tuple(f["hole_cards"]),tuple(f["board"])),
                    "line":state.history[-1]["action_kind"], "pot":state.pot/BIG_BLIND,"price":c,
                    "share":river_share(hand,f), "actual_action":move["action_kind"]}


def suit_probe(hand, index):
    for frame in hand["server_frames"][:-1]:
        board = frame["board"]
        if len(board) not in (3, 4):
            continue
        state = parse_action(frame["action"])
        price = (max(state.bets) - min(state.bets)) / BIG_BLIND
        invested = state.spent[state.actor] / BIG_BLIND
        crossing = invested < 20 <= invested + price
        if price <= 0 or (price < 2 and not crossing):
            continue
        threshold = .50 if crossing else .35
        rows = []
        for perm in permutations("cdhs"):
            conversion = str.maketrans("cdhs", "".join(perm))
            hero = tuple(c.translate(conversion) for c in frame["hole_cards"])
            community = tuple(c.translate(conversion) for c in board)
            rows.append({"hand": index, "street": "flop" if len(board)==3 else "turn", "line": frame["action"],
                         "perm": "".join(perm), "equity": uniform_equity(hero,community), "threshold": threshold})
        return rows
    return []


def first_commitment(hand):
    seat = POSITIONS.index(hand["position"])
    for frame, move in zip(hand["server_frames"][:-1], hand["decisions"], strict=True):
        after = parse_action(frame["action"] + move["wire_action"])
        if after.spent[seat] >= 50 * BIG_BLIND:
            return {"hand":hand["hand"], "street":move["information_state"]["street"],
                    "move":move["action_kind"], "net_bb":hand["winnings_chips"]/BIG_BLIND}


def export_raise_trial(data, fingerprints):
    from train_raise_control import FIT, TRIAL, SEED, opportunity
    from raise_control_policy import FEATURES
    fitfile = FIT/"training.json"
    fit = json.loads(fitfile.read_bytes())
    if sha(CURRENT/"hands.jsonl") != fit["source_sha256"] or sha(FIT/"candidate.pt")!=fit["candidate_sha256"]:
        raise ValueError("Raise fit differs from its source or checkpoint")
    (data/"raise_fit.json").write_text(json.dumps(fit,indent=2)+"\n",encoding="utf8")
    fit_cases = []
    with (CURRENT/"hands.jsonl").open(encoding="utf8") as raw:
        for h in map(json.loads,raw):
            s = opportunity(h)
            if s:
                fit_cases.append({"hand":h["hand"],"street":s["street"],"move":s["move"],"unit_delta_bb":s["unit_delta_bb"],
                                  "p_raise":s["p_raise"],"p_call":s["p_call"],**dict(zip(FEATURES,s["x"],strict=True))})
    dump_csv(data/"raise_fit_cases.csv",fit_cases)
    paths = [fitfile,FIT/"candidate.pt",data/"raise_ablation_protocol.json"]
    report_file = TRIAL/"summary.json"
    arm_counts = {}
    if report_file.exists():
        report = json.loads(report_file.read_bytes())
        design = json.loads((TRIAL/"manifest.json").read_bytes())
        if design["candidate_sha256"]!=fit["candidate_sha256"] or report["hands"]!=5000:
            raise ValueError("Raise trial belongs to another design")
        for name,digest in report["sha256"].items():
            if sha(TRIAL/name)!=digest:
                raise ValueError(f"Raise trial checksum failed for {name}")
            paths.append(TRIAL/name)
        paths.append(report_file)
        hands = []
        with (TRIAL/"finetuning.jsonl").open(encoding="utf8") as src, (TRIAL/"hands.jsonl").open(encoding="utf8") as ledger:
            for i,(h,raw) in enumerate(zip(map(json.loads,src),map(json.loads,ledger),strict=True)):
                if h["hand"] != i+1 or h["seed"]!=SEED+i or h["seed"]!=raw["policy_seed"]:
                    raise ValueError("Raise trial hand order differs")
                s = h["raise_control"]
                committed = first_commitment(raw)
                row = {"hand":i+1,"policy_seed":h["seed"],"split":h["split"],
                       "arm":h["policy_variant"],"seat":h["position"],"net_bb":h["net_bb"],
                       "street":s["street"] if s else "", "move":s["move"] if s else "",
                       "unit_delta_bb":s["unit_delta_bb"] if s else 0.,
                       "p_raise":s["p_raise"] if s else "", "p_call":s["p_call"] if s else "",
                       "hero":" ".join(h["cards"]) if s else "", "price_bb":s["price_bb"] if s else "",
                       "invested_bb":s["invested_bb"] if s else "",
                       "board":" ".join(raw["server_frames"][s["step"]]["board"]) if s else "",
                       "commit_move":committed["move"] if committed else "",
                       "commit_street":committed["street"] if committed else ""}
                row.update({k:s["x"][j] if s else "" for j,k in enumerate(FEATURES) if k not in row})
                hands.append(row)
                arm_counts[h["policy_variant"]] = arm_counts.get(h["policy_variant"],0)+1
        if arm_counts != {k:v["hands"] for k,v in report["arms"].items()}:
            raise ValueError("Portable trial counts differ from the signed-off summary")
        dump_csv(data/"raise_hands.csv",hands)
        (data/"raise_trial.json").write_text(json.dumps({"design":design,"result":report},indent=2)+"\n",encoding="utf8")
    fingerprints.update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    return arm_counts


@torch.inference_mode()
def export(historical):
    data = PAPER/"data"
    data.mkdir(parents=True,exist_ok=True)
    parent = baseline()
    gates = [load_loss_replay(parent,p/"weighted.pt",sha(HEAD)).gate for p in (DIRECT,GUARDED)]
    sources = [("targeted",EVAL/"slumbot-audit-2000-2400000/hands.jsonl"),
               ("synthetic",EVAL/"slumbot-synthetic-folds-1500-2800000/hands.jsonl")]
    pilot = EVAL/"slumbot-pot-control-3000000"
    sources += [("potpilot",pilot/name/"hands.jsonl") for name in ("abba","continuation")]
    sources += [("archive",f) for f in sorted(ARCHIVE.glob("block-*/hands.jsonl"))]
    sources += [("direct",EVAL/"slumbot-loss-replay-3300000/hands.jsonl"),
                ("guarded",EVAL/"slumbot-loss-replay-guarded-3400000/hands.jsonl")]
    if not historical:
        final = json.loads((CURRENT/"summary.json").read_bytes())
        if final["ledger_sha256"] != sha(CURRENT/"hands.jsonl") or final["primary"]["hands"] != 5000:
            raise ValueError("Final evaluation is incomplete")
        sources.append(("prospective",CURRENT/"hands.jsonl"))
    hands, rivers, scores, counts, fingerprints = [], [], [], {}, {}
    suits = []
    for group,file in sources:
        fingerprints[file.relative_to(ROOT).as_posix()] = sha(file)
        with file.open(encoding="utf8") as stream:
            for h in map(json.loads,stream):
                if group == "potpilot" and h.get("policy_variant") == "starting":
                    continue
                cohort = group + "_control" if h.get("policy_variant") == "starting" else group
                index = counts[cohort] = counts.get(cohort,0)+1
                state = parse_action(h["server_frames"][-1]["action"])
                net = terminal_payout(h)/BIG_BLIND
                if net != h["winnings_chips"]/BIG_BLIND:
                    raise ValueError(f"Settlement mismatch {file}, hand {index}")
                last = state.history[-1]
                outcome = ("own_fold" if last["position"] == h["position"] else "opp_fold") if last["action_kind"]=="fold" else "showdown"
                hands.append({"cohort":cohort,"hand":index,"policy_seed":h["policy_seed"],"seat":h["position"],
                              "net_bb":net,"matched_bb":2*min(state.spent)/BIG_BLIND,"outcome":outcome,
                              "decisions":len(h["decisions"])})
                if (cohort=="archive" and index<=6000) or cohort=="prospective":
                    river = first_river(h,cohort,index)
                    if river:
                        rivers.append(river)
                if cohort=="archive" and index>7000 and len(suits)<128*24:
                    suits.extend(suit_probe(h,index))
                if (cohort=="archive" and index>7000) or cohort.endswith("_control"):
                    for spot in extract(h)["spots"]:
                        x = torch.tensor(spot["features"])
                        qd,qg = [float(g(x).sigmoid().item()) for g in gates]
                        p = spot["parent_fold"]
                        scores.append({"cohort":cohort,"hand":index,"step":spot["step"],"street":spot["street"],
                                       "gain_bb":spot["fold_minus_played_bb"],"fold_parent":p,"q_direct":qd,"q_guarded":qg,
                                       "fold_direct":p+(1-p)*qd,"fold_guarded":p+(1-p)*qg})
    expected = {"targeted":2000,"synthetic":1500,"potpilot":2000,"archive":10000,"direct":1000,"direct_control":1000,
                "guarded":1000,"guarded_control":1000}
    if not historical:
        expected["prospective"] = 5000
    if counts != expected:
        raise ValueError(f"Unexpected cohort counts {counts}")
    if len(suits) != 128*24:
        raise ValueError("Incomplete suit symmetry experiment")
    for name,rows in (("hands",hands),("rivers",rivers),("gates",scores),("suits",suits)):
        dump_csv(data/(name+".csv"),rows)
    agg_sources = {"archive":ARCHIVE/"summary.json","direct":DIRECT/"summary.json","guarded":GUARDED/"summary.json",
                   "paired":GUARDED/"fresh-paired.json","live_direct":EVAL/"slumbot-loss-replay-3300000/summary.json",
                   "live_guarded":EVAL/"slumbot-loss-replay-guarded-3400000/summary.json"}
    if not historical:
        agg_sources["prospective"] = CURRENT/"summary.json"
    stats = {key:json.loads(f.read_bytes()) for key,f in agg_sources.items()}
    fingerprints.update({f.relative_to(ROOT).as_posix():sha(f) for f in agg_sources.values()})
    for f in (HEAD,DIRECT/"weighted.pt",GUARDED/"weighted.pt",PAPER/"data/river_protocol.json",PAPER/"data/stopping_protocol.json"):
        fingerprints[f.relative_to(ROOT).as_posix()] = sha(f)
    if not historical:
        for f in (CURRENT/"manifest.json",CURRENT/"finetuning.jsonl"):
            fingerprints[f.relative_to(ROOT).as_posix()] = sha(f)
        first_spots, commitments = [], []
        with (CURRENT/"finetuning.jsonl").open(encoding="utf8") as source, (CURRENT/"hands.jsonl").open(encoding="utf8") as raw:
            for row,hand in zip(map(json.loads,source),map(json.loads,raw),strict=True):
                if row["hand"] != hand["hand"]:
                    raise ValueError("Misaligned prospective ledger")
                if row["spots"]:
                    first = row["spots"][0]
                    first_spots.append({"hand": row["hand"], "street": first["street"], "move": first["move"],
                                        "behavior_fold": first["behavior_fold"], "gain_bb": first["fold_minus_played_bb"]})
                else:
                    commitment = first_commitment(hand)
                    if commitment:
                        commitments.append(commitment)
        dump_csv(data/"first_spots.csv", first_spots)
        dump_csv(data/"commitments.csv", commitments)
    provenance = {"cohort_counts":counts,"sha256":fingerprints}
    if not historical and (EVAL/"raise-control-3600000/training.json").exists():
        provenance["raise_trial_counts"] = export_raise_trial(data,fingerprints)
    (data/"reports.json").write_text(json.dumps(stats,indent=2)+"\n",encoding="utf8")
    (data/"provenance.json").write_text(json.dumps(provenance,indent=2)+"\n",encoding="utf8")
    print(counts,flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--historical",action="store_true")
    cli.add_argument("--raise-trial",action="store_true",help="Refresh the raise study on top of the existing archival export")
    torch.set_num_threads(1)
    args=cli.parse_args()
    if args.raise_trial:
        path=PAPER/"data/provenance.json"
        record=json.loads(path.read_bytes())
        record["raise_trial_counts"] = export_raise_trial(PAPER/"data",record["sha256"])
        path.write_text(json.dumps(record,indent=2)+"\n",encoding="utf8")
    else:
        export(args.historical)
