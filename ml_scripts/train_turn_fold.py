"""Train a turn continuation filter and evaluate it against its frozen raise-control parent."""

import argparse
from collections import Counter
import json

import numpy as np
from phevaluator import evaluate_cards
import torch

from train_raise_control import (EVAL, FIT as PREVIOUS_FIT, MODEL, SOURCE, TRIAL as PREVIOUS_TRIAL,
                                interval, load_raise_control, opportunity, parent, sha)
from audit_slumbot_pipeline import verify_policy
from evaluate_slumbot import SlumbotClient, write_json
from run_guarded_5000 import finetuning_row
from slumbot import BIG_BLIND, STARTING_STACK, information_state, parse_action
from slumbot_call_fold import DECK
from train_slumbot_pilot import collect, read_hands, test_variant
from turn_fold_policy import CAP, FEATURES, FORMAT, SCALE_BB, design, fraction, load_turn_fold
from decisions import ACTIONS


FIT = EVAL / "turn-fold-3800000"
TRIAL = EVAL / "slumbot-turn-fold-3900000"
PARENT = PREVIOUS_FIT / "candidate.pt"
N, BLOCK, SEED = 5000, 500, 3900000
RIDGE = 8.


def reference():
    return load_raise_control(parent(), PARENT, sha(MODEL))


def turn_all_in_returns(hand, board):
    """Every legal river after both stacks went in on the turn, one weight per source hand."""
    final = parse_action(hand["server_frames"][-1]["action"])
    if (final.spent != (STARTING_STACK, STARTING_STACK) or final.history[-1]["street"] != "turn"
            or final.folded is not None):
        return []
    hero = hand["hole_cards"]
    other = hand["server_frames"][-1]["bot_hole_cards"]
    dead = set([*hero, *other, *board])
    if len(board) != 4 or len(dead) != 8:
        raise ValueError("Invalid turn all-in cards")
    values = []
    for river in DECK:
        if river not in dead:
            h = evaluate_cards(*hero, *board, river)
            v = evaluate_cards(*other, *board, river)
            values.append(((h < v) - (h > v)) * (STARTING_STACK / BIG_BLIND))
    return values


def label(hand, spot):
    if not spot or spot["street"] != "turn":
        return None
    frame = hand["server_frames"][spot["step"]]
    raw = -spot["invested_bb"] - hand["winnings_chips"] / BIG_BLIND
    returns = turn_all_in_returns(hand, frame["board"])
    fitted = -spot["invested_bb"] - np.mean(returns) if returns else raw
    return {"step":spot["step"], "x":spot["x"], "move":spot["move"], "fold_gain_bb":raw,
            "training_gain_bb":float(fitted), "river_returns_bb":returns}


def source_paths():
    for folder, seed in ((SOURCE,3500000), (PREVIOUS_TRIAL,3700000)):
        report = json.loads((folder/"summary.json").read_bytes())
        manifest = json.loads((folder/"manifest.json").read_bytes())
        ledger = folder/"hands.jsonl"
        expected = report["ledger_sha256"] if folder == SOURCE else report["sha256"]["hands.jsonl"]
        model_sha = sha(MODEL if folder == SOURCE else PARENT)
        if sha(ledger) != expected or manifest["candidate_sha256"] != model_sha:
            raise ValueError(f"Unknown source lineage {folder}")
        yield folder, seed, expected


@torch.inference_mode()
def source_cases(base):
    cases, hashes = [], {}
    for folder, seed, checksum in source_paths():
        hashes[folder.name] = checksum
        hands = read_hands(folder/"hands.jsonl", N, 1, seed)
        if len(hands) != N:
            raise ValueError("Incomplete source")
        for h in hands:
            spot = opportunity(h)
            s = label(h, spot)
            if not s:
                continue
            d = h["decisions"][s["step"]]
            frame = h["server_frames"][s["step"]]
            state = parse_action(frame["action"])
            info = information_state(state, state.actor, frame["hole_cards"], frame["board"])
            probs = base.action_logits(info).softmax(0)
            move = s["move"]
            p_logged = d["action_probabilities"][move]
            p_parent = float(probs[ACTIONS.index(move)])
            if p_logged <= 0. or not 0 <= p_parent / p_logged <= 1.75001:
                raise ValueError("Unexpected importance ratio between known source policies")
            cases.append({**s,"source":folder.name,"hand":h["hand"],"seed":h["policy_seed"],
                          "behavior_probability":p_logged,"parent_probability":p_parent,
                          "ratio":p_parent / p_logged,"net_bb":h["winnings_chips"]/BIG_BLIND})
    return cases, hashes


def case_score(s, weights, gain="fold_gain_bb"):
    if s["move"] == "fold":
        return 0.
    return s["ratio"] * fraction(weights,s["x"],s["move"]) * s[gain]


def train():
    cases, hashes = source_cases(reference())
    observed = [s for s in cases if s["hand"] <= 3000 and s["move"] in ("call","raise")]
    x = np.array([design(s["x"],s["move"]) for s in observed])
    w = np.array([s["ratio"] for s in observed])
    y = np.array([s["training_gain_bb"] for s in observed])
    beta = np.linalg.solve(x.T @ (w[:,None] * x) + RIDGE * np.eye(x.shape[1]), x.T @ (w*y))
    FIT.mkdir(exist_ok=True)
    saved = {"format":FORMAT, "parent_sha256":sha(PARENT), "sources":hashes, "features":list(FEATURES),
             "weights":torch.tensor(beta, dtype=torch.float64), "ridge":RIDGE, "cap":CAP, "scale_bb":SCALE_BB}
    path = FIT/"candidate.pt"
    if path.exists():
        old = torch.load(path, weights_only=True)
        if old.keys()!=saved.keys() or any(not torch.equal(v,old[k]) if isinstance(v,torch.Tensor)
                                            else v!=old[k] for k,v in saved.items()):
            raise ValueError("Existing turn checkpoint differs")
    else:
        tmp = FIT/"candidate.partial"
        torch.save(saved,tmp)
        tmp.replace(path)
    with (FIT/"source-cases.jsonl").open("w",encoding="utf8") as f:
        for s in cases:
            f.write(json.dumps(s)+"\n")
    splits = {}
    for name,lo,hi in (("train",1,3000),("validation",3001,4000),("internal_test",4001,5000)):
        rows = [s for s in cases if lo <= s["hand"] <= hi]
        deals = 2*(hi-lo+1)
        splits[name] = {"hands":deals,"spots":len(rows),"moves":dict(Counter(s["move"] for s in rows)),
                        "turn_all_ins":sum(bool(s["river_returns_bb"]) for s in rows),
                        "large_losses":sum(s["net_bb"]<=-50 for s in rows),
                        "large_wins":sum(s["net_bb"]>=50 for s in rows),
                        "replay_bb100":sum(case_score(s,beta) for s in rows)*100/deals}
    result = {"parent_sha256":sha(PARENT),"candidate_sha256":sha(path),"sources":hashes,"ridge":RIDGE,
              "features":list(FEATURES),"weights":beta.tolist(),"cap":CAP,"scale_bb":SCALE_BB,"splits":splits,
              "cases_sha256":sha(FIT/"source-cases.jsonl")}
    write_json(FIT/"training.json",result,"w")
    print(json.dumps(result),flush=True)


def paired_score(s, weights, candidate, gain="fold_gain_bb"):
    if s is None or s["move"] == "fold":
        return 0.
    q = fraction(weights,s["x"],s["move"])
    return (q / (1.-q) if candidate else q) * s[gain]


def protocol():
    return {"hands":N, "seed":SEED, "block_size":BLOCK,"sequence":"ABBA; A=turn filter; B=raise control",
            "parent_sha256":sha(PARENT),"candidate_sha256":sha(FIT/"candidate.pt"),
            "training_sha256":sha(FIT/"training.json"),"request_interval_seconds":.20,
            "primary":"All-hand paired fold gain on actual settlements; q*(F-X) on B, q/(1-q)*(F-X) on A continuations, zero elsewhere; two-sided block t(9) interval.",
            "secondary":"Raw A minus B and absolute rates; paired score with turn all-in rivers integrated out; same 10 consecutive blocks.",
            "deals":"Fresh server draws; local seeds are policy RNG only. Frozen weights. No early stopping.",
            "split":"Per-arm chronological 60/20/20 for future fitting."}


def evaluate(hands, candidate, base):
    if len(hands)!=N or any((h["hand"], h["policy_seed"], h["policy_variant"]) != (i+1,SEED+i,test_variant(i))
                            for i,h in enumerate(hands)):
        raise ValueError("Unexpected trial length, seeds or arm order")
    groups = {k:[h for h in hands if h["policy_variant"]==k] for k in ("continued","starting")}
    verified = {k:verify_policy(groups[k],p) for k,p in (("continued",candidate),("starting",base))}
    blocks = []
    counts = {k:Counter() for k in groups}
    tmp = TRIAL/"finetuning.partial"
    with tmp.open("w",encoding="utf8") as f:
        for start in range(0,N,BLOCK):
            sums = Counter()
            for h in hands[start:start+BLOCK]:
                arm = h["policy_variant"]
                on_new = arm=="continued"
                row = finetuning_row(h)
                spot = opportunity(h)
                s = label(h,spot)
                gains = [paired_score(s,candidate.weights,on_new,key) for key in ("fold_gain_bb","training_gain_bb")]
                sums[arm] += row["net_bb"]
                sums["paired"] += gains[0]
                sums["integrated"] += gains[1]
                if s:
                    counts[arm][s["move"]] += 1
                row.update(policy_variant=arm,raise_control=spot,turn_fold=s,paired_gain_bb=gains[0],
                           integrated_gain_bb=gains[1])
                f.write(json.dumps(row)+"\n")
            rates = {k:sums[k]*200/BLOCK for k in groups}
            rates.update(difference=rates["continued"]-rates["starting"],paired=sums["paired"]*100/BLOCK,
                         integrated=sums["integrated"]*100/BLOCK)
            blocks.append(rates)
    tmp.replace(TRIAL/"finetuning.jsonl")
    metrics = {k:interval([b[k] for b in blocks]) for k in blocks[0]}
    result = {"hands":N,"metrics":metrics,"opportunities":counts,"verified_decisions":verified,
              "seats":{k:dict(Counter(h["position"] for h in v)) for k,v in groups.items()},
              "sha256":{n:sha(TRIAL/n) for n in ("hands.jsonl","finetuning.jsonl","manifest.json")}}
    tmp = TRIAL/"summary.partial"
    write_json(tmp,result,"w")
    tmp.replace(TRIAL/"summary.json")
    print(json.dumps(result),flush=True)


def live(offline):
    base = reference()
    candidate = load_turn_fold(base,FIT/"candidate.pt",sha(PARENT))
    TRIAL.mkdir(exist_ok=True)
    path = TRIAL/"manifest.json"
    plan = protocol()
    if not offline and not path.exists():
        write_json(path,plan,"x")
    if json.loads(path.read_bytes()) != plan:
        raise ValueError("Trial protocol differs")
    if offline:
        hands = read_hands(TRIAL/"hands.jsonl",N,1,SEED)
    else:
        client = SlumbotClient(plan["request_interval_seconds"])
        try:
            hands = collect(client,candidate,TRIAL,N,1,SEED,starting_policy=base)
        finally:
            client.close()
    evaluate(hands,candidate,base)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("train","live","audit"))
    command = parser.parse_args().command
    torch.set_num_threads(1)
    if command=="train":
        train()
    else:
        live(command=="audit")
