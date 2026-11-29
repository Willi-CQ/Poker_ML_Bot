"""Randomize legal first river raises and replay the sealed mixed curriculum on fresh deals."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random

import numpy as np
from phevaluator import evaluate_cards
import torch

from river_raise_curriculum import eligible, feature_matrix, fraction, line_context, load_candidate, public_cards_features
from agent import record_decision
from audit_slumbot_pipeline import terminal_payout
from run_river_consistency import collect_fixed, records, sha
from slumbot import BIG_BLIND, information_state, parse_action, to_wire_action
from slumbot_call_fold import public_cards
from slumbot_equity_forecast import card_ids
from slumbot_turn_archive import write_atomic
from train_river_raise_curriculum import OUT, category, interval, write_csv
from turn_continuation_policy import native


N, SEED = 2000, 5600000
TRIAL = OUT.parent/"river-raise-pilot-5600000"


def allocation(state, replacement):
    minimum, maximum = state.raise_bounds()
    price = max(state.bets)-state.bets[state.actor]
    half = max(minimum, min(maximum, max(state.bets)+(state.pot+price+1)//2))
    flat = replacement/3
    half_mass = 1/3 if half!=minimum else 0.
    return minimum, half, {"flat":flat, "min":1-flat-half_mass, "half":half_mass}


class Pilot:
    def __init__(self):
        self.candidate = load_candidate(OUT/"candidate.json")
        self.parent = self.candidate.parent
        self.all_in_head = self.parent.all_in_head

    def begin_episode(self, seed):
        self.parent.begin_episode(seed)
        self.assignment = random.Random(f"river-raise-pilot:{seed}")

    def __call__(self, info, decision_records=None):
        source = []
        proposed = self.parent(info, decision_records=source)
        probabilities = source[0]["action_probabilities"].copy()
        chosen, trigger, target = proposed, None, None
        if info.street=="river" and "raise" in info.legal_actions:
            state = native(info)
            if eligible(state):
                f = self.candidate.replacement(state, *public_cards(info))
                minimum, half, arm = allocation(state, f)
                moved = probabilities["raise"]*arm["flat"]
                probabilities["call"] += moved
                probabilities["raise"] -= moved
                if proposed=="raise":
                    u = self.assignment.random()
                    branch = "flat" if u < arm["flat"] else "min" if u < 1-arm["half"] else "half"
                    chosen = "call" if branch=="flat" else "raise"
                    target = {"min":minimum, "half":half, "flat":None}[branch]
                    trigger = {"fraction":f, "minimum":minimum, "halfpot":half, "conditional":arm, "branch":branch}
        record_decision(info, chosen, decision_records, probabilities)
        if decision_records is not None:
            row = decision_records[-1]
            if "overnight_repair" in source[0]:
                row["overnight_repair"] = source[0]["overnight_repair"]
            if trigger is not None:
                row["first_river_raise"] = trigger
            if target is not None:
                row["raise_to_chips"] = target
        return chosen


def manifest():
    here = Path(__file__).parent
    return {"hands":N, "seed":SEED, "block_size":100, "design":sha(OUT/"design.json"),
            "model":sha(OUT/"candidate.json"), "source_report":sha(OUT/"report.json"),
            "code":{p:sha(here/p) for p in ("run_river_raise_pilot.py","river_raise_curriculum.py",
                     "evaluate_slumbot.py","run_river_consistency.py","../src/slumbot.py")},
            "primary":"Per-deal mixed minus parent. On a sampled minimum branch use its exact flat-minus-played "
                      "payoff multiplied by the learned replacement rate and inverse assignment probability. "
                      "Secondary: mixed minus real-only, half-pot minus minimum. Two-sided 95% t intervals on 20 blocks."}


def effects(branch, arm, f, real, flat, played):
    min_delta = (flat-played)/arm["min"] if branch=="min" else 0.
    half_delta = (played-flat)/arm["half"] if branch=="half" else 0.
    return {"mixed_vs_parent":f*min_delta, "real_vs_parent":real*min_delta,
            "mixed_vs_real":(f-real)*min_delta, "half_vs_min":half_delta+min_delta if arm["half"] else 0.}


@torch.inference_mode()
def audit():
    if json.loads((TRIAL/"manifest.json").read_bytes())!=manifest():
        raise ValueError("Frozen prospective provenance differs")
    models = json.loads((OUT/"report.json").read_bytes())["models"]
    policy = Pilot()
    cases, hands = [], []
    for i,h in enumerate(records(TRIAL),1):
        net = terminal_payout(h)
        if (h["hand"],h["policy_seed"],h["winnings_chips"],h["server_frames"][-1]["winnings"])!=(i,SEED+i-1,net,net):
            raise ValueError("Deal, seed or settlement differs")
        policy.begin_episode(h["policy_seed"])
        replay = []
        hits = 0
        for d,frame,nxt in zip(h["decisions"],h["server_frames"][:-1],h["server_frames"][1:],strict=True):
            state = parse_action(frame["action"])
            if frame.get("bot_hole_cards"):
                raise ValueError("Early opponent reveal")
            info = information_state(state,state.actor,frame["hole_cards"],frame["board"])
            move = policy(info,decision_records=replay)
            row = replay[-1]
            wire = to_wire_action(state,move,row.get("raise_to_chips"))
            if (any(row.get(k)!=d.get(k) for k in set(row)|{"first_river_raise","raise_to_chips"}) or
                    wire!=d["wire_action"] or not nxt["action"].startswith(frame["action"]+wire)):
                raise ValueError(f"Replay mismatch at {i}/{d['step']}")
            if "first_river_raise" not in row:
                continue
            hits += 1
            a = row["first_river_raise"]
            hero, board, opp = map(card_ids,(frame["hole_cards"],frame["board"],h["server_frames"][-1]["bot_hole_cards"]))
            context = {**line_context(state),**public_cards_features(hero,board)}
            x = feature_matrix({k:[v] for k,v in context.items()})
            mixed, real = (float(fraction(x,models[k])[0]) for k in ("mixed","real"))
            min_size, half_size, arm = allocation(state,mixed)
            if (mixed,arm,min_size,half_size)!=(a["fraction"],a["conditional"],a["minimum"],a["halfpot"]):
                raise ValueError("Conditional allocation mismatch")
            hr,vr = context["hero_rank"],evaluate_cards(*board,*opp)
            share = float(hr<vr)+.5*(hr==vr)
            flat = share*(context["pot"]+context["price"])-context["price"]
            played = (net+state.spent[state.actor])/BIG_BLIND
            branch = a["branch"]
            if arm[branch]<=0 or (branch=="flat" and played!=flat):
                raise ValueError("Unsettled closing call or invalid assignment")
            cases.append({"hand":i,"step":d["step"],"history":frame["action"],"hole":" ".join(frame["hole_cards"]),
                          "board":" ".join(frame["board"]),"opponent":" ".join(h["server_frames"][-1]["bot_hole_cards"]),
                          **context,"category":category(context),"branch":branch,"min_chips":min_size,"half_chips":half_size,
                          **{"p_"+k:v for k,v in arm.items()},"mixed_fraction":mixed,"real_fraction":real,
                          "flat":flat,"played":played,**effects(branch,arm,mixed,real,flat,played)})
        if hits>1:
            raise ValueError("Multiple interventions on a single deal")
        hands.append({"hand":i,"seed":h["policy_seed"],"net_bb":net/BIG_BLIND,"seat":h["position"],
                      "decisions":len(replay),"trigger":hits})
    if len(hands)!=N or not cases:
        raise ValueError(f"Expected {N} settled deals, found {len(hands)}")
    report = {"hands":N,"decisions":sum(r["decisions"] for r in hands),"proposals":len(cases),
              "branch_counts":dict(Counter(r["branch"] for r in cases)),
              "distinct_sizes":sum(r["half_chips"]!=r["min_chips"] for r in cases),
              "absolute_exploration":interval(np.array([r["net_bb"] for r in hands]).reshape(-1,100).sum(axis=1))}
    for name in ("mixed_vs_parent","real_vs_parent","mixed_vs_real","half_vs_min"):
        blocks = np.bincount([(r["hand"]-1)//100 for r in cases],weights=[r[name] for r in cases],minlength=N//100)
        report[name] = interval(blocks)
    for name,rows in (("cases",cases),("hands",hands)):
        write_csv(TRIAL/(name+".csv"),rows)
    report["sha256"] = {p.name:sha(p) for p in TRIAL.iterdir() if p.suffix in (".csv",".gz",".jsonl") or p.name=="manifest.json"}
    write_atomic(TRIAL/"report.json",report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation",choices=("live","audit"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.operation=="live":
        collect_fixed(TRIAL,1,N,N,SEED,manifest(),Pilot)
    audit()
