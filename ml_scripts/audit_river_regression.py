"""Replay the direct deployment, score the registered comparisons and export the evidence."""

import csv
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.stats import t
import torch

from run_river_regression import BLOCK, N, OUT, PRIOR, SEED, TRIAL, candidate, registration
from train_river_frequency import digest, first_raise, read_rows
from river_raise_curriculum import eligible, feature_matrix, fraction, line_context, public_cards_features
from audit_slumbot_pipeline import terminal_payout
from decisions import ACTIONS
from run_river_consistency import records
from slumbot import BIG_BLIND, POSITIONS, information_state, parse_action, to_wire_action
from slumbot_equity_forecast import card_ids
from slumbot_turn_archive import write_atomic
from train_river_raise_curriculum import write_csv


COMPARATORS = ("previous","raw","minimum")
PUBLIC = ("price","pot","opp_raise","button","aggression","equity","flush","paired")
FIELDS = ("hand","step","history","hole","board","move",*PUBLIC,"parent_raise","candidate_raise","weighted",
          "previous","raw","flat","played","gain","reply")


def effects(rows, n, direct):
    """Per-100-deal block effects from retained proposals, with known inclusion probabilities."""
    blocks = {k:np.zeros(n//BLOCK) for k in COMPARATORS}
    seen = set()
    for r in rows:
        if direct and r["move"]!="raise":
            continue
        hand = int(r["hand"])
        if hand in seen or not 1<=hand<=n:
            raise ValueError("First raise must be unique within a hand")
        seen.add(hand)
        w = float(r["weighted"])
        if not 0<=w<=.8:
            raise ValueError("Invalid propensity")
        gain = float(r["gain"])/(1-w if direct else 1)
        for key in COMPARATORS:
            other = 0. if key=="minimum" else float(r[key])
            blocks[key][(hand-1)//BLOCK] += (w-other)*gain
    return blocks


def estimate(groups, confidence):
    """Stratified mean and Welch interval, including the one-sample t case."""
    sizes = np.array([len(g) for g in groups])
    if np.min(sizes)<2:
        raise ValueError("At least two blocks per run are required")
    shares = sizes/sizes.sum()
    mean = float(sum(w*np.mean(g) for w,g in zip(shares,groups)))
    terms = np.array([w*w*np.var(g,ddof=1)/len(g) for w,g in zip(shares,groups)])
    variance = terms.sum()
    df = float(variance**2/np.sum(terms**2/(sizes-1))) if variance else int(sizes.sum()-1)
    radius = float(t.ppf((1+confidence)/2,df)*np.sqrt(variance))
    return {"mean":mean,"ci":[mean-radius,mean+radius],"confidence":confidence,"df":df}


@torch.inference_mode()
def audit():
    spec = registration()
    if json.loads((TRIAL/"manifest.json").read_bytes())!=spec:
        raise ValueError("Registration differs from the live run")
    head = candidate()
    controls = json.loads((OUT/"controls.json").read_bytes())
    cash,rows = [],[]
    maximum_error = 0.
    for i,h in enumerate(records(TRIAL),1):
        net = terminal_payout(h)
        if (h["hand"],h["policy_seed"],h["winnings_chips"],h["server_frames"][-1]["winnings"])!=(i,SEED+i-1,net,net):
            raise ValueError("Deal, seed or settlement mismatch")
        final = h["server_frames"][-1]
        cards = h["hole_cards"]+final["bot_hole_cards"]+h["board"]
        if len(final["bot_hole_cards"])!=2 or len(cards)!=len(set(cards)):
            raise ValueError("Inconsistent terminal cards")
        base = first_raise(h,net)
        head.begin_episode(h["policy_seed"])
        replay = []
        reached = 0
        for d,frame,nxt in zip(h["decisions"],h["server_frames"][:-1],h["server_frames"][1:],strict=True):
            state = parse_action(frame["action"])
            if state.actor!=frame["client_pos"] or state.actor!=POSITIONS.index(h["position"]) or frame.get("bot_hole_cards"):
                raise ValueError("Invalid public observation")
            info = information_state(state,state.actor,frame["hole_cards"],frame["board"])
            action = head(info,decision_records=replay)
            wire = to_wire_action(state,action)
            if (any(d[k]!=v for k,v in replay[-1].items()) or wire!=d["wire_action"] or
                    not nxt["action"].startswith(frame["action"]+wire) or state.pot!=d["pot_chips"]):
                raise ValueError(f"Action replay failed on {i}/{d['step']}")
            p = head.parent.action_logits(info).softmax(0).numpy().astype(float)
            expected = dict(zip(ACTIONS,p))
            if eligible(state):
                reached += 1
                public = {**line_context(state),**public_cards_features(card_ids(frame["hole_cards"]),card_ids(frame["board"]))}
                x = feature_matrix({k:[v] for k,v in public.items()})
                f = {k:float(fraction(x,controls[k])[0]) for k in ("weighted","previous","raw")}
                shifted = expected["raise"]*f["weighted"]
                expected["call"] += shifted
                expected["raise"] -= shifted
                row = {"hand":i,"step":d["step"],"history":frame["action"],"hole":" ".join(frame["hole_cards"]),
                       "board":" ".join(frame["board"]),"move":action,**{k:public[k] for k in PUBLIC},**f,
                       "parent_raise":float(p[ACTIONS.index("raise")]),"candidate_raise":d["action_probabilities"]["raise"],
                       "flat":None,"played":None,"gain":None,"reply":""}
                if action=="raise":
                    if base is None or base["step"]!=d["step"]:
                        raise ValueError("Missing minimum-raise continuation")
                    row.update({k:base[k] for k in ("flat","played","gain","reply")})
                rows.append(row)
            err = max(abs(expected[a]-d["action_probabilities"][a]) for a in ACTIONS)
            if err>1e-6:
                raise ValueError(f"Unregistered change in action probabilities on hand {i}")
            maximum_error = max(maximum_error,err)
        if reached>1:
            raise ValueError("Multiple first-raise opportunities on one river")
        cash.append({"hand":i,"seed":h["policy_seed"],"seat":h["position"],"decisions":len(replay),
                     "eligible":reached,"net_bb":net/BIG_BLIND})
    if len(cash)!=N:
        raise ValueError(f"Expected {N} settled deals, found {len(cash)}")
    fresh = effects(rows,N,True)
    previous_report = json.loads((PRIOR/"report.json").read_bytes())
    if digest(PRIOR/"cases.csv")!=previous_report["sha256"]["cases.csv"]:
        raise ValueError("Previous prospective case table differs")
    old_rows = [{**r,**{k:r[k+"_fraction"] for k in ("weighted","previous","raw")}} for r in read_rows(PRIOR/"cases.csv")]
    old = effects(old_rows,previous_report["hands"],False)
    sums = np.array([h["net_bb"] for h in cash]).reshape(-1,BLOCK).sum(axis=1)
    report = {"hands":N,"decisions":sum(h["decisions"] for h in cash),"net_bb":float(sums.sum()),
              "wins":sum(h["net_bb"]>0 for h in cash),"losses":sum(h["net_bb"]<0 for h in cash),
              "ties":sum(h["net_bb"]==0 for h in cash),
              "observed_bb100":estimate([sums],.95),"eligible":len(rows),"actual_first_raises":sum(r["move"]=="raise" for r in rows),
              "expensive_eligible":sum(r["price"]>=50 for r in rows),
              "expensive_raises":sum(r["price"]>=50 and r["move"]=="raise" for r in rows),
              "max_action_probability_error":maximum_error,
              "expected_raise_mass_shifted":sum(r["parent_raise"]*r["weighted"] for r in rows),
              "fresh":{},"pooled":{}}
    for key in COMPARATORS:
        coverage = .95 if key=="minimum" else .975
        original = previous_report["contrasts"]["weighted_vs_"+key]
        prior = estimate([old[key]],.95)
        np.testing.assert_allclose([prior["mean"],*prior["ci"]],[original["mean"],*original["ci"]],atol=1e-8)
        report["fresh"][key] = estimate([fresh[key]],coverage)
        report["pooled"][key] = estimate([old[key],fresh[key]],coverage)
    write_csv(TRIAL/"hands.csv",cash)
    with (TRIAL/"opportunities.csv").open("w",newline="",encoding="utf8") as stream:
        writer = csv.DictWriter(stream,fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    report["sha256"] = {p.name:digest(p) for p in TRIAL.iterdir() if p.suffix in (".csv",".gz",".jsonl") or p.name=="manifest.json"}
    write_atomic(TRIAL/"report.json",report)
    paper = OUT.parents[1]/"paper"/"data"
    for name in ("hands.csv","opportunities.csv","report.json","manifest.json"):
        shutil.copyfile(TRIAL/name,paper/("regression1000_"+name))
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    audit()
