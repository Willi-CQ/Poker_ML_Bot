"""Audit the random pilot and run the prospectively sized, seat-balanced confirmation."""

import argparse
from collections import Counter, defaultdict
import gzip
import http.client
import json
from math import ceil, sqrt
from pathlib import Path
from random import Random
import time

from filelock import FileLock
import numpy as np
from scipy.stats import norm
import torch

from flop_opening_pilot import OpeningPolicy, OUT, PILOT, PILOT_N, PILOT_SEED, SIZE, manifest
from flop_opening_model import Candidates, sample_pair, texture
from audit_overnight_confirmation import interval
from audit_slumbot_pipeline import terminal_payout
from evaluate_slumbot import SlumbotClient, play
from run_overnight_confirmation import OpenedHand, select_arm
from run_river_consistency import records, sha
from run_equity_observer import freeze
from slumbot import BIG_BLIND, POSITIONS, ProtocolError, information_state, parse_action, to_wire_action
from slumbot_equity_forecast import card_ids
from train_river_raise_curriculum import write_csv


MAIN = OUT.parent/"flop-opening-confirmation-6200000"
SEED, BLOCK = 6_200_000, 100
RULE = {
    "assignment": "Randomly permuted A/candidate pairs separately within actual seat and 100-deal block.",
    "primary": "All-dealt net BB/100 policy difference. Marginalize randomized arm over its known action mixture "
               "at the only changed node, using frozen local action values as control variates. Zero elsewhere. "
               "Two-sided t interval over chronological 100-hand block sums. Also display unadjusted actual arm P&L.",
    "planning": "Use the pilot action probabilities to project the mixture second moment of the primary score. "
                "Plan for 80% power to distinguish +5 from zero at two-sided 5%, rounded up to 100 hands, at least 1000.",
    "futility": "At 1000, 4000 and 25/50/75 percent of planned deals (rounded up to 100, minimum 1000) "
                "stop for futility if conditional probability of final adoption assuming current trend <10%. "
                "Interim intervals are descriptive. Success can only be declared at the full planned sample.",
    "adopt": "Final estimate >=5 BB/100 and lower 95% limit >0. Pilot hands excluded. No outcome-driven extensions.",
}


def read(path):
    return json.loads(path.read_bytes())


def analysis_registration(trial):
    return {"selection":sha(OUT/"selection.json"),"analysis_code":sha(Path(__file__)),
            "rule":RULE,"selected":trial.selected,"pilot_manifest":sha(PILOT/"manifest.json")}


class Trial:
    def __init__(self):
        self.selection = read(OUT/"selection.json")
        for name, digest in self.selection["sha256"].items():
            if sha(OUT/(name+".json")) != digest:
                raise ValueError(f"Selection checksum differs for {name}")
        self.selected = self.selection["selected"]
        self.candidates = Candidates(read(OUT/"model.json"))
        groups = defaultdict(list)
        for r in read(OUT/"training.json"):
            q = (np.asarray(r["values"])*r["responses"]).sum(axis=1)
            groups[r["texture"],r["hero"]].append(q)
            groups["all",r["hero"]].append(q)
        self.q = {}
        for key, rows in groups.items():
            prior = np.mean(groups["all",key[1]], axis=0)
            self.q[key] = (np.sum(rows,axis=0) + 24*prior)/(len(rows)+24)

    def deployment(self, mode):
        return OpeningPolicy(lambda info, base, seed:
                             (self.candidates.for_info(mode,info,base["check"]), mode))

    def observation(self, hand, agent, seed, number):
        net = terminal_payout(hand)
        if (hand["hand"], hand["policy_seed"], hand["winnings_chips"], hand["server_frames"][-1]["winnings"]) != (number,seed,net,net):
            raise ValueError("Invalid hand identifier or payout")
        y = net/BIG_BLIND
        hit = None
        agent.begin_episode(seed)
        replay = []
        for d, f, nxt in zip(hand["decisions"],hand["server_frames"][:-1],hand["server_frames"][1:],strict=True):
            if f.get("bot_hole_cards"):
                raise ValueError("Opponent cards exposed")
            state = parse_action(f["action"])
            info = information_state(state,state.actor,f["hole_cards"],f["board"])
            move = agent(info,decision_records=replay)
            logged = replay[-1]
            wire = to_wire_action(state,move,logged.get("raise_to_chips"))
            if (wire != d["wire_action"] or not nxt["action"].startswith(f["action"]+wire)
                    or any(d.get(k) != v for k,v in logged.items())
                    or ("flop_opening" in d) != ("flop_opening" in logged)):
                raise ValueError(f"Replay differs at hand {number}, action {d['step']}")
            if "flop_opening" not in d:
                continue
            a = d["flop_opening"]
            if f["action"] != "b200c/" or hit is not None or info.position != "big_blind":
                raise ValueError("Unexpected target")
            hero, flop = map(card_ids,(f["hole_cards"],f["board"]))
            bucket = self.candidates.features.bucket(0,hero,flop)
            q = self.q.get((texture(flop),bucket), self.q["all",bucket])
            base = np.array([a["base_check"],1-a["base_check"],0.])
            challenger = self.candidates.probabilities(self.selected,0,hero,flop,a["base_check"])
            action = a["action"]
            mix = (base+challenger)/2
            diff = challenger-base
            score = float(diff@q)
            if mix[action] > 0:
                score += diff[action]/mix[action]*(y-q[action])
            reply = hand["action_history"][len(state.history)+1]
            hit = {"action":action,"size":SIZE[action],"reply":reply["action_kind"],
                   "mix":float(mix[action]),"behavior":a["probabilities"][action],"score":float(score),
                   "bucket":bucket,"texture":texture(flop),"reply_bet_to":reply["bet_to"]}
        return {"hand":number,"seat":hand["position"],"net_bb":y,"decisions":len(hand["decisions"]),"hit":hit}


def plan(trial):
    if read(PILOT/"manifest.json") != manifest():
        raise ValueError("Pilot registration differs")
    if read(OUT/"analysis-design.json") != analysis_registration(trial):
        raise ValueError("Pilot analysis or local selection changed")
    agent = OpeningPolicy()
    from train_flop_opening import FIRST, OPEN, Table
    table = Table()
    hands = []
    predictions = defaultdict(Counter)
    for i,h in enumerate(records(PILOT),1):
        row = trial.observation(h,agent,PILOT_SEED+i-1,i)
        hands.append(row)
        if not row["hit"]:
            continue
        a = row["hit"]["action"]
        hero, flop = card_ids(h["hole_cards"]), card_ids(h["board"][:3])
        rng = Random(f"flop-reply-prediction/{i}")
        state = parse_action(FIRST+OPEN[a])
        for _ in range(96):
            opp = sample_pair(rng,trial.candidates.features.ranges[1],set(hero+flop))
            replies = table.opponent(state,opp,flop,"historical")
            for wire,p in replies.items():
                kind = {"f":"fold","c":"call","k":"check"}.get(wire, "bet" if a==0 else "raise")
                predictions[str(SIZE[a])][kind] += p/96
    if len(hands) != PILOT_N:
        raise ValueError(f"Pilot has {len(hands)}/{PILOT_N} hands")
    hits = [h["hit"] for h in hands if h["hit"]]
    if len({r["action"] for r in hits}) != 3:
        raise ValueError("Pilot is missing one of its assigned actions")
    # Under pilot sampling, reweight each observed score to the actual main-trial mixture.
    second = sum(r["mix"]/r["behavior"]*r["score"]**2 for r in hits)/PILOT_N
    sd = 100*sqrt(second)
    n = max(1000, BLOCK*ceil(((norm.ppf(.975)+norm.ppf(.8))*sd/5)**2/BLOCK))
    looks = sorted({v for v in [1000,4000,*(100*ceil(n*f/100) for f in (.25,.50,.75))]
                    if 1000 <= v < n})
    cells = {str(size):dict(Counter(r["reply"] for r in hits if r["size"] == size)) for size in SIZE}
    report = {"pilot_hands":len(hands),"decisions":sum(h["decisions"] for h in hands),"cases":len(hits),
              "response_counts":cells,"predicted_response_counts":dict(predictions),
              "pilot_net_bb":sum(h["net_bb"] for h in hands),"sd_per_deal_bb100":sd,
              "main_hands":n,"looks":looks,"selected":trial.selected,"protocol":RULE,
              "ledger":sha(PILOT/"hands-00001.jsonl.gz"),"selection":sha(OUT/"selection.json"),
              "runner":sha(Path(__file__)),"seed":SEED}
    cases = [{"hand":h["hand"],"seat":h["seat"],"net_bb":h["net_bb"],**h["hit"]} for h in hands if h["hit"]]
    write_csv(PILOT/"cases.csv",cases)
    freeze(PILOT/"report.json",report)
    MAIN.mkdir(exist_ok=True)
    freeze(MAIN/"manifest.json", report)
    print(json.dumps(report,indent=2),flush=True)
    return report


def summarize(rows, variant, registration):
    n = len(rows)
    scores = np.array([r["hit"]["score"] if r["hit"] else 0. for r in rows]).reshape(-1,BLOCK)
    paired = interval(scores.sum(axis=1))
    direct, absolute = [], {v:[] for v in ("A",variant)}
    for i in range(0,n,BLOCK):
        block = rows[i:i+BLOCK]
        arm_rates = {}
        for v in absolute:
            vals = [np.mean([r["net_bb"] for r in block if r["arm"] == v and r["seat"] == s]) for s in POSITIONS]
            arm_rates[v] = float(100*np.mean(vals))
            absolute[v].append(arm_rates[v])
        direct.append(arm_rates[variant]-arm_rates["A"])
    N = registration["main_hands"]
    sd = registration["sd_per_deal_bb100"]
    # Conditional on the current accrued score, assume its current mean for future hands.
    threshold = max(5.,norm.ppf(.975)*sd/sqrt(N))
    cp = float(norm.cdf((paired["mean"]-threshold)*N/(sd*sqrt(N-n)))) if n < N and sd else None
    return {"hands":n,"planned":N,"selected":variant,"primary":paired,"direct":interval(direct),
            "observed":{v:interval(x) for v,x in absolute.items()},"net_bb":{v:sum(r["net_bb"] for r in rows if r["arm"]==v) for v in absolute},
            "assignment":dict(Counter(r["arm"] for r in rows)),"target_count":sum(bool(r["hit"]) for r in rows),
            "actions":{v:dict(Counter(r["hit"]["size"] for r in rows if r["arm"]==v and r["hit"])) for v in absolute},
            "conditional_power":cp,"futility":n in registration["looks"] and cp is not None and cp<.1,
            "adopt":n==N and paired["mean"]>=5 and paired["ci"][0]>0}


@torch.inference_mode()
def main_trial(trial, registration, live):
    if registration != read(PILOT/"report.json") or registration["runner"] != sha(Path(__file__)) or registration["selection"] != sha(OUT/"selection.json"):
        raise ValueError("Changed main registration")
    names = ["A",trial.selected]
    agents = {v:trial.deployment(v) for v in names}
    counts = Counter()
    rows = []
    def arm(seat,number):
        key = ((number-1)//BLOCK,seat)
        return select_arm(names,*key,counts[key])
    def audit_hand(h):
        number = len(rows)+1
        key = ((number-1)//BLOCK,h["position"])
        expected = arm(h["position"],number)
        if h["arm"] != expected:
            raise ValueError("Invalid arm assignment")
        rows.append({**trial.observation(h,agents[expected],SEED+number-1,number),"arm":expected})
        counts[key] += 1
        if number not in [*registration["looks"],registration["main_hands"]]:
            return False
        summary = summarize(rows,trial.selected,registration)
        freeze(MAIN/f"look-{number}.json",json.loads(json.dumps(summary)))
        if summary["futility"] or number == registration["main_hands"]:
            freeze(MAIN/"report.json",json.loads(json.dumps(summary)))
            write_csv(MAIN/"hands.csv",[{"hand":r["hand"],"seat":r["seat"],"arm":r["arm"],"net_bb":r["net_bb"],
                      "target":int(bool(r["hit"])),"score":r["hit"]["score"] if r["hit"] else 0.} for r in rows])
            return True
        return False
    ended = False
    for h in records(MAIN):
        if ended:
            raise ValueError("Ledger continues past its stopping rule")
        ended = audit_hand(h)
    if ended:
        print(json.dumps(read(MAIN/"report.json")),flush=True)
        return
    if not live:
        raise ValueError(f"Confirmation incomplete: {len(rows)} deals")
    client = SlumbotClient(.20)
    failures = 0
    try:
        while len(rows) < registration["main_hands"]:
            number = len(rows)+1
            try:
                first = client.request("new_hand")
                selected = arm(POSITIONS[first["client_pos"]],number)
                h = play(OpenedHand(client,first),agents[selected],number,SEED+number-1)
            except (OSError,http.client.HTTPException,ProtocolError) as err:
                client.close()
                failures += 1
                if failures >= 5 or (isinstance(err,ProtocolError) and not any(s in str(err) for s in ("429","500","502","503","504"))):
                    raise
                time.sleep(min(30,2**failures))
                client = SlumbotClient(.20)
                continue
            failures = 0
            h["arm"] = selected
            if terminal_payout(h) != h["winnings_chips"]:
                raise ValueError("Live chip mismatch")
            with gzip.open(MAIN/"hands-00001.jsonl.gz","at",compresslevel=3,encoding="utf8") as out:
                out.write(json.dumps(h,separators=(",",":"),allow_nan=False)+"\n")
            if number % 100 == 0:
                print(f"Settled {number}/{registration['main_hands']}",flush=True)
            if audit_hand(h):
                print(json.dumps(read(MAIN/"report.json")),flush=True)
                break
    finally:
        client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("register","plan","live","audit"))
    stage = parser.parse_args().stage
    torch.set_num_threads(1)
    with torch.inference_mode():
        trial = Trial()
        MAIN.mkdir(exist_ok=True)
        with FileLock(str(MAIN/"workflow.lock"), timeout=0):
            if stage == "register":
                freeze(OUT/"analysis-design.json",analysis_registration(trial))
            elif stage == "plan":
                plan(trial)
            else:
                main_trial(trial, read(MAIN/"manifest.json"), stage == "live")
