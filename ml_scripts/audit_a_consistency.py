"""Replay the registered 10,000-deal trial of reference A and export auditable estimates."""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from audit_overnight_confirmation import interval
from audit_slumbot_pipeline import terminal_payout
from flop_opening_model import FlopFeatures
from overnight_diagnostics import closing_alternatives
from run_a_consistency import BLOCK, N, OUT, PROBES, SEED, manifest, policy
from run_river_consistency import records, sha
from slumbot import BIG_BLIND, POSITIONS, information_state, parse_action, to_wire_action
from slumbot_equity_forecast import card_ids
from slumbot_error_report import first_large_pot, risk_band
from slumbot_turn_archive import write_atomic


CASE_FIELDS = ("hand","probe","step","history","move","net_bb","gain_bb","played_above_fold_bb",
               "alternative_above_fold_bb","invested_bb","price_bb","pot_bb","reply","p_check","p_bet")


def features():
    return FlopFeatures(json.loads((OUT.parent/"flop-opening-6000000/model.json").read_bytes())["ranges"])


def flop_shift(move, probabilities, net):
    check, bet = probabilities["check"], probabilities["bet"]
    if move not in ("check","bet") or not np.isclose(check+bet,1,rtol=0,atol=1e-6) or min(check,bet)<=0:
        raise ValueError("Flop policy lacks two-action support")
    return -.5*net if move=="check" else .5*check/bet*net


def fold_rule(street, move, price, invested):
    if street=="turn" and move=="raise" and price>0 and invested+price>=20:
        return "turn_fold_raise"
    if street=="river" and move=="call" and price>=50:
        return "river_fold_call"
    return None


def audit_hand(h, deployed, flop):
    number, frames = h["hand"], h["server_frames"]
    chips = terminal_payout(h)
    seat = POSITIONS.index(h["position"])
    end = parse_action(frames[-1]["action"])
    opponent = frames[-1]["bot_hole_cards"]
    cards = h["hole_cards"] + h["board"] + opponent
    if (len(opponent)!=2 or len(cards)!=len(set(cards)) or chips!=h["winnings_chips"]
            or frames[-1]["winnings"]!=chips or frames[-1]["board"]!=h["board"]):
        raise ValueError(f"Settlement differs at hand {number}")
    net = chips/BIG_BLIND
    cases = {}
    for alt in closing_alternatives(h,net):
        name = {"flat_instead_of_first_sampled_raise":"river_flat","check_behind_instead_of_bet":"river_checkback"}[alt["branch"]]
        if name in cases:
            raise ValueError("Repeated closing alternative")
        cases[name] = dict(step=alt["step"], history=alt["history"], move="raise" if name=="river_flat" else "bet",
                           gain_bb=alt["alternative_gain_bb"], played_above_fold_bb=alt["played_above_fold_bb"],
                           alternative_above_fold_bb=alt["alternative_above_fold_bb"],price_bb=alt["price"],
                           pot_bb=alt["pot"],reply=alt["reply"])

    deployed.begin_episode(h["policy_seed"])
    replay = []
    for d,frame,nxt in zip(h["decisions"],frames[:-1],frames[1:],strict=True):
        state = parse_action(frame["action"])
        if (state.actor!=seat or frame.get("client_pos",seat)!=seat or frame.get("bot_hole_cards")
                or frame["hole_cards"]!=h["hole_cards"] or frame["board"]!=h["board"][:len(frame["board"])]):
            raise ValueError(f"Inconsistent public frame at hand {number}")
        info = information_state(state,seat,frame["hole_cards"],frame["board"])
        move = deployed(info,decision_records=replay)
        r = replay[-1]
        wire = to_wire_action(state,move,r.get("raise_to_chips"))
        if any(d.get(k)!=v for k,v in r.items()) or wire!=d["wire_action"] or not nxt["action"].startswith(frame["action"]+wire):
            raise ValueError(f"Decision replay differs at {number}/{d['step']}")
        price = (max(state.bets)-state.bets[seat])/BIG_BLIND
        sunk = state.spent[seat]/BIG_BLIND
        name = fold_rule(info.street,move,price,sunk)
        base = dict(step=d["step"],history=frame["action"],move=move,invested_bb=sunk,price_bb=price,pot_bb=state.pot/BIG_BLIND)
        if name and name not in cases:
            cases[name] = dict(base,gain_bb=-sunk-net)
        if seat==0 and frame["action"]=="b200c/":
            probs = d["action_probabilities"]
            if .1<=probs["check"]<=.9 and flop.bucket(seat,card_ids(frame["hole_cards"]),card_ids(frame["board"]))==4:
                if move=="bet" and wire!="b100":
                    raise ValueError("Strong-flop bet has unexpected size")
                cases["flop_value_bet"] = dict(base,p_check=probs["check"],p_bet=probs["bet"],
                                                gain_bb=flop_shift(move,probs,net))
    matched = 2*min(end.spent)/BIG_BLIND
    crossing = first_large_pot(h["action_history"],h["position"])
    if (crossing=="under_40bb")!=(matched<40):
        raise ValueError("Investment threshold and final matched pot disagree")
    row = dict(hand=number,seed=h["policy_seed"],seat=h["position"],decisions=len(replay),net_bb=net,
               pot_bb=matched,pot_band=risk_band(matched),last_street=end.history[-1]["street"],crossing=crossing)
    return row,[dict(hand=number,probe=k,net_bb=net,**v) for k,v in cases.items()]


def breakdown(rows, field):
    groups = defaultdict(list)
    for row in rows:
        groups[row[field]].append(row["net_bb"])
    return {label:{"hands":len(v),"net_bb":sum(v),"bb100_within":100*sum(v)/len(v),
                   "bb100_contribution":100*sum(v)/len(rows),"gross_won_bb":sum(max(y,0) for y in v),
                   "gross_lost_bb":-sum(min(y,0) for y in v)} for label,v in sorted(groups.items())}


def drawdown(values):
    equity = np.r_[0.,np.cumsum(values)]
    gap = np.maximum.accumulate(equity)-equity
    trough = int(np.argmax(gap))
    peak = int(np.argmax(equity[:trough+1]))
    return {"bb":float(gap[trough]),"from_hand":peak,"to_hand":trough}


def summarize(hands,cases):
    y = np.array([row["net_bb"] for row in hands])
    blocks = y.reshape(-1,BLOCK).sum(axis=1)
    k = len(y)
    estimates = {}
    for name in PROBES:
        sample = [case for case in cases if case["probe"]==name]
        index = [case["hand"]-1 for case in sample]
        if len(set(index))!=len(index):
            raise ValueError("A policy probe was applied twice on one deal")
        gains = np.zeros(k)
        gains[index] = [case["gain_bb"] for case in sample]
        affected = gains[index]
        estimates[name] = dict(interval(gains.reshape(-1,BLOCK).sum(axis=1),.99),eligible=len(index),
                               positive_cases=int(sum(affected>0)),negative_cases=int(sum(affected<0)),
                               zero_cases=int(sum(affected==0)),positive_sum_bb=float(affected[affected>0].sum()),
                               negative_sum_bb=float(affected[affected<0].sum()))
    return {"hands":k,"decisions":sum(r["decisions"] for r in hands),"net_bb":float(y.sum()),"rate":interval(blocks),
            "wins":int(sum(y>0)),"losses":int(sum(y<0)),"ties":int(sum(y==0)),"positive_blocks":int(sum(blocks>0)),
            "breakeven_blocks":int(sum(blocks==0)),"blocks_100":blocks.tolist(),"thousands":(y.reshape(-1,1000).sum(axis=1)/10).tolist(),
            "halves":[float(100*v.mean()) for v in np.array_split(y,2)],"max_drawdown":drawdown(y),
            "breakdown":{field:breakdown(hands,field) for field in ("seat","last_street","pot_band","crossing")},
            "probes":estimates,"overlap":dict(sorted(Counter(Counter(c["hand"] for c in cases).values()).items()))}


def write_table(path,fields,rows):
    with path.open("w",encoding="utf8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=fields,lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def audit():
    if json.loads((OUT/"manifest.json").read_bytes()) != manifest():
        raise ValueError("Frozen protocol differs")
    deployed, flop = policy(), features()
    hands, cases = [], []
    for number,h in enumerate(records(OUT),1):
        if (h["hand"],h["policy_seed"])!=(number,SEED+number-1) or number>N:
            raise ValueError("Nonconsecutive ledger")
        row, opportunities = audit_hand(h,deployed,flop)
        hands.append(row)
        cases.extend(opportunities)
    if len(hands)!=N:
        raise ValueError(f"Expected {N} settled hands, found {len(hands)}")
    report = summarize(hands,cases)
    report["ledger_sha256"] = {p.name:sha(p) for p in sorted(OUT.glob("hands-*.jsonl.gz"))}
    write_table(OUT/"hands.csv",hands[0].keys(),hands)
    write_table(OUT/"cases.csv",CASE_FIELDS,cases)
    report["exports_sha256"] = {name:sha(OUT/name) for name in ("hands.csv","cases.csv","manifest.json")}
    write_atomic(OUT/"report.json",report)
    data = Path(__file__).resolve().parents[1]/"paper/data"
    for name in ("hands.csv","cases.csv","report.json","manifest.json"):
        shutil.copyfile(OUT/name,data/("a_consistency_"+name))
    print(json.dumps({k:report[k] for k in ("hands","decisions","net_bb","rate","probes")},indent=2))


if __name__=="__main__":
    torch.set_num_threads(1)
    audit()
