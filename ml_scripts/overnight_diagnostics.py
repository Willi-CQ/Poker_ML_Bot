"""Diagnose the discovery deals and export full-information labels for closing river calls."""

from collections import Counter, defaultdict
from itertools import islice
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

from run_river_consistency import HEAD, MODEL, PARENT, SEED, TRIAL, load_river_policy, records, reference, sha
from audit_equity_observer import csv_table, revealed_target
from audit_slumbot_pipeline import terminal_payout
from overnight_policy import OUTCOMES, public_row
from slumbot import BIG_BLIND, STARTING_STACK, parse_action
from slumbot_equity_forecast import card_ids, result
from slumbot_turn_archive import write_atomic


FIT = TRIAL.parent/"overnight-repair-5200000"
DIAG = FIT/"diagnostics"


def base():
    return load_river_policy(reference(), HEAD, sha(PARENT), MODEL)


def read_split(first, last):
    count = 0
    for i, hand in enumerate(islice(records(TRIAL), first-1, last), first):
        if (hand["hand"], hand["policy_seed"]) != (i, SEED+i-1):
            raise ValueError(f"Unexpected source hand {i}")
        count += 1
        yield hand
    if count != last-first+1:
        raise ValueError(f"Only {count} hands available in requested split {first}-{last}")


def labelled_row(hand, d, frame, parent, pc, pf):
    state = parse_action(frame["action"])
    row = public_row(state, frame["hole_cards"], frame["board"], parent, pc, pf)
    final = hand["server_frames"][-1]
    hero, board, other = map(card_ids, (frame["hole_cards"], frame["board"], final["bot_hole_cards"]))
    if frame.get("bot_hole_cards") or len(set(hero+board+other)) != 9 or final["board"] != frame["board"]:
        raise ValueError("Invalid target reveal")
    y = result(hero, other, board)
    gain = (1-y/2)*(row["pot"]+row["price"])-row["price"]
    if d["action_kind"] == "call" and abs(gain-(hand["winnings_chips"]+state.spent[state.actor])/BIG_BLIND)>1e-7:
        raise ValueError("Incorrect call-minus-fold payoff")
    return {**row, "hand": hand["hand"], "step": d["step"], "seed": hand["policy_seed"], "history": frame["action"],
            "hole": " ".join(frame["hole_cards"]), "board": " ".join(frame["board"]), "move": d["action_kind"],
            "target": OUTCOMES[y], "gain": gain}


def river_rows(hands, parent):
    for h in hands:
        for d, f in zip(h["decisions"], h["server_frames"][:-1], strict=True):
            info = d["information_state"]
            if info["street"] == "river" and "call" in info["legal_actions"]:
                probs = d["action_probabilities"]
                yield labelled_row(h,d,f,parent,probs["call"],probs["fold"])


def price_band(price):
    if price < 10:
        return "under10"
    return "10to49" if price < 50 else "50plus"


def closing_alternatives(hand, net):
    """Return exact closing alternatives at the first sampled river raise and an in-position bet."""
    saw_raise = False
    for decision, frame in zip(hand["decisions"], hand["server_frames"][:-1], strict=True):
        if decision["information_state"]["street"] != "river" or decision["action_kind"] not in ("bet", "raise"):
            continue
        state = parse_action(frame["action"])
        position = state.actor
        previous = state.history[-1]["action_kind"]
        if decision["action_kind"] == "raise" and not saw_raise:
            saw_raise = True
            branch = "flat_instead_of_first_sampled_raise"
        elif decision["action_kind"] == "bet" and position == 1 and previous == "check":
            branch = "check_behind_instead_of_bet"
        else:
            continue
        reply = hand["action_history"][len(state.history)+1]
        if reply["position"] == hand["position"]:
            raise ValueError("River wager did not pass action to the opponent")
        hero, board, opponent = map(card_ids, (frame["hole_cards"], frame["board"], hand["server_frames"][-1]["bot_hole_cards"]))
        share = 1 - result(hero, opponent, board) / 2
        price = (max(state.bets) - state.bets[position]) / BIG_BLIND
        pot = state.pot / BIG_BLIND
        closing = share * (pot + price) - price
        played = net + state.spent[position] / BIG_BLIND
        yield {"hand": hand["hand"], "step": decision["step"], "branch": branch, "history": frame["action"],
               "price": price, "pot": pot, "reply": reply["action_kind"], "played_above_fold_bb": played,
               "alternative_above_fold_bb": closing, "alternative_gain_bb": closing-played}


def diagnose(last=7000, out=DIAG):
    if last > 7000:
        raise ValueError("Discovery is restricted to the first 7000 hands")
    out.mkdir(parents=True, exist_ok=True)
    policy = base()
    groups, actions, rivers, shoves = defaultdict(Counter), defaultdict(Counter), [], []
    branches=[]
    responses=defaultdict(Counter)
    for h in read_split(1,last):
        net = terminal_payout(h)/BIG_BLIND
        seat = h["position"]
        end = h["action_history"][-1]
        end_who = "ours" if end["position"] == seat else "opponent"
        branches.extend(closing_alternatives(h, net))
        for group in (("position",seat), ("last_action", f'{end["street"]}/{end_who}/{end["action_kind"]}')):
            v = groups[group]
            v.update({"hands":1, "net_bb":net, "gross_wins":max(0,net), "gross_losses":max(0,-net)})
        for d, f in zip(h["decisions"], h["server_frames"][:-1], strict=True):
            state = parse_action(f["action"])
            street = d["information_state"]["street"]
            pos = state.actor
            price = (max(state.bets)-state.bets[pos])/BIG_BLIND
            prev = state.history[-1]["action_kind"] if state.history else "blind"
            move = d["action_kind"]
            group = actions[(seat, street, prev if price else "check_available", price_band(price), move)]
            group["decisions"] += 1
            if move in ("bet","raise"):
                response=h["action_history"][len(state.history)+1]
                if response["position"]==seat:
                    raise ValueError("Expected Slumbot response immediately after a wager")
                reply=responses[(street,move,response["action_kind"])]
                reply.update({"opportunities":1,"settled_net_bb":net})
            if price and move in ("raise", "call"):
                continuation = net + state.spent[pos]/BIG_BLIND
                group.update({"observed_vs_fold_bb":continuation,"positive": int(continuation>0),
                              "negative":int(continuation<0),"positive_bb":max(0,continuation),
                              "negative_bb":max(0,-continuation)})
            if not price:
                continue
            probs = d["action_probabilities"]
            if street == "river":
                r=labelled_row(h,d,f,policy,probs["call"],probs["fold"])
                rivers.append(r)
            elif STARTING_STACK in state.spent:
                hero, villain, board = map(card_ids,(f["hole_cards"],h["server_frames"][-1]["bot_hole_cards"],f["board"]))
                target = revealed_target(h["policy_seed"], hero, villain, board)
                forecast = policy.observer.predict(state, f["hole_cards"], f["board"])
                shoves.append({"hand":h["hand"],"street":street,"price":price,"pot":state.pot/BIG_BLIND,"move":move,
                               "predicted":forecast["slumbot"]["equity"],"target_equity":target["equity"],
                               "gain_bb":target["equity"]*(state.pot/BIG_BLIND+price)-price})
    lines=[{"group":k[0],"value":k[1],**v} for k,v in sorted(groups.items())]
    action_rows=[]
    for k,v in sorted(actions.items()):
        action_rows.append({**dict(zip(("seat","street","facing","price","move"),k)),
                            **{field:v[field] for field in ("decisions","observed_vs_fold_bb","positive","negative","positive_bb","negative_bb")}})
    cells=defaultdict(list)
    for r in rivers:
        equity=r["win"]+r["tie"]*.5
        history=parse_action(r["history"]).history
        opponent="big_blind" if r["button"] else "button_sb"
        earlier_bets=sum(a["position"]==opponent and a["street"] in ("flop","turn") and
                         a["action_kind"] in ("bet","raise") for a in history)
        line="raise" if r["facing_raise"] else "bet"
        for group in ("all", "facing_raise" if r["facing_raise"] else "facing_bet",
                      "price_"+price_band(r["price"]), "equity_below_price" if equity<r["threshold"] else "equity_covers_price",
                      "turn_call" if r["turn_call"] else "no_turn_call", "button" if r["button"] else "big_blind",
                      line+"_"+price_band(r["price"]),line+("_button" if r["button"] else "_bb"),
                      "opponent_prior_aggressions_"+str(min(2,earlier_bets))):
            cells[group].append(r)
    calibration=[]
    for group, rows in sorted(cells.items()):
        actual = np.array([1.-OUTCOMES.index(r["target"])/2 for r in rows])
        predicted = np.array([r["win"]+.5*r["tie"] for r in rows])
        played = [r for r in rows if r["move"]=="call"]
        observed=[r["gain"] for r in played]
        nb=(last+99)//100
        ids=[(r["hand"]-1)//100 for r in rows]
        counts=np.bincount(ids,minlength=nb)
        errors=np.bincount(ids,weights=predicted-actual,minlength=nb)
        bias=float(errors.sum()/counts.sum())
        se=np.std((errors-bias*counts)/counts.mean(),ddof=1)/np.sqrt(nb)
        hw=t.ppf(.975,nb-1)*se
        calibration.append({"group":group,"decisions":len(rows),"hands":len({r["hand"] for r in rows}),
            "mean_equity":float(predicted.mean()),"revealed_share":float(actual.mean()),
            "forecast_minus_reveal":bias,"bias_ci95_low":float(bias-hw),"bias_ci95_high":float(bias+hw),
            "actual_calls":len(played),"call_gain_bb":sum(r["gain"] for r in played),
            "call_gain_excluding_largest_absolute_bb":sum(observed)-max(observed,key=abs) if observed else None,
            "call_positive_bb":sum(max(0,r["gain"]) for r in played),"call_negative_bb":sum(max(0,-r["gain"]) for r in played),
            "folded_winning_combinations":sum(r["move"]=="fold" and r["gain"]>0 for r in rows),
            "parent_expected_call_vs_fold_bb":sum(r["base_call"]*r["gain"] for r in rows)})
    for fn, data in (("outcomes",lines),("action-lines",action_rows),("closing-river",rivers),
                     ("all-ins",shoves),("river-calibration",calibration),("river-branches",branches),
                     ("opponent-responses",[{"street":s,"our_action":a,"reply":o,**v} for (s,a,o),v in sorted(responses.items())])):
        if data:
            csv_table(out/(fn+".csv"),list(data[0]),data)
    examples=sorted((r for r in rivers if r["move"]=="call"),key=lambda r:r["gain"])
    write_atomic(out/"summary.json", {"source_hands":last,"river_spots":len(rivers),"prior_street_shoves":len(shoves),
                "terminal_labels":"Conditional on revealed holdings; a single lost call need not have negative public EV.",
                "open_lines":"Observed continuations only, conditional on the logged action and upstream reach.",
                "loss_and_profit_examples":examples[:3]+examples[-3:],"river_groups":calibration})


if __name__ == "__main__":
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--last",type=int,default=7000)
    cli.add_argument("--output",type=Path,default=DIAG)
    args=cli.parse_args()
    diagnose(args.last,args.output)
