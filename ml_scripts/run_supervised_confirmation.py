"""Prospective fallback when the penalty arm alone advances and leaves the Slumbot gap open."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from audit_equity_observer import csv_table
from audit_overnight_confirmation import interval
from audit_slumbot_pipeline import terminal_payout, verify_policy
from overnight_diagnostics import FIT, base, labelled_row
from overnight_math import OUTCOMES, predict, score
from overnight_policy import CALL, FOLD, load_repair
from run_equity_observer import freeze
from run_overnight_confirmation import TRIAL as FIRST
from run_river_consistency import HEAD, MODEL, collect_fixed, records, sha
from slumbot import BIG_BLIND, information_state, parse_action, to_wire_action
from slumbot_turn_archive import write_atomic


N, SEED, BLOCK = 5000, 5_400_000, 100
TRIAL = FIT.parent/"overnight-supervised-5400000"


def design():
    sealed = json.loads((FIT/"freeze.json").read_bytes())
    if sha(FIT/"supervised.json") != sealed["models"]["supervised"]:
        raise ValueError("Supervised specification differs from the sealed model")
    return {"hands":N, "first_policy_seed":SEED, "block_size":BLOCK, "checkpoint":sealed["models"]["supervised"],
            "parent":sha(HEAD), "range":sha(MODEL), "holdout_sha256":sha(FIT/"holdout.json"),
            "first_manifest":sha(FIRST/"manifest.json"),
            "trigger":"If the initial 6000 hands omit supervised, deploy it if penalty does not show positive absolute "
                      "return plus an improvement on either its direct or matched comparison, by their lower interval limits.",
            "primary":"All 5000 new Slumbot deals use the previously sealed supervised candidate. "
                      "Absolute net BB/100 with two-sided t49 interval over 50 consecutive blocks of 100 deals.",
            "secondary":"Reprice the supervised call/fold shift against the exact source policy on the same reached situations. "
                        "Paired deal-block estimates, action gains and losses, Brier before/after and a paired score interval.",
            "analysis":"A positive lower absolute limit establishes a winning rate on this separately dealt trial. "
                       "Declare the gap unresolved otherwise and deliver the research plan. No further tuning."}


def triggered():
    summary = json.loads((FIRST/"summary.json").read_bytes())
    if summary["hands"] != 6000:
        raise ValueError("The initial confirmation must finish first")
    if "supervised" in summary["direct"]:
        return False
    penalty = summary["direct"]["penalty"]
    better = max(penalty["vs_parent_family"]["ci"][0],summary["matched"]["penalty"]["vs_parent_family"]["ci"][0]) > 0
    return not (penalty["absolute_family"]["ci"][0] > 0 and better)


def policy():
    spec = json.loads((FIT/"freeze.json").read_bytes())
    if any(sha(Path(__file__).with_name(k)) != v for k,v in spec["code_sha256"].items()):
        raise ValueError("Previously sealed learning code differs")
    return load_repair(base(),FIT/"supervised.json",sha(HEAD),sha(MODEL))


def manifest():
    return {"design":sha(TRIAL/"design.json"), "first_audit":sha(FIRST/"summary.json"),
            "policy":sha(FIT/"supervised.json"), "runner":sha(Path(__file__)),
            "collector":sha(Path(__file__).with_name("run_river_consistency.py"))}


@torch.inference_mode()
def audit():
    if not triggered() or json.loads((TRIAL/"manifest.json").read_bytes()) != manifest():
        raise ValueError("Fallback activation or lineage differs")
    deployed = policy()
    parent = deployed.parent
    hands, rows = [], []
    for i,hand in enumerate(records(TRIAL),1):
        if (hand["hand"],hand["policy_seed"]) != (i,SEED+i-1) or i>N:
            raise ValueError("Unexpected fallback seed or hand sequence")
        net = terminal_payout(hand)
        if net != hand["winnings_chips"] or net != hand["server_frames"][-1]["winnings"]:
            raise ValueError("Fallback settlement mismatch")
        hands.append({"hand":i, "seed":hand["policy_seed"], "seat":hand["position"], "net_bb":net/BIG_BLIND,
                      "decisions":verify_policy([hand],deployed)})
        for step,(d,f,nxt) in enumerate(zip(hand["decisions"],hand["server_frames"][:-1],hand["server_frames"][1:],strict=True)):
            state = parse_action(f["action"])
            wire = to_wire_action(state,d["action_kind"])
            if d["step"]!=step or f.get("bot_hole_cards") or d["wire_action"]!=wire or not nxt["action"].startswith(f["action"]+wire):
                raise ValueError("Fallback public state or outgoing action mismatch")
            if state.street==3 and "call" in state.legal_actions():
                info = information_state(state,state.actor,f["hole_cards"],f["board"])
                p = parent.action_logits(info).softmax(0)
                r = labelled_row(hand,d,f,parent,float(p[CALL]),float(p[FOLD]))
                logged = d["overnight_repair"]
                rows.append({**r, "supervised_call":d["action_probabilities"]["call"],
                             **{"supervised_"+k:logged["supervised"][k] for k in OUTCOMES}})
    if len(hands) != N:
        raise ValueError(f"Only {len(hands)} fallback deals have settled")
    calls,forecasts = predict(rows,deployed.model)
    np.testing.assert_allclose(calls,[r["supervised_call"] for r in rows],atol=1.e-6,rtol=0)
    np.testing.assert_allclose(forecasts,[[r["supervised_"+k] for k in OUTCOMES] for r in rows],atol=1.e-6,rtol=0)
    cash = np.array([h["net_bb"] for h in hands])
    stats = {"hands":N,"decisions":sum(h["decisions"] for h in hands),"net_bb":float(cash.sum()),
             "absolute":interval(cash.reshape(-1,BLOCK).sum(axis=1)*100/BLOCK),
             "matched":score(rows,deployed.model,1,N)}
    for name,values in (("hands",hands),("river",rows)):
        csv_table(TRIAL/(name+".csv"),list(values[0]),values)
    evidence = [TRIAL/n for n in ("design.json","manifest.json","hands.csv","river.csv")]
    evidence += list(TRIAL.glob("hands-*.jsonl.gz")) + list(TRIAL.glob("interruptions-*.jsonl"))
    stats["sha256"]={p.name:sha(p) for p in evidence}
    write_atomic(TRIAL/"summary.json",stats)
    print("Supervised absolute and matched BB/100:",stats["absolute"],stats["matched"]["vs_parent_bb100"],flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation",choices=("register","wait","live","audit"))
    command = parser.parse_args().operation
    TRIAL.mkdir(exist_ok=True)
    freeze(TRIAL/"design.json",design())
    if command in ("wait","live"):
        with (TRIAL/"workflow.lock").open("a+b") as lock:
            lock.seek(0)
            if sys.platform=="win32":
                import msvcrt
                msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if command=="wait":
                print("Waiting for the completed 6000-deal audit.",flush=True)
                while not (FIRST/"summary.json").is_file():
                    time.sleep(40)
            if triggered():
                collect_fixed(TRIAL,1,N,N,SEED,manifest(),policy)
                audit()
            else:
                print("Registered fallback was unnecessary.",flush=True)
    elif command=="audit":
        audit()
