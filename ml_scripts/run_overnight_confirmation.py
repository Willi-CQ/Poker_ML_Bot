"""Prospective, seat-stratified comparison on 6,000 previously unseen Slumbot deals."""

import argparse
from collections import Counter
import gzip
import hashlib
import http.client
import json
from pathlib import Path
import random
import time

import torch

from overnight_diagnostics import FIT, base
from overnight_policy import load_repair
from run_river_consistency import HEAD, MODEL, records, sha
from audit_slumbot_pipeline import terminal_payout
from evaluate_slumbot import SlumbotClient, play
from run_equity_observer import freeze
from slumbot import POSITIONS, ProtocolError


TRIAL=FIT.parent/"overnight-confirmation-5300000"
N,SEED,BLOCK=6000,5300000,120


def design():
    return {"hands":N,"first_seed":SEED,"block_size":BLOCK,"parent_sha256":sha(HEAD),"range_sha256":sha(MODEL),
            "assignment":"Within each 120-deal block and each seat, separately shuffle each complete cycle of active arms using the fixed design seed. Pick the arm from the seat and occurrence count only.",
            "primary":"Direct settled BB/100, per-seat means averaged equally in each block. Two-sided paired t intervals across 50 concurrent block contrasts against the parent.",
            "multiple":"Report ordinary 95% and Bonferroni-adjusted family intervals for both challengers when active.",
            "secondary":"Realised unstandardized bankroll; exact matched river interventions on all reached states. Call/fold both terminate. Report calibration targets after settlement separately.",
            "models":"Frozen 4900000 parent plus frozen penalty candidate. Add the presealed supervised fallback if the 1000-hand gate requires it.",
            "independence":"All server-assigned deals are new; no source hands or synthetic cases count toward the 6000."}


def select_arm(names, block, seat, prior_in_seat):
    width=len(names)
    cycle,index=divmod(prior_in_seat,width)
    key=f"slumbot-confirmation:{SEED}:{block}:{seat}:{cycle}".encode()
    rng=random.Random(int.from_bytes(hashlib.sha256(key).digest(),"big"))
    shuffled=list(names)
    rng.shuffle(shuffled)
    return shuffled[index]


def models():
    held=json.loads((FIT/"holdout.json").read_bytes())
    seal=json.loads((FIT/"freeze.json").read_bytes())
    if held["freeze_sha256"]!=sha(FIT/"freeze.json") or held["cases_sha256"]!=sha(FIT/"holdout-cases.csv"):
        raise ValueError("Holdout integrity check failed")
    for module in ("overnight_math.py","overnight_policy.py"):
        if sha(Path(__file__).with_name(module))!=seal["code_sha256"][module]:
            raise ValueError("Inference code differs from the sealed candidate")
    names=held["fresh_arms"]
    if names not in (["parent","penalty"],["parent","penalty","supervised"]):
        raise ValueError("Invalid arm list")
    parent=base()
    policies={"parent":parent}
    digests={"parent":sha(HEAD)}
    for name in names[1:]:
        path=FIT/(name+".json")
        digests[name]=sha(path)
        if digests[name]!=seal["models"][name]:
            raise ValueError(f"Unregistered checkpoint for {name}")
        policies[name]=load_repair(parent,path,sha(HEAD),sha(MODEL))
    return policies,digests


class OpenedHand:
    """Give the standard player its already-dealt first frame; subsequent calls go to Slumbot."""
    def __init__(self,client,first):
        self.client,self.first=client,first

    def request(self,endpoint,**fields):
        if self.first is not None:
            if endpoint!="new_hand":
                raise ValueError("Expected the initial new_hand request")
            first,self.first=self.first,None
            return first
        return self.client.request(endpoint,**fields)


def collect():
    TRIAL.mkdir(exist_ok=True)
    freeze(TRIAL/"design.json",design())
    policies,digests=models()
    names=list(policies)
    manifest={"design_sha256":sha(TRIAL/"design.json"),"holdout_sha256":sha(FIT/"holdout.json"),
              "source_trial":"slumbot-river-consistency-5100000","arms":names,"weights":digests,
              "runner_sha256":sha(Path(__file__)),"policy_code_sha256":sha(Path(__file__).with_name("overnight_policy.py"))}
    freeze(TRIAL/"manifest.json",manifest)
    counts=Counter()
    done=0
    for done,h in enumerate(records(TRIAL),1):
        key=((done-1)//BLOCK,h["position"])
        if ((h["hand"],h["policy_seed"],h["arm"])!=(done,SEED+done-1,select_arm(names,*key,counts[key]))
                or done>N or terminal_payout(h)!=h["winnings_chips"]):
            raise ValueError("Existing confirmation ledger differs from registration")
        counts[key]+=1
    failures=0
    client=SlumbotClient(.20)
    try:
        for number in range(done+1,N+1):
            while True:
                seat=arm=None
                try:
                    first=client.request("new_hand")
                    seat=POSITIONS[first["client_pos"]]
                    key=((number-1)//BLOCK,seat)
                    arm=select_arm(names,*key,counts[key])
                    hand=play(OpenedHand(client,first),policies[arm],number,SEED+number-1)
                    break
                except (OSError,http.client.HTTPException,ProtocolError) as exc:
                    client.close()
                    failures+=1
                    with (TRIAL/"interruptions.jsonl").open("a",encoding="utf8") as stream:
                        stream.write(json.dumps({"next_hand":number,"consecutive":failures,"seat":seat,"arm":arm,
                                                  "error":str(exc)})+"\n")
                    if failures>=5 or (isinstance(exc,ProtocolError) and not any(f"HTTP {c}" in str(exc) for c in (429,500,502,503,504))):
                        raise
                    time.sleep(min(90,5*2**failures))
                    client=SlumbotClient(.20)
            if terminal_payout(hand)!=hand["winnings_chips"] or hand["position"]!=seat:
                raise ValueError(f"Confirmation payout or seat mismatch at deal {number}")
            hand["arm"]=arm
            with gzip.open(TRIAL/"hands-00001.jsonl.gz","at",compresslevel=3,encoding="utf8",newline="\n") as stream:
                stream.write(json.dumps(hand,separators=(",",":"),allow_nan=False)+"\n")
            counts[key]+=1
            failures=0
            if number==1 or number%BLOCK==0:
                print(f"Settled {number}/{N}",flush=True)
    finally:
        client.close()


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command",choices=("register","live"))
    torch.set_num_threads(1)
    if cli.parse_args().command=="register":
        TRIAL.mkdir(exist_ok=True)
        freeze(TRIAL/"design.json",design())
    else:
        collect()
