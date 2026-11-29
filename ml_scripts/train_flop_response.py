"""Train a size-specific response and continuation-value model from settled Slumbot decisions."""

import argparse
from pathlib import Path
import json

from filelock import FileLock
import numpy as np
import torch

from flop_opening_pilot import FIT, OUT, PILOT, SIZE, OpeningPolicy, sha
from flop_opening_model import FlopFeatures
from flop_response_math import distribution, policy_tables, sufficient, synthetic_prior
from run_flop_opening_trial import MAIN
from run_equity_observer import freeze
from run_river_consistency import records
from audit_slumbot_pipeline import terminal_payout
from slumbot_call_fold import public_cards
from slumbot_equity_forecast import card_ids
from train_river_raise_curriculum import write_csv


DEST = OUT.parent/"flop-response-6300000"
VALIDATION = OUT.parent/"flop-response-validation-6400000"
SOURCES = [(OUT.parent/"overnight-supervised-5400000",5000,5_400_000),
           (OUT.parent/"river-frequency-confirmation-5800000",3000,5_800_000),
           (PILOT,600,6_100_000),(MAIN,1000,6_200_000)]
REPLIES = (("check","bet"),("fold","call","raise"),("fold","call","raise"))


def read(path):
    return json.loads(path.read_bytes())


def design():
    return {"sources":{d.name:sha(d/"hands-00001.jsonl.gz") for d,_,_ in SOURCES},
            "synthetic_bank":sha(OUT/"training.json"),"base_model":sha(OUT/"model.json"),
            "parent":sha(FIT/"supervised.json"),"code":{p:sha(Path(__file__).with_name(p))
            for p in ("train_flop_response.py","flop_response_math.py","flop_opening_pilot.py","flop_opening_model.py")},
            "inputs":"Opening b200c/ as BB; hero equity quintile and original public check probability. "
                     "Each dealt hand contributes at most once. Chip target is terminal net BB. Conditional "
                     "values keep observed opponent folds, calls and raises including later payments.",
            "fit":"Use known action propensities and Kish effective counts within action. Size calibration "
                  "borrows other equity groups and a 24-case simulated prior. Chip values use the same prior strength. "
                  "Subtract one bootstrap SE of each action advantage over 1 BB; mix 30% learned policy with A. "
                  "In highest equity bucket only add check mass if the one-sided 90% bootstrap lower point "
                  "of check minus small bet is positive. 400 resamples of 100-deal blocks within run.",
            "validation":"1000 new deals starting at 6400000 after freeze. At target play 75% D and 25% uniform "
                         "over check/1 BB/2.67 BB for support. Primary known-propensity doubly robust D minus A "
                         "in BB/100 over all deals. Secondary Brier of reply calibration, isolated calibration "
                         "and strong-check controls. 100-hand block t intervals, no interim selection. "
                         "Promotion requires primary mean >=5 and 95% lower bound >0."}


class ResponseModel:
    def __init__(self, model):
        self.model = model
        self.features = FlopFeatures(model["ranges"])

    def probabilities(self,bucket,base_check,variant="D"):
        m = self.model
        if variant not in ("D","uncalibrated","unguarded"):
            raise ValueError("Unknown flop-response variant")
        q = np.array(m["uncalibrated_advantage" if variant=="uncalibrated" else "advantage"][bucket])
        protect = variant!="unguarded" and bucket==4 and m["protect_strong"]
        return distribution(q,base_check,protect)

    def deployed(self,explore=False):
        def strategy(info,base,seed):
            hero, flop = map(card_ids,public_cards(info))
            p = self.probabilities(self.features.bucket(0,hero,flop),base["check"])
            return ((.75*p+.25/3 if explore else p).tolist(), "D-exploration" if explore else "D")
        return OpeningPolicy(strategy)


def load():
    receipt = read(DEST/"freeze.json")
    if sha(DEST/"model.json") != receipt["model"] or sha(DEST/"design.json") != receipt["design"]:
        raise ValueError("Flop response checkpoint differs from its sealed fit")
    m = read(DEST/"model.json")
    if m["format"] != "flop-response-v1" or m["parent"] != sha(FIT/"supervised.json"):
        raise ValueError("Flop response checkpoint lineage differs")
    return ResponseModel(m)


def training_cases(features):
    rows, splits = [], []
    block_start = 0
    for directory, expected, first in SOURCES:
        count = 0
        for count,h in enumerate(records(directory),1):
            if (h["hand"],h["policy_seed"]) != (count,first+count-1) or terminal_payout(h)!=h["winnings_chips"]:
                raise ValueError("Training ledger order or settlement differs")
            if h["position"] != "big_blind":
                continue
            for d,f in zip(h["decisions"],h["server_frames"][:-1],strict=True):
                if f["action"] != "b200c/":
                    continue
                if f.get("bot_hole_cards") or len(f["board"])!=3:
                    raise ValueError("Nonpublic opening decision")
                action = ("k","b100","b267").index(d["wire_action"])
                hit = d.get("flop_opening")
                if hit is None:
                    if directory in (PILOT,MAIN) or action==2:
                        raise ValueError("Missing size propensity")
                    propensity = d["selected_action_probability"]
                    base = d["action_probabilities"]["check"]
                else:
                    if action!=hit["action"]:
                        raise ValueError("Wire size differs from assignment")
                    propensity,base = hit["probabilities"][action], hit["base_check"]
                reply = h["action_history"][3]
                if not 0<propensity<=1 or reply["position"]!="button_sb":
                    raise ValueError("Invalid logged response")
                cards,board = map(card_ids,(f["hole_cards"],f["board"]))
                rows.append({"source":directory.name,"seed":h["policy_seed"],"block":block_start+(count-1)//100,
                             "bucket":features.bucket(0,cards,board),"base_check":base,"action":action,
                             "reply":REPLIES[action].index(reply["action_kind"]),"propensity":propensity,
                             "net_bb":h["winnings_chips"]/100})
                break
        if count!=expected:
            raise ValueError(f"Incomplete source {directory}")
        splits.append(np.arange(block_start,block_start+expected//100))
        block_start += expected//100
    return rows,splits


def train():
    DEST.mkdir(exist_ok=True)
    freeze(DEST/"design.json",design())
    ranges = read(OUT/"model.json")["ranges"]
    raw = read(OUT/"training.json")
    mass, chips = synthetic_prior(raw)
    rows, splits = training_cases(FlopFeatures(ranges))
    if len({r["seed"] for r in rows})!=len(rows):
        raise ValueError("Overlapping source deals")
    blocks = sufficient(rows,sum(map(len,splits)))
    model = {"format":"flop-response-v1","parent":sha(FIT/"supervised.json"),"ranges":ranges,
             **policy_tables(mass,chips,blocks,splits)}
    freeze(DEST/"model.json",model)
    write_csv(DEST/"training-cases.csv",rows)
    freeze(DEST/"prior.json",{"mass":mass.tolist(),"conditional_chips":chips.tolist(),"blocks":[len(s) for s in splits]})
    predictor = ResponseModel(model)
    strong = [r for r in rows if r["bucket"]==4]
    report = {"deals":sum(n for _,n,_ in SOURCES),"cases":len(rows),"synthetic":len(raw),
              "counts":np.sum(sufficient([{**r,"propensity":1.} for r in rows],len(blocks))[:,0],axis=(0,1)).astype(int).tolist(),
              "strong_cases":len(strong),"strong_base_check":float(np.mean([r["base_check"] for r in strong])),
              "strong_model_probs":np.mean([predictor.probabilities(4,r["base_check"]) for r in strong],axis=0).tolist(),
              "strong_action_values":model["action_values"][4],"strong_check_minus_small_lower_bb":model["strong_check_minus_small_lower_bb"],
              "protected":model["protect_strong"],"model":sha(DEST/"model.json"),"design":sha(DEST/"design.json"),
              "cases_sha256":sha(DEST/"training-cases.csv"),"prior_sha256":sha(DEST/"prior.json")}
    freeze(DEST/"freeze.json",report)
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    torch.set_num_threads(1)
    DEST.mkdir(exist_ok=True)
    with FileLock(str(DEST/"workflow.lock"),timeout=0):
        train()
