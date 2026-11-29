"""Fit and prospectively shadow-test a fold filter at the first turn wager faced."""

from collections import Counter
import json

import numpy as np
import torch

from train_turn_fold import FIT, PARENT, PREVIOUS_TRIAL, SEED, TRIAL, sha, turn_all_in_returns
from evaluate_policy import PolicyAgent
from evaluate_slumbot import write_json
from pot_control_policy import amounts
from slumbot import BIG_BLIND, information_state, parse_action
from slumbot_call_fold import public_cards, uniform_equity
from turn_fold_policy import transfer_to_fold

DIR = FIT.parent / "turn-pressure-3800001"
CAP, SCALE, PRIOR = .5, 25., 8.
MIN_BB = 2.
FORMAT = "first-turn-wager-cell-fold-v1"
SHAPE = (3,2,2,2)


def public_state(info):
    if info.street != "turn" or "call" not in info.legal_actions:
        return None
    for a in info.action_history:
        if a["street"]=="turn" and a["position"]==info.position and a["action_kind"] in ("fold","call","raise"):
            return None
    pot,price = amounts(info)
    if price < MIN_BB-1e-6:
        return None
    hero,board = public_cards(info)
    eq = uniform_equity(hero,board)
    relative = price/(pot+price)
    vs_raise = info.action_history[-1]["action_kind"]=="raise"
    return eq,relative,vs_raise


def cell(state, move):
    equity,price,vs_raise = state
    return (int(equity>=.35)+int(equity>=.60),int(price>=.25-1e-9),int(vs_raise),int(move=="raise"))


class TurnPressurePolicy(PolicyAgent):
    def __init__(self, base, rates):
        super().__init__(base.policy_network, base.all_in_head)
        self.reference = base
        self.rates = np.asarray(rates, dtype=float)
        if (self.rates.shape != SHAPE or not np.isfinite(self.rates).all()
                or (self.rates<0).any() or (self.rates>CAP).any()):
            raise ValueError("Invalid turn pressure table")

    def action_logits(self, info):
        logits = self.reference.action_logits(info)
        state = public_state(info)
        if state is None:
            return logits
        return transfer_to_fold(logits, *(self.rates[cell(state,a)] for a in ("call","raise")))


def load_pressure(base, path, parent_sha):
    s = torch.load(path,map_location="cpu",weights_only=True)
    if (s["format"],s["parent_sha256"],s["min_bb"],s["prior"],s["cap"],s["scale"]) != (
            FORMAT,parent_sha,MIN_BB,PRIOR,CAP,SCALE):
        raise ValueError("Pressure checkpoint or parent differs")
    return TurnPressurePolicy(base,s["rates"].numpy())


def spot(h):
    for d,f in zip(h["decisions"],h["server_frames"][:-1],strict=True):
        if d["information_state"]["street"]!="turn" or "call" not in d["information_state"]["legal_actions"]:
            continue
        native = parse_action(f["action"])
        info = information_state(native,native.actor,f["hole_cards"],f["board"])
        st = public_state(info)
        if st is None:
            return None  # No later turn wager can be the first one faced.
        rn = turn_all_in_returns(h, f["board"])
        spent = native.spent[native.actor]/BIG_BLIND
        net = h["winnings_chips"]/BIG_BLIND
        probs = d["action_probabilities"]
        return {"step":d["step"],"state":list(st),"move":d["action_kind"],"p_call":probs["call"],
                "p_raise":probs["raise"],"fold_gain_bb":-spent-net,
                "training_gain_bb":float(-spent-(np.mean(rn) if rn else net)),
                "rivers":len(rn),"net_bb":net,"invested_bb":spent}
    return None


def effect(s, rates):
    if not s:
        return 0.,0.
    qc,qr=(rates[cell(s["state"],m)] for m in ("call","raise"))
    q={"call":qc,"raise":qr,"fold":0.}[s["move"]]
    return q*s["fold_gain_bb"],qc*s["p_call"]+qr*s["p_raise"]


def train():
    DIR.mkdir(exist_ok=True)
    source=PREVIOUS_TRIAL/"hands.jsonl"
    report=json.loads((PREVIOUS_TRIAL/"summary.json").read_bytes())
    manifest=json.loads((PREVIOUS_TRIAL/"manifest.json").read_bytes())
    if sha(source)!=report["sha256"]["hands.jsonl"] or manifest["candidate_sha256"]!=sha(PARENT):
        raise ValueError("Pressure source mismatch")
    cases=[]
    with source.open(encoding="utf8") as f:
        for h in map(json.loads,f):
            if h["policy_variant"]=="continued":
                s=spot(h)
                if s:
                    cases.append({**s,"hand":h["hand"],"seed":h["policy_seed"]})
    counts=np.zeros(SHAPE,dtype=int)
    sums=np.zeros(SHAPE)
    for s in cases:
        if s["hand"]<=3000 and s["move"]!="fold":
            key=cell(s["state"],s["move"])
            counts[key]+=1
            sums[key]+=s["training_gain_bb"]
    rates=CAP*np.clip(sums/(PRIOR+counts)/SCALE,0,1)
    file=DIR/"candidate.pt"
    saved={"format":FORMAT,"parent_sha256":sha(PARENT),"source_sha256":sha(source),"min_bb":MIN_BB,
           "prior":PRIOR,"cap":CAP,"scale":SCALE,"rates":torch.tensor(rates)}
    if file.exists():
        old=torch.load(file,weights_only=True)
        if any(not torch.equal(v,old[k]) if isinstance(v,torch.Tensor) else old[k]!=v for k,v in saved.items()):
            raise ValueError("Existing pressure checkpoint differs")
    else:
        tmp=DIR/"candidate.partial"
        torch.save(saved,tmp)
        tmp.replace(file)
    splits={}
    for name,lo,hi in (("train",1,3000),("validation",3001,4000),("internal_test",4001,5000)):
        rows=[s for s in cases if lo<=s["hand"]<=hi]
        n=(hi-lo+1)//2
        vals=np.array([effect(s,rates) for s in rows])
        splits[name]={"hands":n,"reached":len(rows),"moves":dict(Counter(s["move"] for s in rows)),
                      "all_ins":sum(bool(s["rivers"]) for s in rows),"expected_switches":float(vals[:,1].sum()),
                      "delta_bb100":float(vals[:,0].sum()*100/n)}
    with (DIR/"source-cases.jsonl").open("w",encoding="utf8") as f:
        for s in cases: f.write(json.dumps(s)+"\n")
    frozen={"source_sha256":sha(source),"cases_sha256":sha(DIR/"source-cases.jsonl"),"parent_sha256":sha(PARENT),
            "candidate_sha256":sha(file),"counts":counts.tolist(),"rates":rates.tolist(),"splits":splits,
            "attribution":"Shadow challenger specified during collection before inspecting new hand payoffs. Evaluate only the 2500 unchanged reference (B) hands. Compare q_a*(F-X) against zero on every dealt hand. Ten chronological 250-reference-hand blocks, two-sided t(9) interval; secondary experiment.",
            "trial_seed":SEED,"trial_manifest_sha256":sha(TRIAL/"manifest.json")}
    p=DIR/"protocol.json"
    if p.exists() and json.loads(p.read_bytes())!=frozen:
        raise ValueError("Previously frozen shadow protocol differs")
    if not p.exists(): write_json(p,frozen,"x")
    print(json.dumps(splits),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    train()
