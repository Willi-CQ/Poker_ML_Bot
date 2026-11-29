"""Build the mixed river-raise dataset, train comparable policies and score reserved deals."""

from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
from phevaluator import evaluate_cards
from scipy.stats import t

from audit_slumbot_pipeline import terminal_payout
from overnight_diagnostics import FIT, closing_alternatives
from river_raise_curriculum import (FEATURES, PAIRS, board_flags, eligible, enumerate_board, feature_matrix,
                                    fraction, line_context, public_cards_features)
from run_equity_observer import freeze
from run_overnight_confirmation import TRIAL as VALID
from run_river_consistency import TRIAL as TRAIN, records, sha
from run_supervised_confirmation import TRIAL as TEST
from slumbot import BIG_BLIND, parse_action
from slumbot_equity_forecast import card_ids
from slumbot_turn_archive import write_atomic


OUT=FIT.parent/"river-raise-curriculum-5500000"
SPLITS=(("train",TRAIN,10000,5100000),("validation",VALID,6000,5300000),("test",TEST,5000,5400000))
PER_BOARD=100
DESIGN={"train_deals":10000,"validation_deals":6000,"historical_test_deals":5000,
        "synthetic_train":1000000,"synthetic_test":100000,"seed":5500000,"cases_per_board":PER_BOARD,
        "scope":"First sampled own river raise against a wager; replace a learned fraction with a closing call.",
        "synthetic":"New legal board and hole cards. Reuse a complete minimum-raise path from training only, matched "
                    "on both made-hand classes. Balance observed public price/seat/line categories within each pair of classes. "
                    "Recompute both returns with new cards. Targets after the raise assume the donor actions occur.",
        "inputs":"Uniform equity enumerates all 990 legal opponent hands. Other inputs are public price, pot, seat, "
                 "previous aggression, facing bet/raise and board texture. Private opponent cards and replies are target data.",
        "fit":"Learn signed flat-minus-minimum-raise gain scaled by (10+pot+price). Public pot weight clipped to [0.5,4]. "
              "Set 0/25/50/75/100 percent synthetic weight and ridge 0.002,0.02,0.2. Select within each training arm "
              "on the validation lower block interval. Evaluate real-only, synthetic-only and mixed on the same reserved deals.",
        "prior_knowledge":"The historical test run was previously published. No rows from it enter fitting or model selection. "
                          "Exclude all source river boards from generated cards and keep synthetic test boards separate.",
        "live":"2000 fresh deals at seed 5600000, frozen supervised parent. On the first proposed own river raise mix "
               "the learned policy, minimum raise and legal half-pot raise with equal assignment mass. Combine identical "
               "wire actions. Estimate chip contrasts per 100 dealt with 20 chronological blocks."}


def write_csv(path,rows):
    with path.open("w",newline="",encoding="utf8") as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def category(s):
    price=s["price"]
    return (("button" if s["button"] else "bb")+"/"+("raise" if s["opp_raise"] else "bet")+"/"
            +("under10" if price<10 else "10to49" if price<50 else "50plus"))


def extract(folder,n,seed):
    rows=[]
    count=0
    for count,h in enumerate(records(folder),1):
        net=terminal_payout(h)/BIG_BLIND
        if (h["hand"],h["policy_seed"],net)!=(count,seed+count-1,h["winnings_chips"]/BIG_BLIND):
            raise ValueError("Archive sequence or payout mismatch")
        alt=next((r for r in closing_alternatives(h,net) if r["branch"]=="flat_instead_of_first_sampled_raise"),None)
        if not alt:
            continue
        d=h["decisions"][alt["step"]]
        frame=h["server_frames"][alt["step"]]
        state=parse_action(frame["action"])
        if (not eligible(state) or frame.get("bot_hole_cards") or d["wire_action"]!="b"+str(state.raise_bounds()[0])):
            raise ValueError("Only first minimum raises have an observed historical continuation")
        final=h["server_frames"][-1]
        end=parse_action(final["action"])
        hero,board,opp=map(card_ids,(frame["hole_cards"],frame["board"],final["bot_hole_cards"]))
        if len(set(hero+board+opp))!=9:
            raise ValueError("Duplicate source cards")
        public={**line_context(state),**public_cards_features(hero,board)}
        paid=(end.spent[state.actor]-state.spent[state.actor])/BIG_BLIND
        rows.append({**public,"category":category(public),"hand":count,"seed":h["policy_seed"],"step":d["step"],
                     "history":frame["action"],"hole":" ".join(frame["hole_cards"]),"board":" ".join(frame["board"]),
                     "opponent":" ".join(final["bot_hole_cards"]),"opp_rank":evaluate_cards(*opp,*board),
                     "reply":alt["reply"],"showdown":int(end.folded is None),"end_pot":end.pot/BIG_BLIND,
                     "payment":paid,"played":alt["played_above_fold_bb"],"flat":alt["alternative_above_fold_bb"],
                     "gain":alt["alternative_gain_bb"]})
    if count!=n or not rows:
        raise ValueError("Incomplete source sample")
    return rows


def columns(rows):
    return {k:np.asarray([r[k] for r in rows]) for k in rows[0]}


def made(rank):
    return np.searchsorted([1609,3325,6185],rank)


def simulated_gain(bank,ids,share):
    flat=share*(bank["pot"][ids]+bank["price"][ids])-bank["price"][ids]
    continued=np.where(bank["showdown"][ids],share*bank["end_pot"][ids]-bank["payment"][ids],bank["played"][ids])
    return flat-continued


def generate(bank,n,seed,used):
    rng=np.random.default_rng(seed)
    strata=4*made(bank["hero_rank"])+made(bank["opp_rank"])
    donors={}
    for group in np.unique(strata):
        ids=np.flatnonzero(strata==group)
        freq=Counter(bank["category"][ids])
        w=np.array([1/freq[k] for k in bank["category"][ids]])
        donors[group]=(ids,w/w.sum())
    result={"boards":np.empty((n//PER_BOARD,5),np.uint8),"cards":np.empty((n,4),np.uint8),
            "template":np.empty(n,np.int32),"equity_units":np.empty(n,np.uint16),
            "gain":np.empty(n,np.float32),"flush":np.empty(n,np.uint8),"paired":np.empty(n,np.uint8)}
    for i in range(n//PER_BOARD):
        while True:
            board=tuple(sorted(map(int,rng.choice(52,5,replace=False))))
            if board not in used:
                used.add(board)
                break
        result["boards"][i]=board
        deck,ranks,equities=enumerate_board(board)
        # A distinct hero holding per case makes each full card situation unique within the board.
        heroes=rng.permutation(len(PAIRS))
        villains=rng.integers(len(PAIRS),size=len(heroes))
        overlap=(PAIRS[heroes,:,None]==PAIRS[villains,None,:]).any(axis=(1,2))
        groups=4*made(ranks[heroes])+made(ranks[villains])
        selected=np.flatnonzero(~overlap & np.isin(groups,list(donors)))[:PER_BOARD]
        if len(selected)!=PER_BOARD:
            raise ValueError("Insufficient covered legal holdings on board")
        h,v,g=heroes[selected],villains[selected],groups[selected]
        ids=np.zeros(PER_BOARD,dtype=int)
        for key in np.unique(g):
            pool,weights=donors[key]
            ids[g==key]=rng.choice(pool,size=int((g==key).sum()),p=weights)
        share=(ranks[h]<ranks[v])+.5*(ranks[h]==ranks[v])
        sl=slice(i*PER_BOARD,(i+1)*PER_BOARD)
        result["cards"][sl]=np.column_stack((deck[PAIRS[h]],deck[PAIRS[v]]))
        result["template"][sl]=ids
        result["equity_units"][sl]=equities[h]
        result["gain"][sl]=simulated_gain(bank,ids,share)
        result["flush"][sl],result["paired"][sl]=board_flags(board)
        if (i+1)%2000==0:
            print("Generated", (i+1)*PER_BOARD,flush=True)
    return result


def synthetic_columns(bank,d):
    return {**{k:bank[k][d["template"]] for k in ("price","pot","opp_raise","button","aggression")},
            "gain":d["gain"],"equity":d["equity_units"]/1980,"flush":d["flush"],"paired":d["paired"]}


def sufficient(data):
    x=feature_matrix(data)
    scale=10+data["pot"]+data["price"]
    w=np.clip(scale/40,.5,4)
    return x.T@(x*w[:,None])/w.sum(),x.T@(w*data["gain"]/scale)/w.sum()


def interval(values):
    v=np.asarray(values)
    mean=float(v.mean())
    half=float(t.ppf(.975,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v)))
    return {"mean":mean,"ci":[mean-half,mean+half]}


def score(data,n,model):
    move=fraction(feature_matrix(data),model)
    delta=move*data["gain"]
    blocks=np.bincount((data["hand"]-1)//100,weights=delta,minlength=n//100)
    return {**interval(blocks),"cases":len(move),"expected_replacements":float(move.sum()),
            "saved_bb":float(np.maximum(delta,0).sum()),"given_up_bb":float(-np.minimum(delta,0).sum())}


def describe(data):
    rows=[]
    for group in np.unique(data["category"]):
        mask=data["category"]==group
        gain=data["gain"][mask]
        rows.append({"category":str(group),"n":len(gain),"flat_better":int((gain>0).sum()),
                     "raise_better":int((gain<0).sum()),"equal":int((gain==0).sum()),"flat_minus_raise_bb":float(gain.sum())})
    return rows


def train():
    OUT.mkdir(exist_ok=True)
    freeze(OUT/"design.json",DESIGN)
    forbidden=set()
    sources={}
    for split,folder,n,seed in SPLITS:
        source=json.loads((folder/"summary.json").read_bytes())
        file=folder/"hands-00001.jsonl.gz"
        if n!=source["hands"] or sha(file)!=source["sha256"][file.name]:
            raise ValueError("Unexpected source provenance")
        sources[split]={"name":folder.name,"sha256":sha(file),"hands":n}
        for h in records(folder):
            if len(h["board"])==5:
                forbidden.add(tuple(sorted(card_ids(h["board"]))))
    train_rows=extract(*SPLITS[0][1:])
    bank=columns(train_rows)
    write_csv(OUT/"train.csv",train_rows)
    original_share=(bank["hero_rank"]<bank["opp_rank"])+.5*(bank["hero_rank"]==bank["opp_rank"])
    np.testing.assert_allclose(simulated_gain(bank,np.arange(len(train_rows)),original_share),bank["gain"])
    valid_rows=extract(*SPLITS[1][1:])
    valid=columns(valid_rows)
    write_csv(OUT/"validation.csv",valid_rows)
    synthetic=generate(bank,DESIGN["synthetic_train"],DESIGN["seed"],forbidden)
    np.savez_compressed(OUT/"synthetic-train.npz",**synthetic)
    sim=synthetic_columns(bank,synthetic)
    real_stats,syn_stats=sufficient(bank),sufficient(sim)
    trials=[]
    for weight in (0,.25,.5,.75,1):
        gram,rhs=[(1-weight)*a+weight*b for a,b in zip(real_stats,syn_stats)]
        for ridge in (.002,.02,.2):
            penalty=np.eye(len(FEATURES))*ridge
            penalty[0,0]=0
            coef=np.linalg.solve(gram+penalty,rhs)
            model={"coef":coef.tolist(),"ridge":ridge,"synthetic_weight":weight}
            trials.append({"model":model,"validation":score(valid,6000,model)})
    models={}
    for name,weights in (("real",[0]),("mixed",[.25,.5,.75]),("synthetic",[1])):
        options=[s for s in trials if s["model"]["synthetic_weight"] in weights]
        models[name]=max(options,key=lambda s:s["validation"]["ci"][0])["model"]
    candidate={"format":"first-river-raise-curriculum-v1","features":list(FEATURES),**models["mixed"],
               "parent_sha256":sha(FIT/"supervised.json"),"design_sha256":sha(OUT/"design.json"),
               "train_sha256":sha(OUT/"train.csv"),"synthetic_train_sha256":sha(OUT/"synthetic-train.npz"),
               "validation_sha256":sha(OUT/"validation.csv")}
    freeze(OUT/"candidate.json",candidate)
    # Open the reserved outcomes only after the mixed head and selection rule are fixed.
    test_rows=extract(*SPLITS[2][1:])
    write_csv(OUT/"test.csv",test_rows)
    test=columns(test_rows)
    synthetic_test=generate(bank,DESIGN["synthetic_test"],DESIGN["seed"]+1,forbidden)
    np.savez_compressed(OUT/"synthetic-test.npz",**synthetic_test)
    st=synthetic_columns(bank,synthetic_test)
    report={"sources":sources,"models":models,"validation_trials":trials,"test":{},"synthetic_test":{},
            "categories":{},"candidate_sha256":sha(OUT/"candidate.json"),"units":"BB/100 dealt in live/archive tests; BB per sampled opportunity in synthetic test",
            "dataset":"NPZ boards indexed by case//100; cards = hero pair then opponent pair, phevaluator integer IDs. "
                      "template indexes train.csv from zero (data only); equity_units/1980 is exact uniform showdown equity. "
                      "gain is closing call minus replayed minimum raise, BB. Opponent and future actions are target-only.",
            "sufficient":{name:{"gram":g.tolist(),"rhs":v.tolist()} for name,(g,v) in (("real",real_stats),("synthetic",syn_stats))}}
    for k,m in models.items():
        report["test"][k]=score(test,5000,m)
        shift=fraction(feature_matrix(st),m)
        delta=shift*st["gain"]
        report["synthetic_test"][k]={"bb_per_case":interval(delta.reshape(-1,PER_BOARD).mean(axis=1)),
                                    "saved_bb":float(np.maximum(delta,0).sum()),"given_up_bb":float(-np.minimum(delta,0).sum())}
    for name,data in (("real_train",bank),("real_validation",valid),("real_test",test)):
        report["categories"][name]=describe(data)
    for name,d in (("synthetic_train",synthetic),("synthetic_test",synthetic_test)):
        report["categories"][name]=describe({"category":bank["category"][d["template"]],"gain":d["gain"]})
    report["files"]={p.name:sha(p) for p in [OUT/n for n in ("design.json","candidate.json","train.csv","validation.csv","test.csv","synthetic-train.npz","synthetic-test.npz")]}
    write_atomic(OUT/"report.json",report)
    print("Held-out mixed result",report["test"]["mixed"],flush=True)


if __name__=="__main__":
    train()
