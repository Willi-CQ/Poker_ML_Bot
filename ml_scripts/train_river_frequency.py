"""Fit first-river-raise corrections with the empirical frequency of observed continuations."""

import csv
import gzip
import hashlib
import json
from pathlib import Path

from filelock import FileLock
import numpy as np
from phevaluator import evaluate_cards

from train_river_raise_curriculum import (FEATURES, OUT as PREVIOUS, SPLITS, category, columns, feature_matrix,
                                         fraction, generate, interval, made, score, simulated_gain, sufficient,
                                         synthetic_columns, write_csv)
from audit_slumbot_pipeline import terminal_payout
from river_raise_curriculum import eligible, line_context, public_cards_features
from run_equity_observer import freeze
from slumbot import BIG_BLIND, parse_action
from slumbot_equity_forecast import card_ids
from slumbot_turn_archive import write_atomic


EVAL = PREVIOUS.parent
ROOT = EVAL.parent
OUT = EVAL/"river-frequency-5700000"
TRIAL = EVAL/"river-frequency-confirmation-5800000"
SEED, N = 5800000, 3000
DESIGN = {
    "seed":5700000,"synthetic_cases":1000000,"cases_per_board":100,
    "sources":"42,300 inventoried hands, subsequent 10,500 archived hands through seed 4800000, "
              "and original 10,000 training hands. Include every first observed minimum river raise. "
              "Other sizes cannot supply the minimum-raise continuation.",
    "weighting":"Balance practice by category within made-hand tiers. Give each original live template "
                "equal total synthetic mass before the common public pot weight. Cover any missing template "
                "by assigning a surplus example from the same pair of strength tiers, repriced with its cards.",
    "selection":"Maximize the lower block interval on the prior 6000 validation hands over synthetic shares "
                "0.25/0.5/0.75 and ridge 0.002/0.02/0.2. Hold everything else at the original design. "
                "Same-hyperparameter controls use raw synthetic frequency and real hands only.",
    "historical":"5000 published supervised deals for a descriptive check only. Prior randomized sizing pilot excluded.",
    "primary":"3000 entirely new Slumbot hands from the fixed supervised minimum-raise parent, seed 5800000. "
              "Compare the sealed weighted policy with the previous mixed candidate on identical deals. "
              "Multiply the difference in flat fractions by exact closing-call minus observed continuation payout. "
              "Zero on deals with no first raise. Two-sided 95% t interval over 30 consecutive 100-hand blocks.",
    "secondary":"Compare against minimum, equal-grid raw-frequency fit and expanded real-only fit. Show price >=50 BB "
                "as a descriptive subgroup. Retain the reference unless the primary and gain vs minimum both have "
                "positive lower limits. These are one-decision changes, not an absolute winning-rate claim."}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def read_rows(path):
    with Path(path).open(encoding="utf8",newline="") as stream:
        rows = list(csv.DictReader(stream))
    return rows


def numeric(rows):
    return {k:np.asarray([float(r[k]) for r in rows]) for k in
            ("price","pot","opp_raise","button","aggression","equity","flush","paired","gain")} | {
                "hand":np.asarray([int(r["hand"]) for r in rows])}


def register():
    OUT.mkdir(exist_ok=True)
    freeze(OUT/"design.json", DESIGN)


def source_inventory():
    sources = list(json.loads((EVAL/"turn-priority-4000000/inventory.json").read_bytes())["sources"])
    for name in ("slumbot-turn-priority-4100000","equity-observer-4300000","turn-continuation-trial-4500000",
                 "turn-call-calibration-trial-4700000","slumbot-small-pot-500-4800000",SPLITS[0][1].name):
        directory = EVAL/name
        path = directory/("hands.jsonl" if (directory/"hands.jsonl").exists() else "hands-00001.jsonl.gz")
        summary = json.loads((directory/"summary.json").read_bytes())
        sources.append({"path":path.relative_to(ROOT).as_posix(),"rows":summary["hands"],
                        "first_seed":int(name.rsplit("-",1)[-1]),"sha256":summary["sha256"][path.name]})
    if sum(r["rows"] for r in sources)!=62800:
        raise ValueError("Training inventory differs from registration")
    return sources


def ledger(path):
    opener = gzip.open if path.suffix==".gz" else open
    with opener(path,"rt",encoding="utf8") as stream:
        yield from map(json.loads,stream)


def first_raise(hand, net):
    decision = next((d for d in hand["decisions"] if d["information_state"]["street"]=="river"
                     and d["action_kind"]=="raise"),None)
    if decision is None:
        return None
    frame = hand["server_frames"][decision["step"]]
    state = parse_action(frame["action"])
    if not eligible(state) or frame.get("bot_hole_cards") or frame["client_pos"]!=state.actor:
        raise ValueError("Invalid public first-raise state")
    if decision["wire_action"]!="b"+str(state.raise_bounds()[0]):
        return None
    final = hand["server_frames"][-1]
    end = parse_action(final["action"])
    hero,board,opponent = map(card_ids,(frame["hole_cards"],frame["board"],final["bot_hole_cards"]))
    if len(set(hero+board+opponent))!=9:
        raise ValueError("Inconsistent card reveal")
    context = {**line_context(state),**public_cards_features(hero,board)}
    opponent_rank = evaluate_cards(*opponent,*board)
    share = float(context["hero_rank"]<opponent_rank)+.5*(context["hero_rank"]==opponent_rank)
    flat = share*(context["pot"]+context["price"])-context["price"]
    played = (net+state.spent[state.actor])/BIG_BLIND
    reply = end.history[len(state.history)+1]
    if reply["position"]==hand["position"] or not final["action"].startswith(frame["action"]+decision["wire_action"]):
        raise ValueError("Invalid continuation after minimum raise")
    return {**context,"category":category(context),"seed":hand["policy_seed"],"hand":hand["hand"],
            "step":decision["step"],"history":frame["action"],"complete_history":final["action"],
            "hole":" ".join(frame["hole_cards"]),"board":" ".join(frame["board"]),
            "opponent":" ".join(final["bot_hole_cards"]),"opp_rank":opponent_rank,"reply":reply["action_kind"],
            "showdown":int(end.folded is None),"end_pot":end.pot/BIG_BLIND,
            "payment":(end.spent[state.actor]-state.spent[state.actor])/BIG_BLIND,
            "played":played,"flat":flat,"gain":flat-played}


def archive():
    rows, sources, boards, seen = [], source_inventory(), set(), set()
    for source in sources:
        path = ROOT/source["path"]
        if digest(path)!=source["sha256"]:
            raise ValueError(f"Archived ledger differs: {path}")
        count = cases = expensive = 0
        for count,h in enumerate(ledger(path),1):
            seed = h["policy_seed"]
            if seed!=source["first_seed"]+count-1 or seed in seen or seed>=5300000:
                raise ValueError("Duplicate seed or data outside training interval")
            seen.add(seed)
            net = terminal_payout(h)
            if net!=h["winnings_chips"] or net!=h["server_frames"][-1]["winnings"]:
                raise ValueError("Source chip settlement differs")
            if len(h["board"])==5:
                boards.add(tuple(sorted(card_ids(h["board"]))))
            case = first_raise(h,net)
            if case:
                cases += 1
                expensive += int(case["price"]>=50)
                rows.append({**case,"source":source["path"]})
        if count!=source["rows"]:
            raise ValueError("Source length differs")
        source.update(cases=cases,expensive=expensive)
    # Only public boards from validation/test are used to avoid card overlap.
    for _,directory,_,_ in SPLITS[1:]:
        for h in ledger(directory/"hands-00001.jsonl.gz"):
            if len(h["board"])==5:
                boards.add(tuple(sorted(card_ids(h["board"]))))
    with np.load(PREVIOUS/"synthetic-train.npz") as original, np.load(PREVIOUS/"synthetic-test.npz") as test:
        boards.update(tuple(map(int,b)) for data in (original,test) for b in data["boards"])
    write_csv(OUT/"templates.csv",rows)
    write_atomic(OUT/"sources.json",sources)
    print(f"{len(seen)} archived hands, {len(rows)} minimum raises, {sum(s['expensive'] for s in sources)} at 50+ BB",flush=True)
    return columns(rows),boards


def ensure_coverage(bank, data):
    ids = data["template"]
    counts = np.bincount(ids,minlength=len(bank["gain"]))
    groups = 4*made(bank["hero_rank"])+made(bank["opp_rank"])
    missing = np.flatnonzero(counts==0)
    for donor in missing:
        pool = np.flatnonzero((groups==groups[donor]) & (counts>1))
        if not len(pool):
            raise ValueError("No card case available in the missing donor's strength tiers")
        old = pool[np.argmax(counts[pool])]
        i = np.flatnonzero(ids==old)[-1]
        board = tuple(map(int,data["boards"][i//100]))
        h1,h2,v1,v2 = map(int,data["cards"][i])
        h,v = evaluate_cards(*board,h1,h2), evaluate_cards(*board,v1,v2)
        ids[i] = donor
        data["gain"][i] = simulated_gain(bank,donor,float(h<v)+.5*(h==v))
        counts[old] -= 1
        counts[donor] += 1
    return len(missing)


def donor_weights(ids, size):
    counts = np.bincount(ids,minlength=size)
    if len(counts)!=size or np.any(counts==0):
        raise ValueError("All observed donors must receive synthetic mass")
    return 1./counts[ids]


def weighted_stats(data, mass):
    x = feature_matrix(data)
    scale = 10+data["pot"]+data["price"]
    w = mass*np.clip(scale/40,.5,4)
    return x.T@(x*w[:,None])/w.sum(),x.T@(w*data["gain"]/scale)/w.sum()


def fit(real, synth, mix, ridge):
    gram, rhs = [(1-mix)*a+mix*b for a,b in zip(real,synth)]
    penalty = np.eye(len(rhs))*ridge
    penalty[0,0] = 0.
    return {"coef":np.linalg.solve(gram+penalty,rhs).tolist(),"ridge":ridge,"synthetic_weight":mix}


def contrasts(data,models,n):
    x = feature_matrix(data)
    shifts = {k:fraction(x,m) for k,m in models.items()}
    shifts["minimum"] = np.zeros(len(x))
    result = {}
    for name,other in (("weighted","previous"),("weighted","minimum"),("weighted","raw"),
                       ("weighted","real"),("raw","previous"),("previous","minimum")):
        delta = (shifts[name]-shifts[other])*data["gain"]
        blocks = np.bincount((data["hand"]-1)//100,weights=delta,minlength=n//100)
        result[name+"_vs_"+other] = interval(blocks)
    return result


def train():
    register()
    bank, boards = archive()
    old = json.loads((PREVIOUS/"candidate.json").read_bytes())
    for name in ("train.csv","validation.csv","test.csv","candidate.json"):
        if digest(PREVIOUS/name)!=json.loads((PREVIOUS/"report.json").read_bytes())["files"][name]:
            raise ValueError("Previously published model or data differ")
    old_rows = read_rows(PREVIOUS/"train.csv")
    original = {int(r["seed"]):float(r["gain"]) for r in old_rows}
    overlap = {int(s):float(g) for s,g in zip(bank["seed"],bank["gain"]) if s>=5100000}
    if original!=overlap:
        raise ValueError("Original 574 minimum-raise labels do not replay")
    data = generate(bank,DESIGN["synthetic_cases"],DESIGN["seed"],boards)
    reassigned = ensure_coverage(bank,data)
    np.savez_compressed(OUT/"practice.npz",**data)
    sims = synthetic_columns(bank,data)
    ids = data["template"]
    w = donor_weights(ids,len(bank["gain"]))
    np.testing.assert_allclose(np.bincount(ids,weights=w),1.,rtol=1e-10)
    live, raw, weighted = sufficient(bank),sufficient(sims),weighted_stats(sims,w)
    valid = numeric(read_rows(PREVIOUS/"validation.csv"))
    options = []
    for mix in (.25,.5,.75):
        for ridge in (.002,.02,.2):
            model = fit(live,weighted,mix,ridge)
            options.append({"model":model,"validation":score(valid,6000,model)})
    winner = max(options,key=lambda o:o["validation"]["ci"][0])["model"]
    mix,ridge = winner["synthetic_weight"],winner["ridge"]
    models = {"weighted":winner,"raw":fit(live,raw,mix,ridge),"real":fit(live,raw,0,ridge),"previous":old}
    files = {k:digest(OUT/k) for k in ("design.json","sources.json","templates.csv","practice.npz")}
    candidate = {**winner,"features":list(FEATURES),"format":old["format"],"parent_sha256":old["parent_sha256"],
                 "previous_sha256":digest(PREVIOUS/"candidate.json"),"validation_sha256":digest(PREVIOUS/"validation.csv"),
                 "method":"equal total synthetic mass per live template before public pot weights","training_files":files}
    freeze(OUT/"candidate.json",candidate)
    freeze(OUT/"controls.json",models)
    expensive = bank["price"]>=50
    report = {"registered_files":files,"candidate_sha256":digest(OUT/"candidate.json"),"controls_sha256":digest(OUT/"controls.json"),
              "source_deals":62800,"templates":len(expensive),"expensive":int(expensive.sum()),"practice":len(ids),
              "expensive_practice":int(expensive[ids].sum()),"expensive_weighted_share":float(w[expensive[ids]].sum()/w.sum()),
              "reassigned_for_coverage":reassigned,"options":options,
              "historical":contrasts(numeric(read_rows(PREVIOUS/"test.csv")),models,5000)}
    write_atomic(OUT/"fit.json",report)
    print("Sealed",report["candidate_sha256"],"synthetic share",mix,"ridge",ridge,flush=True)


if __name__=="__main__":
    register()
    with FileLock(str(OUT/"training.lock"),timeout=0):
        train()
