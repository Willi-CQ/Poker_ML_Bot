"""Build a hand-level census and decision labels for the frozen Slumbot archive."""

from collections import Counter
import csv
import hashlib
import json

from train_turn_fold import EVAL, PARENT, sha, turn_all_in_returns
from audit_slumbot_pipeline import terminal_payout
from slumbot import BIG_BLIND, POSITIONS, parse_action
from slumbot_call_fold import uniform_equity
from turn_pressure import cell

FIT = EVAL/"turn-priority-4000000"
TRIAL = EVAL/"slumbot-turn-priority-4100000"
ROOT = EVAL.parent
STREET_NAMES = ("preflop","flop","turn","river")
FIELDS = ("seed","run","ledger","line","hand","arm","parent","split","seat","outcome","net_bb","pot_bb","pot_band",
          "last_betting_street",*STREET_NAMES,"turn_category","turn_decisions","target_step")


def write_atomic(path, value):
    tmp=path.with_suffix(".partial")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf8")
    tmp.replace(path)


def inventory():
    sources=[]
    for f in sorted(EVAL.glob("slumbot-*/**/hands.jsonl")):
        if TRIAL in f.parents:
            continue
        with f.open("rb") as inp:
            first=json.loads(next(inp))
            count=1+sum(1 for _ in inp)
        sources.append({"path":f.relative_to(ROOT).as_posix(),"run":f.relative_to(EVAL).parts[0],
                        "rows":count,"first_seed":first["policy_seed"],"sha256":sha(f)})
    sources.sort(key=lambda s:(s["run"],s["first_seed"]))
    canonical={s["sha256"]:s["path"] for s in sources}
    aliases={}
    for path in sorted((ROOT/"dataset").rglob("hands.jsonl")):
        with path.open("rb") as inp:
            if "server_frames" not in json.loads(next(inp)):
                continue
        digest=sha(path)
        if digest not in canonical:
            raise ValueError(f"Unaccounted server transcript: {path}")
        aliases[path.relative_to(ROOT).as_posix()]=canonical[digest]
    return sources,aliases


def flow(hand, net):
    totals={s:[0.,0.] for s in STREET_NAMES}
    totals["preflop"]=[1.,.5]
    for a in hand["action_history"]:
        totals[a["street"]][POSITIONS.index(a["position"])]=a["bet_to"]/BIG_BLIND
    matched={s:min(v) for s,v in totals.items()}
    sign=(net>0)-(net<0)
    attributed={s:v*sign for s,v in matched.items()}
    if sum(attributed.values())!=net:
        raise ValueError("Matched street amounts do not reconcile")
    return matched,attributed


def multipliers(key):
    eq,expensive,facing_raise,is_raise=key
    if (eq,expensive,facing_raise,is_raise)==(1,1,1,1):
        return 4
    return 2 if facing_raise else 1


def turn_rows(h, net, matched, arm):
    turn=[]
    seen_response=False
    eq=None
    mask=matched["turn"]
    player=h["position"]
    for d,f in zip(h["decisions"],h["server_frames"][:-1],strict=True):
        if f.get("bot_hole_cards"):
            raise ValueError("Private opponent cards exposed at decision")
        if d["information_state"]["street"]!="turn":
            continue
        native=parse_action(f["action"])
        seat=native.actor
        if seat!=POSITIONS.index(player) or native.street!=2:
            raise ValueError("Mismatched public turn state")
        legal=native.legal_actions()
        m=d["action_kind"]
        if m not in legal: raise ValueError("Illegal recorded move")
        owed=(max(native.bets)-native.bets[seat])/BIG_BLIND
        pot=native.pot/BIG_BLIND
        invested=native.spent[seat]/BIG_BLIND
        facing="call" in legal
        prior=native.history[-1]["action_kind"] if native.history and native.history[-1]["street"]=="turn" else ""
        first=facing and not seen_response
        eligible=first and owed>=2.
        seen_response |= facing
        if eq is None:
            eq=uniform_equity(tuple(f["hole_cards"]),tuple(f["board"]))
        state=[eq,owed/(pot+owed) if facing else 0.,prior=="raise"]
        continuing=m in ("call","raise")
        key=cell(state,m) if facing and continuing else None
        target=eligible and continuing
        priority=multipliers(key) if target else None
        start=native.bets[seat]/BIG_BLIND
        after=(int(d["wire_action"][1:])/BIG_BLIND if m in ("raise","bet") else start+(owed if m=="call" else 0.))
        delta=min(after,mask)-min(start,mask)
        gain=-invested-net if facing and continuing else None
        train_gain=gain
        rivers=0
        if target:
            outcomes=turn_all_in_returns(h,f["board"])
            if outcomes:
                train_gain=-invested-sum(outcomes)/len(outcomes)
                rivers=len(outcomes)
        turn.append({"seed":h["policy_seed"],"step":d["step"],"arm":arm,"move":m,"state":state,"facing":facing,
                     "first_response":first,"eligible":eligible,"fit_action":target,"cell":key,"multiplier":priority,
                     "pot_bb":pot,"call_price_bb":owed,"sunk_bb":invested,"matched_payment_bb":delta,
                     "probabilities":d["action_probabilities"],"fold_gain_bb":gain,"training_gain_bb":train_gain,
                     "fold_reward":priority*train_gain if target else None,
                     "continue_reward":-priority*train_gain if target else None,"enumerated_rivers":rivers})
    if abs(sum(t["matched_payment_bb"] for t in turn)-mask)>1e-7:
        raise ValueError("Turn payments do not reconcile")
    return turn


def parent_arms():
    pairs={"slumbot-raise-control-3700000":("continued","candidate_sha256"),
           "slumbot-turn-fold-3900000":("starting","parent_sha256")}
    for run,(arm,field) in pairs.items():
        if json.loads((EVAL/run/"manifest.json").read_bytes())[field]!=sha(PARENT):
            raise ValueError("Unexpected incumbent lineage")
    return {k:v[0] for k,v in pairs.items()}


def category(turn,h):
    if not turn:
        return "turn_without_own_decision" if any(a["street"]=="turn" for a in h["action_history"]) else "no_turn_betting"
    first=next((s for s in turn if s["first_response"]),None)
    if not first:return "free_turn_only"
    if not first["eligible"]:return "price_under_2bb"
    return ("facing_raise_" if first["state"][2] else "facing_bet_")+first["move"]


def archive():
    FIT.mkdir(exist_ok=True)
    files,aliases=inventory()
    previous=FIT/"inventory.json"
    if previous.exists() and json.loads(previous.read_bytes())["sources"]!=files:
        raise ValueError("The frozen archive has changed; use a new study for new sources")
    exact=parent_arms()
    totals=Counter(); offsets=Counter(); tags=Counter(); splits=Counter()
    for s in files: totals[s["run"]]+=s["rows"]
    seen={}; prior_seed={}; actions=0; duplicates=0
    htmp=FIT/"hands.csv.partial"; dtmp=FIT/"turn-decisions.jsonl.partial"
    with htmp.open("w",encoding="utf8",newline="") as hc, dtmp.open("w",encoding="utf8") as dc:
        writer=csv.DictWriter(hc,fieldnames=FIELDS)
        writer.writeheader()
        for source in files:
            run=source["run"]
            with (ROOT/source["path"]).open("rb") as inp:
                for lineno,line in enumerate(inp,1):
                    h=json.loads(line)
                    seed=h["policy_seed"]
                    digest=hashlib.sha256(line.strip()).hexdigest()
                    if seed in seen:
                        if seen[seed]!=digest: raise ValueError(f"Conflicting server hand for seed {seed}")
                        duplicates+=1
                        continue
                    seen[seed]=digest
                    if seed<=prior_seed.get(run,-1):raise ValueError("Nonchronological source order")
                    prior_seed[run]=seed
                    i=offsets[run];offsets[run]+=1
                    split="train" if i<totals[run]*3//5 else "validation" if i<totals[run]*4//5 else "test"
                    net=terminal_payout(h)/BIG_BLIND
                    f=h["server_frames"][-1]
                    if net*BIG_BLIND!=h["winnings_chips"] or f["winnings"]!=h["winnings_chips"]:
                        raise ValueError("Server payout mismatch")
                    if len(f.get("bot_hole_cards",[]))!=2:raise ValueError("Missing settlement cards")
                    matched,street=flow(h,net)
                    p=2*sum(matched.values())
                    band="under20" if p<20 else "20to100" if p<100 else "100to200" if p<200 else "200to400" if p<400 else "400"
                    arm=h.get("policy_variant","single")
                    is_parent=exact.get(run)==arm
                    turn=turn_rows(h,net,matched,arm)
                    tag=category(turn,h)
                    first=next((d["step"] for d in turn if d["eligible"]),None)
                    writer.writerow({"seed":seed,"run":run,"ledger":source["path"],"line":lineno,"hand":h["hand"],"arm":arm,
                         "parent":int(is_parent),"split":split,"seat":h["position"],"outcome":"win" if net>0 else "loss" if net<0 else "tie",
                         "net_bb":net,"pot_bb":p,"pot_band":band,"last_betting_street":h["action_history"][-1]["street"],**street,
                         "turn_category":tag,"turn_decisions":len(turn),"target_step":first})
                    for d in turn:
                        dc.write(json.dumps({**d,"run":run,"parent":is_parent,"split":split},allow_nan=False)+"\n")
                    actions+=len(turn);tags[tag]+=1;splits[split]+=1
    htmp.replace(FIT/"hands.csv");dtmp.replace(FIT/"turn-decisions.jsonl")
    inv={"hands":len(seen),"turn_decisions":actions,"sources":files,"by_run":dict(offsets),"aliases":aliases,
         "duplicate_rows_within_sources":duplicates,"categories":dict(tags),"splits":dict(splits),
         "outputs":{n:sha(FIT/n) for n in ("hands.csv","turn-decisions.jsonl")}}
    write_atomic(previous,inv)
    print(json.dumps({k:inv[k] for k in ("hands","turn_decisions","categories","splits")}),flush=True)


if __name__=="__main__":
    archive()
