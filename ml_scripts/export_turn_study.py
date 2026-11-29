"""Export the turn studies, including the separately frozen reference-arm shadow test."""

import csv
import json

from evaluate_slumbot import write_json
from export_poker_research import PAPER
from train_turn_fold import FIT, N, PARENT, SEED, TRIAL, interval, reference, sha
from turn_pressure import DIR, effect, load_pressure, spot

DATA = PAPER/"data"


def jsonl(path):
    with path.open(encoding="utf8") as f:
        yield from map(json.loads,f)


def export():
    fit = json.loads((FIT/"training.json").read_bytes())
    pressure = json.loads((DIR/"protocol.json").read_bytes())
    for folder, meta in ((FIT,fit),(DIR,pressure)):
        if sha(folder/"source-cases.jsonl")!=meta["cases_sha256"] or sha(folder/"candidate.pt")!=meta["candidate_sha256"]:
            raise ValueError("Fitted model or training cases differ from the archived experiment")
    plan = json.loads((TRIAL/"manifest.json").read_bytes())
    if (sha(TRIAL/"manifest.json")!=pressure["trial_manifest_sha256"] or sha(PARENT)!=pressure["parent_sha256"]
            or plan["parent_sha256"]!=sha(PARENT) or plan["candidate_sha256"]!=fit["candidate_sha256"]):
        raise ValueError("Trial lineage mismatch")
    source = {"fit":fit, "pressure":pressure, "fit_cases":list(jsonl(FIT/"source-cases.jsonl")),
              "pressure_cases":list(jsonl(DIR/"source-cases.jsonl"))}
    write_json(DATA/"turn_fit.json",source,"w")
    path = TRIAL/"summary.json"
    if not path.exists():
        return
    summary = json.loads(path.read_bytes())
    if summary["hands"] != N or any(sha(TRIAL/n)!=digest for n,digest in summary["sha256"].items()):
        raise ValueError("Turn trial incomplete or modified")
    table = load_pressure(reference(),DIR/"candidate.pt",sha(PARENT)).rates
    columns = ["hand","seed","arm","seat","split","net_bb","street","move","equity","pot_odds","vs_raise","p_call","p_raise","invested_bb",
               "raw_gain_bb","training_gain_bb","rivers","logged_paired_bb","logged_integrated_bb",
               "pressure_equity","pressure_odds","pressure_vs_raise","pressure_move","pressure_p_call","pressure_p_raise",
               "pressure_gain_bb","pressure_invested_bb","pressure_secondary_bb","pressure_mass"]
    shadow_blocks, block = [], []
    ref_count = reached = 0
    csv_tmp = DATA/"turn_hands.partial"
    shadow_tmp = TRIAL/"pressure-reference.partial"
    reached_raw = 0.
    with csv_tmp.open("w",encoding="utf8",newline="") as f, shadow_tmp.open("w",encoding="utf8") as shadow_file:
        w = csv.DictWriter(f,fieldnames=columns)
        w.writeheader()
        for i,(h,ft) in enumerate(zip(jsonl(TRIAL/"hands.jsonl"),jsonl(TRIAL/"finetuning.jsonl"),strict=True)):
            if not (h["policy_seed"]==ft["seed"]==SEED+i and h["hand"]==ft["hand"]==i+1):
                raise ValueError("Misaligned turn trial records")
            r = {"hand":i+1,"seed":ft["seed"],"arm":ft["policy_variant"],"seat":ft["position"],"split":ft["split"],
                 "net_bb":ft["net_bb"],"logged_paired_bb":ft["paired_gain_bb"],"logged_integrated_bb":ft["integrated_gain_bb"]}
            s,original = ft["turn_fold"],ft["raise_control"]
            if s:
                x=s["x"]
                r.update(street="turn",move=s["move"],equity=(x[1]+1)/2,pot_odds=(x[4]+1)/2,vs_raise=int(x[5]),
                         p_call=original["p_call"],p_raise=original["p_raise"],invested_bb=original["invested_bb"],raw_gain_bb=s["fold_gain_bb"],
                         training_gain_bb=s["training_gain_bb"],rivers=len(s["river_returns_bb"]))
            if ft["policy_variant"]=="starting":
                early = spot(h)
                delta,mass = effect(early,table)
                block.append(delta)
                ref_count+=1
                reached+=int(early is not None)
                reached_raw+=mass
                if early:
                    e,odds,raised=early["state"]
                    r.update(pressure_equity=e,pressure_odds=odds,pressure_vs_raise=int(raised),pressure_move=early["move"],
                             pressure_p_call=early["p_call"],pressure_p_raise=early["p_raise"],pressure_gain_bb=early["fold_gain_bb"],
                             pressure_invested_bb=early["invested_bb"])
                r.update(pressure_secondary_bb=delta,pressure_mass=mass)
                shadow_file.write(json.dumps({"hand":i+1,"seed":ft["seed"],"split":ft["split"],"net_bb":ft["net_bb"],
                                             "spot":early,"paired_gain_bb":delta,"expected_switch":mass})+"\n")
                if len(block)==250:
                    shadow_blocks.append(sum(block)*100/250)
                    block=[]
            w.writerow(r)
    if ref_count!=2500 or block or len(shadow_blocks)!=10:
        raise ValueError("Missing reference deals")
    csv_tmp.replace(DATA/"turn_hands.csv")
    shadow_tmp.replace(TRIAL/"pressure-reference.jsonl")
    diagnostic={"hands":ref_count,"reached":reached,"expected_switches":reached_raw,"paired":interval(shadow_blocks),
                "checkpoint_sha256":pressure["candidate_sha256"],"ledger_sha256":sha(TRIAL/"pressure-reference.jsonl"),
                "protocol_sha256":sha(DIR/"protocol.json")}
    write_json(TRIAL/"pressure-summary.json",diagnostic,"w")
    write_json(DATA/"turn_trial.json",{"design":plan,"result":summary,"pressure":diagnostic},"w")
    provenance = json.loads((DATA/"provenance.json").read_bytes())
    provenance["turn_trial_counts"] = {k:sum(counts.values()) for k,counts in summary["seats"].items()}
    provenance["turn_shadow_reference_subset"] = ref_count
    files = [FIT/f for f in ("training.json","candidate.pt","source-cases.jsonl")]
    files += [DIR/f for f in ("protocol.json","candidate.pt","source-cases.jsonl")]
    files += [TRIAL/f for f in (*summary["sha256"],"summary.json","pressure-summary.json","pressure-reference.jsonl")]
    files.append(DATA/"turn_ablation_protocol.json")
    provenance["sha256"].update({f.relative_to(PAPER.parent).as_posix():sha(f) for f in files})
    write_json(DATA/"provenance.json",provenance,"w")
    print(f"{N} fresh deals exported, {ref_count} reference-hand shadow scores",flush=True)


if __name__=="__main__":
    export()
