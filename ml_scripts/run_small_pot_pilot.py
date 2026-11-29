"""Prospective 500-deal deployment of the frozen small-pot continuation policy."""

import argparse
import json
from pathlib import Path

import torch

from evaluate_slumbot import SlumbotClient, play
from register_small_turn import SPEC
from run_equity_observer import freeze
from run_turn_continuation import EVAL, HEAD, MODEL, PARENT, reference, sha
from small_pot_turn import load_continuation_head
from train_slumbot_pilot import read_hands

N, SEED = 500, 4800000
TRIAL = EVAL / "slumbot-small-pot-500-4800000"


def design():
    return {"hands": N, "first_seed": SEED, "deal_source": "Slumbot new_hand, anonymous server-dealt hands",
            "played": "Frozen small-pot candidate throughout; ordinary Raise-Control river actions.",
            "candidate": sha(SPEC), "uncalibrated": sha(HEAD), "raise_control": sha(PARENT), "range": sha(MODEL),
            "code": {n: sha(Path(__file__).with_name(n)) for n in
                     ("small_pot_turn.py", "turn_continuation_policy.py", "evaluate_slumbot.py")},
            "primary": "Realised net BB and BB/100 across all 500 hands.",
            "contrasts": "Augmented action-probability contrast versus the uncalibrated continuation and versus Raise-Control, "
                         "at the one eligible turn decision. All other deals contribute zero. Secondary estimates.",
            "interval": "Two-sided 95% t9 over ten consecutive 50-hand block rates.",
            "diagnostics": "Paired old and small forecast errors on observed supported small-pot calls; "
                           "negative-model-value river calls after a supported turn call. Fixed sample; no promotion."}


def live():
    TRIAL.mkdir(exist_ok=True)
    freeze(TRIAL / "manifest.json", design())
    ledger = TRIAL / "hands.jsonl"
    done = read_hands(ledger, N, 1, SEED)
    policy = load_continuation_head(reference(), SPEC, sha(PARENT), MODEL)
    client = SlumbotClient(.20)
    try:
        with ledger.open("a", encoding="utf8") as stream:
            for i in range(len(done), N):
                hand = play(client, policy, i + 1, SEED + i, policy.observer)
                stream.write(json.dumps(hand, allow_nan=False) + "\n")
                stream.flush()
                if (i+1) % 50 == 0:
                    print(f"{i+1}/{N} settled", flush=True)
    finally:
        client.close()


def export():
    import shutil
    from export_poker_research import PAPER
    from slumbot_turn_archive import write_atomic

    summary = json.loads((TRIAL / "summary.json").read_bytes())
    if summary["hands"] != N or json.loads((TRIAL / "manifest.json").read_bytes()) != design():
        raise ValueError("Pilot design or hand count differs")
    if any(sha(TRIAL / n) != digest for n, digest in summary["sha256"].items()):
        raise ValueError("Pilot inputs differ from replay")
    data = PAPER / "data"
    for n in ("hands", "cases", "river-followups"):
        shutil.copyfile(TRIAL / (n+".csv"), data / ("pilot500_"+n+".csv"))
    write_atomic(data / "pilot500.json", {"design": design(), "summary": summary})
    path = data / "provenance.json"
    provenance = json.loads(path.read_bytes())
    provenance["small_pot_pilot"] = {"distinct_previous": 52300, "fresh": N, "unique_total": 52300 + N}
    for name in (*summary["sha256"], "summary.json"):
        source = TRIAL / name
        provenance["sha256"][source.relative_to(EVAL.parent).as_posix()] = sha(source)
    write_atomic(path, provenance)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=("live", "audit", "export"))
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.command == "live":
        live()
    elif args.command == "export":
        export()
    else:
        from audit_small_pot_pilot import audit
        audit()
