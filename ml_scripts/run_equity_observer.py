"""Fit the action-conditioned range on settled history and run a fixed 1,000-deal measurement."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch

from evaluate_slumbot import SlumbotClient, play
from slumbot_equity_forecast import ACTION_TYPES, FORMAT, SHRINK, SAMPLES_PER_PAIR, EquityForecast, add_observations
from slumbot_turn_archive import FIT as ARCHIVE, TRIAL as PRIOR_TRIAL, write_atomic
from train_slumbot_pilot import read_hands
from train_turn_fold import EVAL, PARENT, reference, sha

ROOT = EVAL.parent
FIT = EVAL / "opponent-range-4200000"
TRIAL = EVAL / "equity-observer-4300000"
MODEL = FIT / "range.json"
SEED, N = 4300000, 1000


def read_jsonl(path):
    with path.open(encoding="utf8") as stream:
        yield from map(json.loads, stream)


def freeze(path, value):
    if path.exists():
        if json.loads(path.read_bytes()) != value:
            raise ValueError(f"Frozen file differs: {path}")
    else:
        write_atomic(path, value)


def fit():
    inventory = json.loads((ARCHIVE / "inventory.json").read_bytes())
    previous = json.loads((PRIOR_TRIAL / "summary.json").read_bytes())
    sources = [(r["path"], r["sha256"]) for r in inventory["sources"]]
    sources.append(((PRIOR_TRIAL / "hands.jsonl").relative_to(ROOT).as_posix(), previous["sha256"]["hands.jsonl"]))
    counts = defaultdict(dict)
    seen = set()
    for rel, digest in sources:
        path = ROOT / rel
        if sha(path) != digest:
            raise ValueError(f"Historical ledger changed: {rel}")
        for h in read_jsonl(path):
            seed = h["policy_seed"]
            if seed in seen or seed >= SEED:
                raise ValueError("Duplicate or future training hand")
            seen.add(seed)
            add_observations(counts, h)
    if len(seen) != inventory["hands"] + previous["hands"]:
        raise ValueError("Historical coverage mismatch")
    FIT.mkdir(exist_ok=True)
    freeze(MODEL, {"format": FORMAT, "action_types": list(ACTION_TYPES), "shrinkage": SHRINK,
                  "hands": len(seen), "source_sha256": dict(sources), "counts": counts})
    print(f"Frozen model, {len(seen)} hands and {sum(sum(sum(v) for v in t.values()) for t in counts.values())} opponent actions")


def protocol():
    return {"hands": N, "policy_seed_start": SEED, "parent_sha256": sha(PARENT), "range_sha256": sha(MODEL),
            "engine_sha256": sha(Path(__file__).with_name("slumbot_equity_forecast.py")),
            "design": "Server-assigned deals, frozen Raise-Control behaviour. Forecasts logged before acting on all streets.",
            "primary": "Range minus uniform three-class expected Brier score, decision-weighted across all streets; negative favours range.",
            "labels": "Revealed opponent holding, current board only. Exact remaining boards on flop/turn/river, 1024 independent simulated boards preflop.",
            "uncertainty": "Paired bootstrap of ten contiguous 100-deal blocks, 4000 draws, fixed seed 4300000; keep all decisions of a hand together.",
            "secondary": "Per-street errors, reliability, actual showdown-only subset, starting-hand and situation coverage.",
            "rewards": "Fold-relative chip EV for a call that closes betting. Open turn actions unlabelled. No changes to live policy.",
            "samples_per_opponent_pair_before_river": SAMPLES_PER_PAIR, "shrinkage": SHRINK}


def live():
    model = json.loads(MODEL.read_bytes())
    observer = EquityForecast(model)
    behaviour = reference()
    TRIAL.mkdir(exist_ok=True)
    freeze(TRIAL / "manifest.json", protocol())
    ledger = TRIAL / "hands.jsonl"
    prior = read_hands(ledger, N, 1, SEED)
    for h in prior:
        if any("showdown_forecast" not in d for d in h["decisions"]):
            raise ValueError("Cannot resume ledger lacking forecasts")
    client = SlumbotClient(.20)
    try:
        with ledger.open("a", encoding="utf8") as out:
            for i in range(len(prior), N):
                hand = play(client, behaviour, i + 1, SEED + i, observer)
                out.write(json.dumps(hand, allow_nan=False) + "\n")
                out.flush()
                if (i + 1) % 100 == 0:
                    print(f"{i + 1}/{N} hands", flush=True)
    finally:
        client.close()


def explain(number, ledger=None):
    hand = next((h for h in read_jsonl(ledger or TRIAL / "hands.jsonl") if h["hand"] == number), None)
    if hand is None:
        raise ValueError(f"Hand {number} has not settled")
    print(f"Hand {number} | {hand['position']} | {' '.join(hand['hole_cards'])}")
    if not hand["decisions"]:
        print("No action required.")
    for d, frame in zip(hand["decisions"], hand["server_frames"][:-1], strict=True):
        f = d["showdown_forecast"]
        p = f["slumbot"]
        print(f"{d['information_state']['street']:7} {' '.join(frame['board']) or '-':15} "
              f"pot {f['pot_bb']:6.1f} BB, call {f['call_bb']:6.1f} BB | "
              f"win uniform {f['uniform']['win']:.1%}, range {p['win']:.1%}, "
              f"tie {p['tie']:.1%}, equity {p['equity']:.1%} | {d['action_kind']}")
        print("        " + ", ".join(f"{k} {d['action_probabilities'][k]:.1%}" for k in d['information_state']['legal_actions']))
        if f["closing_call"]:
            print(f"        Estimated call minus fold {f['call_minus_fold_bb']:+.2f} BB")
        values = d.get("open_turn_values") or d.get("open_turn_forecast_only")
        if values:
            print(f"        Open turn vs fold: call {values['q_call']:+.2f} BB, minimum raise {values['q_raise']:+.2f} BB")
            print(f"        Reference raise {values['base_raise']:.1%}, candidate raise {values['candidate_raise']:.1%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["fit", "live", "audit", "explain"])
    parser.add_argument("--hand", type=int, default=1, help="Settled hand number to display with explain")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "fit":
        fit()
    elif args.command == "live":
        live()
    elif args.command == "explain":
        explain(args.hand)
    else:
        from audit_equity_observer import audit
        audit()
