"""Replay the candidate's consistency trial and reconcile chip and forecast results."""

from collections import Counter
import json
import shutil

import numpy as np
import torch

from audit_equity_observer import csv_table
from audit_slumbot_pipeline import terminal_payout, verify_policy
from export_poker_research import PAPER
from river_call_policy import called_turn
from river_call_reward import OUTCOMES, calibrated, reduction
from run_river_consistency import BLOCK, HEAD, MODEL, N, PARENT, SEED, TRIAL, protocol, records
from slumbot import BIG_BLIND, POSITIONS, parse_action, to_wire_action
from slumbot_equity_forecast import card_ids, result
from slumbot_turn_archive import write_atomic
from train_raise_control import interval
from train_river_call_reward import load_river_policy, reference, sha


def river_case(hand, decision, frame, policy):
    state = parse_action(frame["action"])
    forecast = policy.observer.predict(state, frame["hole_cards"], frame["board"])
    prior = np.array([forecast["slumbot"][k] for k in OUTCOMES])
    price, pot = forecast["call_bb"], forecast["pot_bb"]
    p = calibrated(prior, price, policy.coef)
    logged = decision["river_call_forecast"]
    base_call = logged["base_call"]
    call = base_call * (1. - reduction(p, pot, price))
    np.testing.assert_allclose([*p, forecast["slumbot"]["equity"], p[0]+p[1]/2, price/(pot+price), call, call],
                               [*(logged[k] for k in OUTCOMES), logged["base_equity"], logged["equity"],
                                logged["break_even_equity"], logged["candidate_call"], decision["action_probabilities"]["call"]],
                               atol=1e-6, rtol=0)
    opponent = hand["server_frames"][-1]["bot_hole_cards"]
    hero, other, board = map(card_ids, (frame["hole_cards"], opponent, frame["board"]))
    if len(set(hero + other + board)) != 9 or frame.get("bot_hole_cards"):
        raise ValueError("Invalid river reveal or public frame")
    y = result(hero, other, board)
    payoff = (1. - y/2) * (pot + price) - price
    if decision["action_kind"] == "call":
        assert abs(payoff - (hand["winnings_chips"]+state.spent[state.actor])/BIG_BLIND) < 1e-8
    target = np.eye(3)[y]
    return {"hand": hand["hand"], "step": decision["step"], "history": frame["action"],
            "action": decision["action_kind"], "pot_bb": pot, "price_bb": price,
            "base_call": base_call, "candidate_call": float(call), "mass_removed": float(base_call-call),
            **{k: float(v) for k, v in zip(OUTCOMES, p, strict=True)}, "target": OUTCOMES[y],
            "base_brier": float(np.sum((prior-target)**2)), "candidate_brier": float(np.sum((p-target)**2)),
            "call_vs_fold_bb": payoff, "vs_parent_bb": float((call-base_call)*payoff)}


def statistics(hands, cases):
    cash = np.array([h["net_bb"] for h in hands])
    offsets = np.zeros(len(hands))
    for r in cases:
        offsets[r["hand"]-1] += r["vs_parent_bb"]
    bankroll = np.r_[0, cash.cumsum()]
    drawdowns = np.maximum.accumulate(bankroll) - bankroll
    trough = int(drawdowns.argmax())
    peak = int(bankroll[:trough+1].argmax())
    blocks = []
    for i in range(0, len(hands), BLOCK):
        values = cash[i:i+BLOCK]
        blocks.append({"block": i//BLOCK+1, "first_hand": i+1, "last_hand": i+BLOCK,
                       "net_bb": float(values.sum()), "bb100": float(100*values.mean()),
                       "vs_parent_bb100": float(100*offsets[i:i+BLOCK].mean())})
    rates = np.array([b["bb100"] for b in blocks])
    summary = {"hands": len(hands), "decisions": sum(h["decisions"] for h in hands),
               "wins": int((cash>0).sum()), "losses": int((cash<0).sum()), "ties": int((cash==0).sum()),
               "net_bb": float(cash.sum()), "rate": interval(rates),
               "positive_blocks": int((rates>0).sum()), "negative_blocks": int((rates<0).sum()),
               "even_blocks": int((rates==0).sum()), "best_block": blocks[int(rates.argmax())],
               "worst_block": blocks[int(rates.argmin())], "max_drawdown_bb": float(drawdowns[trough]),
               "drawdown_peak_hand": peak, "drawdown_trough_hand": trough,
               "halves_bb100": [float(100*half.mean()) for half in np.array_split(cash, 2)], "seats": {}}
    for seat in POSITIONS:
        group = [h["net_bb"] for h in hands if h["seat"] == seat]
        summary["seats"][seat] = {"hands": len(group), "net_bb": sum(group), "bb100": 100*np.mean(group)}
    summary["river"] = {"eligible_decisions": len(cases), "eligible_hands": len({c["hand"] for c in cases}),
                        "actions": dict(Counter(c["action"] for c in cases)),
                        "changed_decisions": sum(c["mass_removed"]>0 for c in cases),
                        "expected_calls_removed": sum(c["mass_removed"] for c in cases),
                        "base_brier": float(np.mean([c["base_brier"] for c in cases])) if cases else None,
                        "candidate_brier": float(np.mean([c["candidate_brier"] for c in cases])) if cases else None,
                        "matched_vs_parent": interval([b["vs_parent_bb100"] for b in blocks])}
    if cases:
        ids = [(c["hand"]-1)//BLOCK for c in cases]
        counts = np.bincount(ids, minlength=len(blocks))
        gains = np.bincount(ids, weights=[c["base_brier"]-c["candidate_brier"] for c in cases], minlength=len(blocks))
        gain = float(gains.sum()/counts.sum())
        # Cluster-linearized ratio: each eligible decision receives equal weight across all blocks.
        linearized = gain + (gains - gain*counts)/counts.mean()
        summary["river"]["brier_reduction"] = {"mean": gain, "ci95": interval(linearized)["ci95"]}
    return summary, blocks


@torch.inference_mode()
def audit():
    if json.loads((TRIAL/"manifest.json").read_bytes()) != protocol():
        raise ValueError("Trial registration differs from the frozen model")
    policy = load_river_policy(reference(), HEAD, sha(PARENT), MODEL)
    hands, cases = [], []
    for i, hand in enumerate(records(TRIAL), 1):
        terminal = hand["server_frames"][-1]
        if (hand["hand"], hand["policy_seed"]) != (i, SEED+i-1) or i>N:
            raise ValueError("Unexpected hand or duplicate seed")
        if terminal_payout(hand) != hand["winnings_chips"] or terminal["winnings"] != hand["winnings_chips"]:
            raise ValueError(f"Incorrect payout on hand {i}")
        n = verify_policy([hand], policy)
        for step, (d, f, nxt) in enumerate(zip(hand["decisions"], hand["server_frames"][:-1], hand["server_frames"][1:], strict=True)):
            state = parse_action(f["action"])
            wire = to_wire_action(state, d["action_kind"])
            eligible = state.street == 3 and "call" in state.legal_actions() and called_turn(state.history, hand["position"])
            if (d["step"] != step or d["wire_action"] != wire or not nxt["action"].startswith(f["action"]+wire)
                    or f.get("bot_hole_cards") or eligible != ("river_call_forecast" in d)):
                raise ValueError(f"Transcript mismatch at hand {i}, step {step}")
            if eligible:
                cases.append(river_case(hand, d, f, policy))
        hands.append({"hand": i, "seed": hand["policy_seed"], "seat": hand["position"], "decisions": n,
                      "net_bb": hand["winnings_chips"]/BIG_BLIND})
    if len(hands) != N:
        raise ValueError(f"Only {len(hands)}/{N} hands settled")
    summary, blocks = statistics(hands, cases)
    for name, rows in (("hands", hands), ("blocks", blocks), ("river", cases)):
        if rows:
            csv_table(TRIAL/(name+".csv"), list(rows[0]), rows)
    summary["sha256"] = {f.name: sha(f) for f in sorted(TRIAL.iterdir())
                         if f.is_file() and (f.suffix in {".gz", ".csv", ".jsonl"} or f.name=="manifest.json")}
    write_atomic(TRIAL/"summary.json", summary)
    for name in ("hands.csv", "blocks.csv", "river.csv", "manifest.json", "summary.json"):
        source = TRIAL/name
        target = "river_consistency.json" if name == "summary.json" else "river_consistency_"+name
        shutil.copyfile(source, PAPER/"data"/target)
    path = PAPER/"data/provenance.json"
    provenance = json.loads(path.read_bytes())
    provenance["river_consistency"] = {"fresh": N, "prior_smoke_hand_excluded": 1,
        "unique_research_deals": provenance["river_call_reward"]["unique_total"]+N}
    for filename in (*summary["sha256"], "summary.json"):
        source = TRIAL/filename
        provenance["sha256"][source.relative_to(TRIAL.parent.parent).as_posix()] = sha(source)
    write_atomic(path, provenance)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(1)
    audit()
