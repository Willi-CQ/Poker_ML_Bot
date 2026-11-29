"""Reproduce the bankroll, river intervention and 100-block intervals from the portable ledgers."""

import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from raise_study import DATA, FOREST, INK, blocked, fmt, macro_file, read_csv, save, table


def rebuild():
    summary = json.loads((DATA/"river_consistency.json").read_bytes())
    protocol = json.loads((DATA/"river_consistency_manifest.json").read_bytes())
    for name in ("hands", "river", "blocks"):
        path = DATA/f"river_consistency_{name}.csv"
        if hashlib.sha256(path.read_bytes()).hexdigest() != summary["sha256"][name+".csv"]:
            raise ValueError(f"Unexpected portable {name} table")
    hands, cases, blocks = (read_csv(f"river_consistency_{name}.csv") for name in ("hands", "river", "blocks"))
    n = len(hands)
    assert n == protocol["hands"] == 10000 and len(blocks) == 100
    assert [int(h["seed"]) for h in hands] == list(range(protocol["first_policy_seed"], protocol["first_policy_seed"]+n))
    assert [int(h["hand"]) for h in hands] == list(range(1, n+1))
    cash = np.array([float(h["net_bb"]) for h in hands])
    block_bb = cash.reshape(100,100).sum(axis=1)
    np.testing.assert_allclose(block_bb, [float(b["bb100"]) for b in blocks])
    s = blocked(block_bb)
    np.testing.assert_allclose([s["estimate"], *s["ci"]], [summary["rate"]["bb100"], *summary["rate"]["ci95"]])
    curve = np.r_[0., cash.cumsum()]
    np.testing.assert_allclose((np.maximum.accumulate(curve)-curve).max(), summary["max_drawdown_bb"])
    effect = np.zeros(n)
    for c in cases:
        delta = float(c["candidate_call"])-float(c["base_call"])
        effect[int(c["hand"])-1] += delta*float(c["call_vs_fold_bb"])
    r = blocked(effect.reshape(100,100).sum(axis=1))
    np.testing.assert_allclose([r["estimate"], *r["ci"]], [summary["river"]["matched_vs_parent"]["bb100"],
                                                        *summary["river"]["matched_vs_parent"]["ci95"]])
    table("river-consistency-table.tex", "ConsistencyRows", [
        [label, fmt(v["estimate"], 2, True), fmt(v["ci"][0], 2, True), fmt(v["ci"][1], 2, True)]
        for label, v in (("Realised candidate", s), ("River shift versus parent", r))])
    values = {"Net": fmt(cash.sum(), 1, True), "Rate":fmt(s["estimate"],2,True),
              "Lo":fmt(s["ci"][0],2,True), "Hi":fmt(s["ci"][1],2,True), "Positive": str(int((block_bb>0).sum())),
              "Even": str(int((block_bb==0).sum())), "Draw": fmt(summary["max_drawdown_bb"], 1),
              "First": fmt(100*cash[:5000].mean(), 2, True), "Second": fmt(100*cash[5000:].mean(), 2, True),
              "Spots": str(len(cases)), "Calls": str(summary["river"]["actions"].get("call",0)),
              "Changed": str(summary["river"]["changed_decisions"]), "Mass": fmt(summary["river"]["expected_calls_removed"]),
              "BaseBrier": fmt(summary["river"]["base_brier"],4), "NewBrier": fmt(summary["river"]["candidate_brier"],4)}
    macro_file("river-consistency.tex", {"Cons"+k:v for k,v in values.items()})
    fig, ax = plt.subplots(figsize=(7., 2.4), layout="constrained")
    ax.plot(np.arange(n+1), curve, color=FOREST, lw=.8)
    ax.axhline(0, color=INK, lw=.7)
    ax.set(xlabel="Consecutive server deals", ylabel="Cumulative net BB", xlim=(0,n))
    save(fig, "river-consistency")


if __name__ == "__main__":
    rebuild()
