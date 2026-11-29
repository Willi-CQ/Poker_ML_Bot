"""Refit the two river calibrations and reproduce their held-out comparisons."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from raise_study import DATA, FOREST, INK, fmt, read_csv, save, table
from river_call_reward import arrays, compare, fit, leave_one_run_out, score_cases


def rebuild():
    rows = read_csv("river_reward_cases.csv")
    report = json.loads((DATA / "river_reward.json").read_bytes())
    groups = {s: [r for r in rows if r["split"] == s] for s in report["splits"]}
    train = arrays(groups["train"])
    coef = {"weighted": fit(*train), "unit": fit(*train, extra_reward=0.)}
    for name in coef:
        np.testing.assert_allclose(coef[name], report["coef"][name], atol=1e-7)
    for r, scored in zip(rows, score_cases(rows, coef["weighted"]), strict=True):
        for key, value in scored.items():
            np.testing.assert_allclose(float(r[key]), value, atol=1e-7)
    lines = []
    for split, cases in groups.items():
        expected = report["splits"][split]
        result = compare(cases, expected["deals"], coef)
        delta = result["models"]["weighted"]["vs_logged_policy_bb100"]
        np.testing.assert_allclose(delta["ci95"], expected["models"]["weighted"]["vs_logged_policy_bb100"]["ci95"])
        models = result["models"]
        lines.append([split.title(), result["deals"], len(cases),
                      *[fmt(models[k]["brier"], 4) for k in ("range", "unit", "weighted")],
                      fmt(delta["mean"], 2, True)])
    table("river-reward.tex", "RiverRewardRows", lines)
    cross = leave_one_run_out(rows, report["source_ledgers"])
    fig, ax = plt.subplots(figsize=(6.6, 1.8), layout="constrained")
    for i, (name, r) in enumerate(cross.items()):
        gain = r["brier_gain_vs_range"]
        np.testing.assert_allclose(gain["ci95"], report["leave_one_run_out"][name]["brier_gain_vs_range"]["ci95"])
        lo, hi = gain["ci95"]
        ax.plot([lo, hi], [i, i], color=FOREST)
        ax.plot(gain["mean"], i, "o", color=FOREST)
    ax.axvline(0, color=INK, lw=.8)
    ax.set_yticks(range(len(cross)), ["Observer", "Continuation", "Call calibration", "Small-pot pilot"])
    ax.invert_yaxis()
    ax.set_xlabel("Brier reduction versus the frozen range (higher is better)")
    save(fig, "river-reward")


if __name__ == "__main__":
    rebuild()
