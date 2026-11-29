"""Rebuild decision-level calibration and the separate engine-reward shadow comparison."""

from collections import Counter
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from raise_study import COPPER, DATA, FOREST, GEN, INK, fmt, macro_file, read_csv, save, table

STREETS = ("preflop", "flop", "turn", "river")
CLASSES = ("win", "tie", "loss")


def interval(values, hand_ids, block_draws):
    if not len(hand_ids):
        return None
    block = (np.asarray(hand_ids, int) - 1) // 100
    counts = np.bincount(block, minlength=10)
    totals = np.bincount(block, weights=values, minlength=10)
    draws = counts[block_draws].sum(axis=1)
    with_data = draws > 0
    samples = totals[block_draws].sum(axis=1)[with_data] / draws[with_data]
    return {"mean": float(np.mean(values)), "ci": np.quantile(samples, [.025, .975]).tolist()}


def rebuild():
    data = json.loads((DATA / "equity_audit.json").read_bytes())
    head = data["reward_head"]
    synthetic = read_csv("equity_synthetic.csv")
    assert len(synthetic) == 1536
    splits = {s: {r["source_seed"] for r in synthetic if r["split"] == s} for s in ("train", "validation", "test")}
    assert not (splits["train"] & splits["test"] or splits["train"] & splits["validation"] or splits["test"] & splits["validation"])
    train = []
    for r in synthetic:
        if r["closing_call"] == "False":
            assert r["reward_call_bb"] == r["reward_fold_bb"] == ""
            continue
        pot = float(r["pot_bb"]) + float(r["call_bb"])
        gain = float(r["equity"]) * pot - float(r["call_bb"])
        np.testing.assert_allclose(gain, float(r["reward_call_bb"]))
        pc, pf = float(r["p_call"]), float(r["p_fold"])
        if r["split"] == "train" and min(pc, pf) > 0:
            edge = gain / pot
            train.append((edge, edge * np.log1p(pot / 10), np.log(pc / pf), pc + pf, gain))
    assert len(train) == head["fitted_nonzero_support"]
    e, z, logit, mass, gain = np.array(train).T
    x = np.column_stack((np.ones(len(e)), e, z))
    def cost(beta):
        increment = x @ beta
        q = expit(logit + increment)
        kl = q * increment + np.logaddexp(0, logit) - np.logaddexp(0, logit + increment)
        return np.mean(mass * (head["temperature_bb"] * kl - q * gain)) + head["l2"] * (beta @ beta)
    fit = minimize(cost, np.zeros(3), method="BFGS")
    np.testing.assert_allclose(fit.x, head["coef"], atol=1e-4)
    rows, hands = read_csv("equity_decisions.csv"), read_csv("equity_hands.csv")
    fixtures = read_csv("equity_class_fixtures.csv")
    classes = Counter(r["starting_class"] for r in hands)
    assert len({(r["starting_class"], r["street"]) for r in fixtures}) == len(fixtures) == 169 * 4
    assert all(int(r["live_deals"]) == classes[r["starting_class"]] for r in fixtures)
    assert len(hands) == 1000 and len(rows) == data["audit"]["verified_decisions"]
    assert [int(r["seed"]) for r in hands] == list(range(4300000, 4301000))
    hand_ids = np.array([int(r["hand"]) for r in rows])
    street = np.array([r["street"] for r in rows])
    labels = np.array([[float(r["label_" + k]) for k in CLASSES] for r in rows])
    draws = np.random.default_rng(4300000).integers(10, size=(4000, 10))
    predicted, losses = {}, {}
    reliability = []
    for model in ("uniform", "slumbot"):
        p = np.array([[float(r[model + "_" + k]) for k in CLASSES] for r in rows])
        np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-10)
        predicted[model] = p
        losses[model] = 1 + (p * p - 2 * p * labels).sum(axis=1)
        np.testing.assert_allclose(losses[model], [float(r[model + "_brier"]) for r in rows])
        for name in ("all", *STREETS):
            for i in range(5):
                mask = np.minimum(4, np.floor(5 * p[:, 0]).astype(int)) == i
                if name != "all":
                    mask &= street == name
                if mask.any():
                    obs = labels[mask].mean(axis=0)
                    estimate = p[mask].mean(axis=0)
                    reliability.append({"model": model, "street": name, "win_low": i / 5, "win_high": (i + 1) / 5,
                                        "decisions": int(mask.sum()), "predicted_win": estimate[0], "label_win": obs[0],
                                        "predicted_tie": estimate[1], "label_tie": obs[1]})
    stats = {}
    for name in ("all", *STREETS):
        mask = np.ones(len(rows), dtype=bool) if name == "all" else street == name
        delta = (losses["slumbot"] - losses["uniform"])[mask]
        group = interval(delta, hand_ids[mask], draws)
        group.update(n=int(mask.sum()), hands=len(np.unique(hand_ids[mask])),
                     uniform=float(losses["uniform"][mask].mean()), slumbot=float(losses["slumbot"][mask].mean()))
        check = data["audit"]["brier"][name]["difference"]
        np.testing.assert_allclose([group["mean"], *group["ci"]], [check["mean"], *check["ci95"]], atol=1e-9)
        stats[name] = group
    with (GEN / "equity-calibration.csv").open("w", newline="", encoding="utf8") as out:
        writer = csv.DictWriter(out, fieldnames=list(reliability[0]))
        writer.writeheader()
        writer.writerows(reliability)

    mask = np.array([bool(r["showdown_outcome"]) for r in rows])
    actual = np.array([[k == r["showdown_outcome"] for k in CLASSES] for r in rows], float)[mask]
    showdown_losses = {k: np.square(v[mask] - actual).sum(axis=1) for k, v in predicted.items()}
    showdowns = interval(showdown_losses["slumbot"] - showdown_losses["uniform"], hand_ids[mask], draws)
    cash = interval([100 * float(r["net_bb"]) for r in hands], np.arange(1, 1001), draws)
    seen = set()
    effects = np.zeros(len(hands))
    eligible = Counter()
    teacher_errors = Counter()
    local_cases = []
    for r in rows:
        if r["closing_call"] != "True":
            assert not r["call_minus_fold_bb"] and not r["oracle_call_minus_fold_bb"]
            continue
        pot, price = float(r["pot_bb"]), float(r["call_bb"])
        eq = float(r["slumbot_equity"])
        call, fold = float(r["p_call"]), float(r["p_fold"])
        g = eq * (pot + price) - price
        oracle = float(r["label_equity"]) * (pot + price) - price
        np.testing.assert_allclose([g, oracle], [float(r["call_minus_fold_bb"]), float(r["oracle_call_minus_fold_bb"])])
        teacher_errors["closing"] += 1
        teacher_errors["opposite_sign"] += g * oracle < 0
        number = int(r["hand"])
        if number in seen:
            continue
        seen.add(number)
        eligible[r["street"]] += 1
        edge = eq - price / (pot + price)
        x = np.array([1., edge, edge * np.log1p((pot + price) / 10.)])
        change = 0.
        if min(call, fold) > 0:
            change = (call + fold) * expit(np.log(call / fold) + x @ head["coef"]) - call
        effects[number - 1] = change * oracle
        local_cases.append({"hand": number, "step": int(r["step"]), "street": r["street"], "original_call": call,
                            "adjusted_call": call + change, "original_fold": fold, "adjusted_fold": fold - change,
                            "teacher_call_ev": g, "revealed_call_ev": oracle, "call_change": change,
                            "shadow_gain_bb": effects[number - 1]})
    shadow = interval(100 * effects, np.arange(1, 1001), draws)
    if local_cases:
        with (GEN / "equity-reward-advice.csv").open("w", newline="", encoding="utf8") as out:
            writer = csv.DictWriter(out, fieldnames=list(local_cases[0]))
            writer.writeheader()
            writer.writerows(local_cases)
    digest = {"brier": stats, "actual_showdown_subset": showdowns, "showdown_decisions": int(mask.sum()),
              "cash_bb100": cash, "shadow_bb100": shadow, "first_closing_by_street": eligible, "teacher": teacher_errors,
              "shadow_cases": local_cases, "calibration": reliability}
    path = GEN / "equity-metrics.json"
    path.write_text(json.dumps(digest, indent=2, allow_nan=False) + "\n", encoding="utf8")

    table("equity-streets.tex", "EquityStreets", [
        (name.capitalize(), g["n"], g["hands"], fmt(g["uniform"], 4), fmt(g["slumbot"], 4),
         fmt(g["mean"], 4, True), fmt(g["ci"][0], 4, True), fmt(g["ci"][1], 4, True))
        for name, g in stats.items()])
    first = next(r for r in rows if r["street"] == "turn" and r["call_bb"] != "0.0" and "raise" in r["legal"])
    event = data["audit"]
    macro_file("equity-numbers.tex", {
        "ForecastN": fmt(len(rows), 0), "ForecastHands": str(stats["all"]["hands"]), "ForecastClasses": str(event["unique_classes"]),
        "ForecastFocal": str(event["focal_reraises"]), "ForecastPrimary": fmt(stats["all"]["mean"], 4, True),
        "ForecastLo": fmt(stats["all"]["ci"][0], 4, True), "ForecastHi": fmt(stats["all"]["ci"][1], 4, True),
        "ForecastShowdowns": str(event["showdowns"]), "ForecastObserved": fmt(showdowns["mean"], 4, True),
        "ForecastClosing": str(event["closing_rows"]), "ForecastReached": str(len(seen)),
        "ForecastShadow": fmt(shadow["mean"], 2, True), "ForecastShadowLo": fmt(shadow["ci"][0], 2, True),
        "ForecastShadowHi": fmt(shadow["ci"][1], 2, True), "ForecastCash": fmt(cash["mean"], 2, True),
        "ForecastExample": first["hand"], "ForecastHero": first["hero"], "ForecastBoard": first["board"],
        "ForecastPrice": fmt(float(first["call_bb"]), 1), "ForecastPot": fmt(float(first["pot_bb"]), 1),
        "ForecastAction": first["move"], "ForecastUniform": fmt(100 * float(first["uniform_win"]), 1),
        "ForecastRange": fmt(100 * float(first["slumbot_win"]), 1), "ForecastTie": fmt(100 * float(first["slumbot_tie"]), 1)})
    fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.6), layout="constrained")
    for k, label, color in (("uniform", "Uniform", COPPER), ("slumbot", "Action range", FOREST)):
        g = [r for r in reliability if r["model"] == k and r["street"] == "all"]
        ax[0].plot([r["predicted_win"] for r in g], [r["label_win"] for r in g], marker="o", ms=4, c=color, label=label)
    ax[0].plot([0, 1], [0, 1], color=INK, ls=":", lw=.8)
    ax[0].set(xlabel="Predicted win probability", ylabel="Revealed-hand win frequency", xlim=(0, 1), ylim=(0, 1))
    ax[0].legend(frameon=False, fontsize=7)
    for i, s in enumerate(STREETS):
        g = stats[s]
        ax[1].plot(g["ci"], [i, i], color=FOREST)
        ax[1].scatter(g["mean"], i, color=FOREST, s=15)
    ax[1].set(yticks=range(4), yticklabels=[s.title() for s in STREETS], xlabel="Brier difference (range − uniform)")
    ax[1].invert_yaxis()
    ax[1].axvline(0, color=INK, ls=":", lw=.8)
    save(fig, "equity-calibration")


if __name__ == "__main__":
    rebuild()
