"""Refit both turn rules and price each proposed fold from portable research tables."""

from collections import Counter
import itertools
import json

import matplotlib.pyplot as plt
import numpy as np

from raise_study import COPPER, DATA, FOREST, GEN, INK, blocked, fmt, macro_file, read_csv, save, table


STREETS = ("preflop", "flop", "turn", "river")
ACTIONS = ("call", "raise")
CELLS = list(itertools.product(range(3), range(2), range(2), range(2)))
FOCUS = (1, 1, 1, 1)


def refit(archive, uniform):
    fit = archive["training"]
    design, counts, totals, weights = [], [], [], []
    samples = {(row["population"], tuple(row["cell"])): row for row in archive["cells"]}
    for key in CELLS:
        equity, price, raised, action = key
        design.append([1, equity == 0, equity == 2, price, raised, action, raised * action,
                       *[key == other for other in CELLS]])
        weights.append(1 if uniform or not raised else 4 if key == FOCUS else 2)
        entries = [samples.get((pop, key), {}) for pop in ("historical", "parent")]
        counts.append([entry.get("n", 0) for entry in entries])
        totals.append([entry.get("label_sum", 0) for entry in entries])
    x, w = np.array(design), np.array(weights)
    (historical, parent), (old_sum, parent_sum) = np.array(counts).T, np.array(totals).T
    gram = x.T @ ((w * historical)[:, None] * x)
    beta = np.linalg.solve(gram + fit["ridge"] * np.eye(len(gram)), x.T @ (w * old_sum))
    estimates = (w * parent_sum + fit["prior"] * (x @ beta)) / (w * parent + fit["prior"])
    rates = fit["cap"] * np.clip(estimates / fit["scale"], 0., 1.)
    rates[(parent < fit["min_support"]) | (np.array(CELLS)[:, 2] == 0)] = 0.
    model = fit["models"]["uniform" if uniform else "weighted"]
    np.testing.assert_allclose(rates, np.ravel(model["rates"]), atol=1e-10)
    return dict(zip(CELLS, rates, strict=True))


def historical(archive):
    inv, all_hands = archive["inventory"], archive["archive"]
    assert sum(inv["by_run"].values()) == sum(inv["categories"].values()) == all_hands["n"]
    assert sum(all_hands[s] for s in STREETS) == all_hands["net_bb"]
    for street in STREETS:
        assert sum(v[street] for v in archive["by_run"].values()) == all_hands[street]
    old = {key: blocked(values) for key, values in archive["incumbent_blocks"].items()}
    table("priority-archive.tex", "PriorityArchive", [
        (street.capitalize(), fmt(all_hands[street], 1, True),
         fmt(100 * all_hands[street] / all_hands["n"], 2, True), fmt(old[street]["estimate"], 2, True),
         *[fmt(bound, 2, True) for bound in old[street]["ci"]]) for street in STREETS])
    signs = archive["training_signs"]
    assert all(sum(signs[w].values()) == n for w, n in archive["training"]["training_examples"].items())
    descriptions = {"no_turn_betting": "No turn betting", "free_turn_only": "Only free decisions",
                    "price_under_2bb": "Call price below 2 BB", "facing_bet_fold": "Facing a bet, fold",
                    "facing_bet_call": "Facing a bet, call", "facing_bet_raise": "Facing a bet, raise",
                    "facing_raise_fold": "Facing a raise, fold", "facing_raise_call": "Facing a raise, call",
                    "facing_raise_raise": "Facing a raise, re-raise"}
    categories = archive["by_hand_category"]
    if set(descriptions) != set(categories):
        raise ValueError("Missing description for an observed turn category")
    table("priority-categories.tex", "PriorityCategories", [
        (description, fmt(categories[k]["n"], 0), fmt(categories[k]["turn"], 1, True),
         fmt(categories[k]["net_bb"], 1, True)) for k, description in descriptions.items()])
    labels = {"4": "Focal expensive re-raise", "2": "Other call or re-raise facing a raise",
              "1": "Call or raise facing an initial bet"}
    table("priority-training.tex", "PriorityTraining", [
        (name, weight, fmt(sum(signs[weight].values()), 0), fmt(signs[weight]["fold_better"], 0),
         fmt(signs[weight]["continue_better"], 0)) for weight, name in labels.items()])
    cells = read_csv("priority_cells.csv")
    assert len(cells) == 24 * 3
    for count in archive["example_counts"]:
        subset = [r for r in cells if int(r["multiplier"]) == count["weight"] and r["split"] == count["split"]]
        assert sum(int(r["continuations"]) for r in subset) == count["n"]
    for row in cells:
        assert float(row["gross_saved_bb"]) - float(row["gross_sacrificed_bb"]) == float(row["net_fold_advantage_bb"])
    return old


def fresh_scores(rows, rates):
    scores, mass, focal = [], [], []
    signs = Counter()
    for row in rows:
        delta = expected = focal_delta = 0.
        if row["move"]:
            equity = float(row["equity"])
            state = (int(equity >= .35) + int(equity >= .60), int(float(row["odds"]) >= .25 - 1e-9),
                     int(row["vs_raise"]))
            q = {a: rates[(*state, i)] for i, a in enumerate(ACTIONS)}
            expected = sum(q[a] * float(row["p_" + a]) for a in ACTIONS)
            move = row["move"]
            if move in ACTIONS:
                g = float(row["fold_gain_bb"])
                delta = q[move] * g
                if (*state, int(move == "raise")) == FOCUS:
                    focal_delta = delta
                    signs["better" if g > 0 else "worse" if g < 0 else "equal"] += 1
            elif row["fold_gain_bb"]:
                raise ValueError("An observed fold has no observed continuation return")
        scores.append(delta)
        mass.append(expected)
        focal.append(focal_delta)
    return np.array(scores), np.array(mass), focal, signs


def figures(rows, effects):
    fig, ax = plt.subplots(figsize=(7.5, 2.55), layout="constrained")
    for key, name, color, style in (("weighted", "Priority weights", FOREST, "-"),
                                     ("uniform", "Unit weights", COPPER, "--")):
        ax.plot(np.arange(len(rows) + 1), np.r_[0., np.cumsum(effects[key])], label=name,
                ls=style, c=color, lw=1.5)
    ax.axhline(0, lw=.65, color=INK)
    ax.set(xlabel="Consecutive fresh Slumbot deals", ylabel="Paired chip difference (BB)", xlim=(0, len(rows)))
    ax.legend(frameon=False, ncols=2, fontsize=8)
    ax.grid(axis="y", alpha=.16)
    save(fig, "priority-path")


def interpretation(stats):
    lo, hi = stats["weighted"]["ci"]
    if lo > 0:
        primary = "The paired interval places the weighted rule above its parent over this sample."
    elif hi < 0:
        primary = "The paired interval favours keeping the parent over deploying the weighted rule."
    else:
        primary = "The paired interval allows both a chip loss and a gain from deploying the weighted rule."
    lo, hi = stats["weighting"]["ci"]
    if lo > 0:
        weighting = "The separate comparison favours the extra training weight over unit weighting."
    elif hi < 0:
        weighting = "Unit weighting performs better in the separate paired comparison."
    else:
        weighting = "The extra value of the 4/2/1 weights remains uncertain on these deals."
    return primary + " " + weighting


def focal_review(rows, hands):
    groups = {}
    labels = ("Below 20", "20 to below 100", "100 or more")
    for phase in ("archive", "confirmation"):
        subset = [r for r in rows if r["phase"] == phase]
        assert len({r["seed"] for r in subset}) == len(subset)
        if phase == "confirmation":
            assert sum(int(r["used_in_current_fit"]) for r in subset) == 0
            for r in subset:
                deal = hands[int(r["hand"]) - 1]
                assert deal["seed"] == r["seed"] and deal["move"] == "raise" and deal["vs_raise"] == "1"
                assert float(deal["fold_gain_bb"]) == float(r["fold_gain_bb"])
        for label, (low, high) in zip(labels, ((0, 20), (20, 100), (100, np.inf)), strict=True):
            cases = [float(r["fold_gain_bb"]) for r in subset if low <= float(r["pot_bb"]) < high]
            groups[phase, label] = {"n": len(cases), "net": sum(cases),
                                    "saved": sum(max(0., g) for g in cases), "sacrificed": sum(max(0., -g) for g in cases)}
    table("priority-focus.tex", "PriorityFocus", [
        (label, groups["archive", label]["n"], fmt(groups["archive", label]["net"], 1, True),
         groups["confirmation", label]["n"], fmt(groups["confirmation", label]["saved"], 1),
         fmt(groups["confirmation", label]["sacrificed"], 1), fmt(groups["confirmation", label]["net"], 1, True))
        for label in labels])
    return {phase: {label: groups[phase, label] for label in labels} for phase in ("archive", "confirmation")}


def compute():
    archive = json.loads((DATA / "priority_archive.json").read_bytes())
    old = historical(archive)
    rates = {k: refit(archive, k == "uniform") for k in ("weighted", "uniform")}
    if not (DATA / "priority_trial.json").is_file():
        return
    trial = json.loads((DATA / "priority_trial.json").read_bytes())
    plan, out = trial["design"], trial["result"]
    rows = read_csv("priority_hands.csv")
    assert len(rows) == plan["hands"] == out["hands"] == 5000
    assert all((int(r["seed"]), int(r["hand"])) == (plan["seed"] + i, i + 1) for i, r in enumerate(rows))
    assert all(float(r["net_bb"]) == sum(float(r[s]) for s in STREETS) for r in rows)
    effects = {key: np.array([float(r[field]) for r in rows]) for key, field in
               (("parent", "net_bb"), ("preflop", "preflop"), ("turn", "turn"))}
    for k in rates:
        effects[k], mass, focal, signs = fresh_scores(rows, rates[k])
        np.testing.assert_allclose(effects[k], [float(r[k + "_gain_bb"]) for r in rows], atol=1e-9)
        np.testing.assert_allclose(mass, [float(r[k + "_mass"]) for r in rows], atol=1e-9)
        np.testing.assert_allclose(mass.sum(), out["expected_switches"][k])
        if k == "weighted":
            effects["focal"] = np.array(focal)
    effects["weighted_absolute"] = effects["parent"] + effects["weighted"]
    effects["weighting"] = effects["weighted"] - effects["uniform"]
    stats = {k: blocked(v.reshape(-1, plan["block"]).mean(axis=1) * 100) for k, v in effects.items()}
    for key, metric in stats.items():
        reference = out["metrics"][key]
        for computed, recorded in (("blocks", "block_rates"), ("estimate", "bb100"), ("ci", "ci95")):
            np.testing.assert_allclose(metric[computed], reference[recorded], atol=1e-8)
    preflop_sources = {}
    for last in (True, False):
        name = "preflop_last" if last else "later_betting"
        subset = [r for r in rows if (r["last_betting_street"] == "preflop") == last]
        preflop_sources[name] = {"hands": len(subset), "preflop": sum(float(r["preflop"]) for r in subset)}
    assert sum(v["preflop"] for v in preflop_sources.values()) == effects["preflop"].sum()
    table("priority-results.tex", "PriorityResults", [
        (label, fmt(stats[k]["estimate"], 2, True), *[fmt(value, 2, True) for value in stats[k]["ci"]])
        for k, label in (("weighted", "Weighted minus parent"), ("uniform", "Unit weights minus parent"),
                         ("weighting", "Weighted minus unit weights"), ("focal", "Focal contribution to weighted effect"),
                         ("parent", "Parent, actual settlement"), ("weighted_absolute", "Weighted, estimated settlement"),
                         ("preflop", "Parent, preflop allocation"), ("turn", "Parent, turn allocation"))])
    macro_file("priority-numbers.tex", {
        "PriorityLift": fmt(stats["weighted"]["estimate"], 2, True),
        "PriorityLo": fmt(stats["weighted"]["ci"][0], 2, True), "PriorityHi": fmt(stats["weighted"]["ci"][1], 2, True),
        "PrioritySwitch": fmt(out["expected_switches"]["weighted"], 2), "PriorityVerified": fmt(out["verified_decisions"], 0),
        "PriorityEarlyBB": fmt(preflop_sources["preflop_last"]["preflop"], 1, True),
        "PriorityLaterBB": fmt(preflop_sources["later_betting"]["preflop"], 1, True),
        "PriorityInterpretation": interpretation(stats),
        "PriorityFocalBetter": str(signs["better"]), "PriorityFocalWorse": str(signs["worse"]),
        "PriorityFocalEqual": str(signs["equal"])})
    figures(rows, effects)
    focus = focal_review(read_csv("priority_focus.csv"), rows)
    (GEN / "priority-metrics.json").write_text(json.dumps({"historical_parent": old, "metrics": stats, "preflop_sources": preflop_sources,
                                                "focus_outcomes": signs, "focus_by_pot": focus}, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    compute()
