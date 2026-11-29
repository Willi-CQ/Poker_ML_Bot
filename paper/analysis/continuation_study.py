"""Refit the two action values and reconstruct the prospective one-decision policy comparison."""

from collections import Counter
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from raise_study import COPPER, DATA, FOREST, GEN, INK, blocked, fmt, macro_file, read_csv, save, table


def numbers(rows, key):
    return np.array([float(r[key]) for r in rows])


def predictors(rows):
    e = 2 * numbers(rows, "equity") - 1
    p, c, d = (numbers(rows, k) for k in ("pot", "price", "raise_payment"))
    size = np.log1p(p / 10)
    x = np.column_stack((np.ones(len(rows)), e, size, e * size, c / (p + c), numbers(rows, "opp_raise"),
                         numbers(rows, "button"), numbers(rows, "equity") - numbers(rows, "uniform")))
    eq = (1 + e) / 2
    return x, {"call": eq * (p + c) - c, "raise": eq * (p + 2 * d - c) - d}


def rebuild_scores(rows, model, verify=False):
    x, flat = predictors(rows)
    sunk = numbers(rows, "sunk")
    q = {k: np.clip(flat[k] + x @ model["coef"][k], sunk - 200, sunk + 200) for k in flat}
    shift = model["cap"] * np.minimum(numbers(rows, "base_call"), numbers(rows, "base_raise")) * np.tanh(
        (q["raise"] - q["call"]) / model["temperature_bb"])
    adjustment = np.zeros(len(rows))
    pure = np.zeros(len(rows))
    for a, sign in (("raise", 1), ("call", -1)):
        selected = np.array([r["move"] == a for r in rows])
        probability = numbers(rows, "b_" + a)
        y = numbers(rows, "y")
        adjustment[selected] += sign * (y[selected] - q[a][selected]) / probability[selected]
        pure[selected] += sign * y[selected] / probability[selected]
    dr = shift * (q["raise"] - q["call"] + adjustment)
    ipw = shift * pure
    if verify:
        for k, v in (("q_call", q["call"]), ("q_raise", q["raise"]), ("delta_raise", shift), ("dr_bb", dr), ("ipw_bb", ipw)):
            np.testing.assert_allclose(v, numbers(rows, k), atol=1e-7)
    return dr, ipw


def randomized_branches(rows, size, draws):
    blocks = np.zeros((size // 100, 4))
    for r in rows:
        a = r["move"]
        if a in ("call", "raise"):
            j = 0 if a == "raise" else 2
            blocks[(int(r["hand"]) - 1) // 100, j:j+2] += (float(r["y"]), 1)
    def contrast(t):
        return t[:, 0] / t[:, 1] - t[:, 2] / t[:, 3]
    sampled = blocks[draws].sum(axis=1)
    complete = sampled[(sampled[:, 1] > 0) & (sampled[:, 3] > 0)]
    total = blocks.sum(axis=0)
    if total[1] == 0 or total[3] == 0:
        return None
    return {"raise_minus_call_bb": float(contrast(total[None, :])[0]), "ci": np.quantile(contrast(complete), [.025, .975]).tolist()}


def rebuild():
    study = json.loads((DATA / "continuation_study.json").read_bytes())
    model, audit = study["model"], study["audit"]
    old, fresh, hands = (read_csv("continuation_" + k + ".csv") for k in ("history", "cases", "hands"))
    assert len(hands) == study["design"]["hands"] == 2000
    assert [int(r["seed"]) for r in hands] == list(range(4500000, 4502000))
    assert not ({r["seed"] for r in hands} & {r["seed"] for r in old})
    for a in ("call", "raise"):
        fit = [r for r in old if r["move"] == a and r["split"] == "train"]
        x, flat = predictors(fit)
        w = 1 / numbers(fit, "b_" + a)
        w /= w.mean()
        y = numbers(fit, "y") - flat[a]
        coef = np.linalg.solve(x.T @ (w[:, None] * x) + model["ridge"] * np.eye(x.shape[1]), x.T @ (w * y))
        np.testing.assert_allclose(coef, model["coef"][a], atol=1e-7)
    for split, check in study["historical_checks"].items():
        score, _ = rebuild_scores([r for r in old if r["split"] == split], model)
        np.testing.assert_allclose(100 * score.sum() / check["hands"], check["dr_bb100"])
    dr, ipw = rebuild_scores(fresh, model, verify=True)
    delta, inverse = np.zeros(len(hands)), np.zeros(len(hands))
    ix = numbers(fresh, "hand").astype(int) - 1
    assert len(set(ix)) == len(ix) and len(ix) == audit["cases"]
    delta[ix] = dr
    inverse[ix] = ipw
    np.testing.assert_allclose(delta, numbers(hands, "dr_bb"))
    np.testing.assert_allclose(inverse, numbers(hands, "ipw_bb"))
    cash = numbers(hands, "net_bb")
    stats = {k: blocked(v.reshape(-1, 100).mean(axis=1) * 100) for k, v in
             (("dr_bb", delta), ("ipw_bb", inverse), ("net_bb", cash))}
    for k, metric in stats.items():
        recorded = audit["metrics"][k]
        np.testing.assert_allclose([metric["estimate"], *metric["ci"]], [recorded["bb100"], *recorded["ci95"]])
    draws = np.random.default_rng(4500000).integers(20, size=(4000, 20))
    branch_contrast = randomized_branches(fresh, len(hands), draws)
    by_action = audit["branches"]
    replies = audit["raise_responses"]
    branches, calibration = [], {}
    for name in ("call", "raise"):
        group = [r for r in fresh if r["move"] == name]
        rec = by_action[name]
        assert len(group) == rec["n"]
        y = numbers(group, "y")
        np.testing.assert_allclose(y.mean(), rec["mean_fold_relative_bb"])
        rmse = float(np.mean((numbers(group, "q_" + name) - y)**2)**.5)
        _, flat = predictors(group)
        np.testing.assert_allclose([rmse, np.mean((flat[name] - y)**2)**.5], [rec["rmse_bb"], rec["checkdown_rmse_bb"]])
        residuals = y - numbers(group, "q_" + name)
        index = (numbers(group, "hand").astype(int) - 1) // 100
        counts = np.bincount(index, minlength=20)[draws].sum(axis=1)
        sums = np.bincount(index, weights=residuals, minlength=20)[draws].sum(axis=1)
        valid = counts > 0
        calibration[name] = {"mean_prediction": float(numbers(group, "q_" + name).mean()),
                             "observed_minus_prediction": float(residuals.mean()),
                             "ci": np.quantile(sums[valid] / counts[valid], [.025, .975]).tolist()}
        branches.append((name.title(), len(group), fmt(y.mean(), 2, True), sum(int(r["river_betting"]) for r in group),
                         fmt(rec["checkdown_rmse_bb"], 2), fmt(rmse, 2)))
    table("continuation-branches.tex", "ContinuationBranches", branches)
    reply_groups = {}
    for answer in ("fold", "call", "raise"):
        group = [r for r in fresh if r["move"] == "raise" and r["reply_to_raise"] == answer]
        reply_groups[answer] = {"n": len(group), "river": sum(int(r["river_betting"]) for r in group),
                                "sum_y": sum(float(r["y"]) for r in group)}
    table("continuation-replies.tex", "ContinuationReplies", [
        (a.title(), r["n"], r["river"], fmt(r["sum_y"], 1, True),
         fmt(r["sum_y"] / r["n"], 2, True) if r["n"] else "--") for a, r in reply_groups.items()])
    fixtures = read_csv("continuation_fixtures.csv")
    assert len(fixtures) == 256
    supported = [r for r in fixtures if r["eligible"] == "1"]
    positive = sum(float(r["candidate_raise"]) > float(r["base_raise"]) for r in supported)
    negative = sum(max(float(r["q_call_bb"]), float(r["q_raise_bb"])) < 0 for r in supported)
    below_fold = [r for r in fresh if max(float(r["q_call"]), float(r["q_raise"])) < 0]
    continued = [r for r in below_fold if r["move"] != "fold"]
    observed_below = sum(float(r["y"]) for r in continued)
    vals = {"ContinuationEligible": str(len(fresh)), "ContinuationVerified": fmt(audit["verified_decisions"], 0),
            "ContinuationEffect": fmt(stats["dr_bb"]["estimate"], 2, True),
            "ContinuationLo": fmt(stats["dr_bb"]["ci"][0], 2, True), "ContinuationHi": fmt(stats["dr_bb"]["ci"][1], 2, True),
            "ContinuationIPW": fmt(stats["ipw_bb"]["estimate"], 2, True), "ContinuationCash": fmt(stats["net_bb"]["estimate"], 2, True),
            "ContinuationSwitches": fmt(audit["expected_switches_vs_parent"], 2), "ContinuationFolds": str(by_action["fold"]["n"]),
            "ContinuationResponseFold": str(replies.get("fold", 0)), "ContinuationResponseCall": str(replies.get("call", 0)),
            "ContinuationResponseRaise": str(replies.get("raise", 0)), "ContinuationFixtureN": str(len(supported)),
            "ContinuationFixtureRaise": str(positive), "ContinuationBelowFold": str(negative),
            "ContinuationNegativeN": str(len(below_fold)), "ContinuationNegativePlayed": str(len(continued)),
            "ContinuationNegativeChips": fmt(observed_below, 1, True),
            "ContinuationCallPred": fmt(calibration["call"]["mean_prediction"], 2, True),
            "ContinuationCallBias": fmt(calibration["call"]["observed_minus_prediction"], 2, True),
            "ContinuationCallBiasLo": fmt(calibration["call"]["ci"][0], 2, True),
            "ContinuationCallBiasHi": fmt(calibration["call"]["ci"][1], 2, True)}
    if branch_contrast:
        vals.update(ContinuationContrast=fmt(branch_contrast["raise_minus_call_bb"], 2, True),
                    ContinuationContrastLo=fmt(branch_contrast["ci"][0], 2, True),
                    ContinuationContrastHi=fmt(branch_contrast["ci"][1], 2, True))
    macro_file("continuation-numbers.tex", vals)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.55), layout="constrained")
    for name, color, a in (("Call", FOREST, "call"), ("Minimum raise", COPPER, "raise")):
        outcomes = np.sort(numbers([r for r in fresh if r["move"] == a], "y"))
        axes[0].step(outcomes, np.arange(1, len(outcomes)+1) / len(outcomes), where="post", c=color, label=name)
    axes[0].axvline(0, color=INK, ls=":", lw=.8)
    axes[0].set(xlabel="Realised return vs folding (BB)", ylabel="Fraction of continuations")
    axes[0].legend(frameon=False, fontsize=7)
    for val, color, label in ((delta, FOREST, "Augmented"), (inverse, COPPER, "Inverse probability")):
        axes[1].plot(np.arange(len(hands)+1), np.r_[0., np.cumsum(val)], color=color, lw=1.2, label=label)
    axes[1].axhline(0, color=INK, ls=":", lw=.8)
    axes[1].set(xlabel="Consecutive fresh deals", ylabel="Estimated cumulative gain (BB)")
    axes[1].legend(frameon=False, fontsize=7)
    save(fig, "continuation-outcomes")
    pools = {}
    for label, lower, upper in (("under20", 0, 20), ("20to100", 20, 100), ("100plus", 100, np.inf)):
        group = [r for r in fresh if lower <= float(r["pot"]) < upper]
        pools[label] = {"counts": dict(Counter(r["move"] for r in group)),
                        "dr_contribution_bb100": sum(float(r["dr_bb"]) for r in group) * 100 / len(hands)}
    metrics = {"metrics": stats, "randomized_continuation_contrast": branch_contrast, "responses_to_raise": reply_groups,
               "calibration": calibration,
               "by_decision_pot": pools, "supported_fixtures": len(supported), "fixtures_more_raise": positive,
               "fixtures_both_estimates_below_fold": negative, "fresh_both_below_fold": len(below_fold),
               "fresh_both_below_continued": len(continued), "fresh_both_below_observed_bb": observed_below}
    (GEN / "continuation-metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    rebuild()
