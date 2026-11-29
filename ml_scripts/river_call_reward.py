"""Price-weighted calibration of public river showdown forecasts."""

import numpy as np
from scipy.optimize import minimize


FORMAT = "turn-call-river-brier-v1"
PRICE_SCALE_BB = 50.
EXTRA_REWARD = 3.
RIDGE = .01
CALL_REDUCTION_CAP = .5
OUTCOMES = ("win", "tie", "loss")
TILT = np.array([.5, 0., -.5])


def price_feature(price_bb):
    return np.minimum(np.asarray(price_bb) / PRICE_SCALE_BB, 1.)


def calibrated(prior, price_bb, coef):
    """Tilt the frozen distribution while preserving every impossible outcome."""
    tilt = coef[0] + coef[1] * price_feature(price_bb)
    mass = np.asarray(prior) * np.exp(tilt[..., None] * TILT)
    return mass / mass.sum(axis=-1, keepdims=True)


def fit(priors, prices, targets, extra_reward=EXTRA_REWARD):
    x = np.column_stack([np.ones(len(prices)), price_feature(prices)])
    weights = 1. + extra_reward * x[:, 1]

    def objective(coef):
        p = calibrated(priors, prices, coef)
        residual = p - targets
        # Maximizing w * (2 - Brier) has the same optimum as minimizing w * Brier.
        loss = np.mean(weights * np.sum(residual**2, axis=1)) + RIDGE * (coef @ coef)
        dp = p * (TILT - (p @ TILT)[:, None])
        grad = 2 * (x.T @ (weights * np.sum(residual * dp, axis=1))) / len(x)
        return loss, grad + 2 * RIDGE * coef

    opt = minimize(objective, np.zeros(2), method="L-BFGS-B", jac=True, bounds=[(-6., 6.)] * 2,
                   options={"ftol": 1e-14, "gtol": 1e-9})
    if not opt.success:
        raise ValueError(f"River calibration failed: {opt.message}")
    return opt.x.tolist()


def reduction(probs, pot_bb, price_bb):
    equity = probs[..., 0] + .5 * probs[..., 1]
    threshold = price_bb / (pot_bb + price_bb)
    return CALL_REDUCTION_CAP * np.maximum(0., 1. - equity / threshold)


def arrays(rows):
    priors = np.array([[float(r[k]) for k in OUTCOMES] for r in rows])
    prices = np.array([float(r["price_bb"]) for r in rows])
    targets = np.eye(3)[[OUTCOMES.index(r["target"]) for r in rows]]
    return priors, prices, targets


def score_cases(rows, coef):
    prior, price, target = arrays(rows)
    p = calibrated(prior, price, coef)
    pot = np.array([float(r["pot_bb"]) for r in rows])
    weight = 1. + EXTRA_REWARD * price_feature(price)
    keep = 1. - reduction(p, pot, price)
    reward = weight * (2. - ((p - target) ** 2).sum(axis=1))
    for i, r in enumerate(rows):
        yield {"weight": float(weight[i]), "calibrated_win": float(p[i, 0]), "calibrated_tie": float(p[i, 1]),
               "calibrated_loss": float(p[i, 2]), "candidate_call": float(r["base_call"]) * keep[i],
               "forecast_reward": float(reward[i])}


def leave_one_run_out(rows, sources):
    """Apply the fixed fitting recipe to each entire held-out run."""
    report = {}
    for name, meta in sources.items():
        training = arrays([r for r in rows if r["source"] != name])
        coef = {"weighted": fit(*training), "unit": fit(*training, extra_reward=0.)}
        cases = [dict(r, hand_index=int(r["hand"])) for r in rows if r["source"] == name]
        report[name] = compare(cases, meta["deals"], coef)
    return report


def compare(rows, deals, coefficients):
    """Paired comparisons on the same reached river states, clustered by 50-deal blocks."""
    prior, price, target = arrays(rows)
    pot = np.array([float(r["pot_bb"]) for r in rows])
    pc = np.array([float(r["base_call"]) for r in rows])
    payoff = (target[:, 0] + .5 * target[:, 1]) * (pot + price) - price
    # hand_index spans whole source runs, including hands without an eligible decision.
    blocks = (np.array([int(r["hand_index"]) for r in rows]) - 1) // 50
    nblocks = deals // 50
    if not rows or deals % 50 or min(blocks) < 0 or max(blocks) >= nblocks:
        raise ValueError("Invalid hand blocks")
    draws = np.random.default_rng(4900000).integers(nblocks, size=(4000, nblocks))

    def paired(values, per_deal=False):
        sums = np.bincount(blocks, weights=values, minlength=nblocks)
        counts = np.full(nblocks, 50) if per_deal else np.bincount(blocks, minlength=nblocks)
        numer, denom = sums[draws].sum(axis=1), counts[draws].sum(axis=1)
        unit = 100 if per_deal else 1
        interval = np.quantile(unit * numer[denom > 0] / denom[denom > 0], [.025, .975])
        return {"mean": float(unit * sums.sum() / counts.sum()), "ci95": interval.tolist()}

    out = {"deals": deals, "spots": len(rows), "reached_hands": len({int(r["hand_index"]) for r in rows}),
           "actual_calls": sum(r["move"] == "call" for r in rows), "models": {}}
    forecasts = {"range": prior, **{k: calibrated(prior, price, v) for k, v in coefficients.items()}}
    scores, effects = {}, {}
    for name, p in forecasts.items():
        scores[name] = ((p - target) ** 2).sum(axis=1)
        removed = pc * reduction(p, pot, price)
        effects[name] = -removed * payoff
        out["models"][name] = {"brier": float(scores[name].mean()),
                               "price_weighted_brier": float(np.average(scores[name], weights=1+EXTRA_REWARD*price_feature(price))),
                               "call_mass_removed": float(removed.sum()), "saved_bb": float(effects[name][payoff < 0].sum()),
                               "forgone_bb": float(-effects[name][payoff > 0].sum()),
                               "vs_logged_policy_bb100": paired(effects[name], per_deal=True)}
    for baseline in ("range", "unit"):
        out[f"brier_gain_vs_{baseline}"] = paired(scores[baseline] - scores["weighted"])
        out[f"policy_gain_vs_{baseline}_rule_bb100"] = paired(effects["weighted"] - effects[baseline], per_deal=True)
    return out
