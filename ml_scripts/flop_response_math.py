"""Fit flop chip values by conditioning on Slumbot's first response to each wager."""

import numpy as np


LEGAL = np.array([[1,1,0],[1,1,1],[1,1,1]], dtype=float)
BUCKETS = 5
PRIOR = 24.
MIX = .30
TEMPERATURE = 2.


def divide(x, y):
    return np.divide(x,y,out=np.zeros_like(x,dtype=float),where=y>0)


def synthetic_prior(rows):
    mass = np.zeros((BUCKETS,3,3))
    chips = np.zeros_like(mass)
    for row in rows:
        b = row["hero"]
        prob = np.asarray(row["responses"])
        mass[b] += prob
        chips[b] += prob*np.asarray(row["values"])
    return mass, divide(chips,mass)


def sufficient(rows, block_count):
    totals = np.zeros((block_count,3,BUCKETS,3,3))
    for row in rows:
        w = 1/row["propensity"]
        totals[row["block"],:,row["bucket"],row["action"],row["reply"]] += (w,w*w,w*row["net_bb"])
    return totals


def fit(synthetic_mass, synthetic_chips, totals):
    w,w2,wy = totals
    prior = divide(synthetic_mass,synthetic_mass.sum(axis=-1,keepdims=True))
    # Pool the other equity groups to learn the size effect without counting the local responses twice.
    other_w = w.sum(axis=0) - w
    other_w2 = w2.sum(axis=0) - w2
    other_prior = synthetic_mass.sum(axis=0) - synthetic_mass
    other_prior = divide(other_prior,other_prior.sum(axis=-1,keepdims=True))
    def counts(weights, squares):
        n = weights.sum(axis=-1,keepdims=True)
        return weights*divide(n,squares.sum(axis=-1,keepdims=True))
    broad = counts(other_w,other_w2) + PRIOR*other_prior
    broad = divide(broad,broad.sum(axis=-1,keepdims=True))
    tilted = prior * divide(broad,other_prior)
    tilted = divide(tilted,tilted.sum(axis=-1,keepdims=True))
    responses = counts(w,w2) + PRIOR*tilted
    responses = divide(responses,responses.sum(axis=-1,keepdims=True))
    effective = divide(w*w,w2)
    conditional_chips = (effective*divide(wy,w) + PRIOR*synthetic_chips)/(PRIOR+effective)
    return responses, conditional_chips, (responses*conditional_chips).sum(axis=-1)


def distribution(q, base_check, protect=False):
    # Keep a small amount on each action; the reference retains 70% of the mixture.
    weights = np.exp((q-np.max(q))/TEMPERATURE)
    learned = .97*weights/weights.sum() + .01
    p = (1-MIX)*np.array([base_check,1-base_check,0.]) + MIX*learned
    if protect and p[0] > base_check:
        bets = p[1:]/p[1:].sum()
        p[1:] = (1-base_check)*bets
        p[0] = base_check
    return p


def policy_tables(mass, chips, blocks, splits, repeats=400):
    replies, conditional, q = fit(mass,chips,blocks.sum(axis=0))
    original = divide(mass,mass.sum(axis=-1,keepdims=True))
    raw_q = (original*conditional).sum(axis=-1)
    rng = np.random.default_rng(6_300_000)
    draws = []
    raw_draws = []
    for _ in range(repeats):
        indices = np.concatenate([rng.choice(s,len(s),replace=True) for s in splits])
        resp, values, sampled = fit(mass,chips,blocks[indices].sum(axis=0))
        draws.append(sampled-sampled[:,1:2])
        raw = (original*values).sum(axis=-1)
        raw_draws.append(raw-raw[:,1:2])
    # A conservative advantage over the 1 BB value. Centering cancels money already in the pot.
    advantage = q-q[:,1:2] - np.std(draws,axis=0,ddof=1)
    raw_advantage = raw_q-raw_q[:,1:2] - np.std(raw_draws,axis=0,ddof=1)
    lower = float(np.quantile(np.asarray(draws)[:,-1,0],.10))
    return {"replies":replies.tolist(),"uncalibrated_replies":original.tolist(),
            "conditional_chips":conditional.tolist(),"action_values":q.tolist(),
            "advantage":advantage.tolist(),"uncalibrated_advantage":raw_advantage.tolist(),
            "strong_check_minus_small_lower_bb":lower,"protect_strong":lower<=0}
