"""Portable mathematics for the overnight river corrections and blocked comparisons."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax
from scipy.stats import t

OUTCOMES = ("win", "tie", "loss")
FEATURES = ("intercept", "equity_edge", "price_size", "facing_raise", "button",
            "range_minus_uniform", "equity_by_price", "prior_turn_call", "pot_odds")


def design(rows):
    eq = np.array([r["win"] + .5*r["tie"] for r in rows])
    odds = np.array([r["threshold"] for r in rows])
    price = np.log1p([r["price"] for r in rows])/4
    edge = eq - odds
    return np.column_stack((np.ones(len(rows)), 3*edge, price, [r["facing_raise"] for r in rows],
                            [r["button"] for r in rows], 3*(eq-[r["uniform"] for r in rows]),
                            3*edge*price, [r["turn_call"] for r in rows], 3*odds))

def supervised_probs(rows, x, coef):
    prior = np.array([[r[k] for k in OUTCOMES] for r in rows])
    with np.errstate(divide="ignore"):
        offsets = np.log(prior)
    return softmax(offsets + np.column_stack((x@np.asarray(coef), np.zeros(len(rows)))), axis=1)

def parent_log_odds(rows):
    pc = np.array([r["base_call"] for r in rows])
    pf = np.array([r["base_fold"] for r in rows])
    return np.log(np.maximum(pc,1.e-8)) - np.log(np.maximum(pf,1.e-8))

def predict(rows, model):
    x = design(rows)
    mass = np.array([r["base_call"] + r["base_fold"] for r in rows])
    pc = np.array([r["base_call"] for r in rows])
    forecast = None
    if model["kind"] == "penalty":
        target = expit(parent_log_odds(rows) + x@np.asarray(model["coef"]))
    else:
        forecast = supervised_probs(rows, x, model["coef"])
        edge = forecast[:, 0] + .5*forecast[:, 1] - [r["threshold"] for r in rows]
        target = expit(parent_log_odds(rows) + edge / model["temperature_equity"])
    return pc + model["strength"]*(mass*target-pc), forecast


def fit_penalty(real, synth, ridge, synth_scale, price_extra=3.):
    rows=real+synth
    x=design(rows)
    gain=np.array([r["gain"] for r in rows])
    pc=np.array([r["base_call"] for r in rows])
    mass=pc+np.array([r["base_fold"] for r in rows])
    price=np.array([r["price"] for r in rows])
    w=(1+price_extra*np.minimum(price/50,1))*np.abs(gain)/30*mass
    w[len(real):] *= synth_scale*len(real)/len(synth)
    # Cross-entropy has soft plus/minus targets. The second term anchors to the parent.
    yes=w*(gain>0)+.15*pc
    total=w+.15*mass
    original=parent_log_odds(rows)
    # Correct both types of moves relative to the frozen parent on unambiguous
    # synthetic states. Balance the two sides independently of their frequency.
    signed_edge=np.array([r["uniform"]-r["threshold"] for r in synth])
    clear=np.abs(signed_edge)>=.10
    sign=np.sign(signed_edge[clear])
    if not (np.any(sign<0) and np.any(sign>0)):
        raise ValueError("Synthetic training needs both profitable and unprofitable calls")
    directions=x[len(real):][clear]*sign[:,None]
    directional_weight=np.where(sign>0, .5/np.sum(sign>0), .5/np.sum(sign<0))
    def objective(beta):
        z=original+x@beta
        shortfall=np.maximum(0.,1.-directions@beta)
        loss=((total*np.logaddexp(0,z)-yes*z).mean()+ridge*np.dot(beta,beta)/2
              +synth_scale*np.dot(directional_weight,shortfall**2))
        grad=(x.T@(total*expit(z)-yes)/len(x)+ridge*beta
              -2*synth_scale*directions.T@(directional_weight*shortfall))
        return loss,grad
    opt=minimize(objective,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B",options={"maxiter":300,"ftol":1e-13})
    if not opt.success:
        raise ValueError(opt.message)
    return opt.x.tolist()

def fit_supervised(rows,ridge):
    x=design(rows)
    target=np.eye(3)[[OUTCOMES.index(r["target"]) for r in rows]]
    def objective(flat):
        beta=flat.reshape(-1,2)
        p=supervised_probs(rows,x,beta)
        assigned=p[target.astype(bool)]
        if np.any(assigned<=0):
            raise ValueError("A revealed outcome is outside the forecast support")
        loss=-np.log(assigned).mean()+ridge*np.sum(beta**2)/2
        grad=x.T@(p-target)[:,:2]/len(x)+ridge*beta
        return loss,grad.ravel()
    opt=minimize(objective,np.zeros(x.shape[1]*2),jac=True,method="L-BFGS-B",options={"maxiter":250,"ftol":1e-13})
    if not opt.success:
        raise ValueError(opt.message)
    return opt.x.reshape(-1,2).tolist()

def synthetic_score(rows, candidate):
    call,_=predict(rows,candidate)
    pc=np.array([r["base_call"] for r in rows])
    edge=np.array([r["uniform"]-r["threshold"] for r in rows])
    diff=call-pc
    gain=np.array([r["gain"] for r in rows])
    strong,weak=edge>=.10,edge<=-.10
    return {"n":len(rows),"strong":int(strong.sum()),"weak":int(weak.sum()),
            "strong_call_shift":float(diff[strong].mean()),"weak_call_shift":float(diff[weak].mean()),
            "bb_per_spot":float((diff*gain).mean()),
            "direction_pass": bool(strong.any() and weak.any() and diff[strong].mean()>0 and diff[weak].mean()<0 and (diff*gain).mean()>0)}

def blocked_effect(hand,values,first,n,per_spot=False):
    if n%100:
        raise ValueError("Expected complete 100-hand blocks")
    group=(np.asarray(hand)-first)//100
    if np.any(group<0) or np.any(group>=n//100):
        raise ValueError("Hand outside scoring split")
    sums=np.bincount(group,weights=values,minlength=n//100)
    counts=np.bincount(group,minlength=n//100)
    if per_spot:
        est=sums.sum()/counts.sum()
        series=est+(sums-est*counts)/counts.mean()
    else:
        series=sums
        est=series.mean()
    half=t.ppf(.975,len(series)-1)*series.std(ddof=1)/np.sqrt(len(series))
    return {"mean":float(est),"ci95":[float(est-half),float(est+half)]}

def score(rows,candidate,first,n):
    calls,forecast=predict(rows,candidate)
    pc=np.array([r["base_call"] for r in rows])
    gain=np.array([r["gain"] for r in rows])
    hand=[r["hand"] for r in rows]
    delta=calls-pc
    effect=delta*gain
    out={"deals":n,"spots":len(rows),"hands_with_spots":len(set(hand)),"vs_parent_bb100":blocked_effect(hand,effect,first,n),
         "expected_added_calls":float(np.maximum(delta,0).sum()),"expected_removed_calls":float(-np.minimum(delta,0).sum()),
         "helped_bb":float(np.maximum(effect,0).sum()),"hurt_bb":float(-np.minimum(effect,0).sum())}
    if forecast is not None:
        prior=np.array([[r[k] for k in OUTCOMES] for r in rows])
        target=np.eye(3)[[OUTCOMES.index(r["target"]) for r in rows]]
        old=((prior-target)**2).sum(axis=1)
        new=((forecast-target)**2).sum(axis=1)
        out.update({"brier_parent":float(old.mean()), "brier_candidate":float(new.mean()),
                    "brier_reduction":blocked_effect(hand,old-new,first,n,True)})
    return out
