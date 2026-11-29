"""Reprice the live flop comparison from settled hands and frozen public probabilities."""

from collections import Counter, defaultdict
from csv import DictReader
from hashlib import sha256
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

from raise_study import DATA, GEN, FOREST, COPPER, fmt, macro_file, save, table


def load(name):
    return json.loads((DATA/f"flop_opening_{name}.json").read_bytes())


def read_rows(stage):
    with (DATA/f"flop_opening_{stage}_hands.csv").open(encoding="utf8") as stream:
        return list(DictReader(stream))


def score(row):
    if row["action"] == "":
        return 0., 0.
    action = int(row["action"])
    a,b,q = [np.array([float(row[f"{k}{i}"]) for i in range(3)]) for k in ("base","new","q")]
    np.testing.assert_allclose([a.sum(),b.sum()],[1.,1.],atol=1e-7)
    delta, mixture = b-a,(a+b)/2
    result = float(delta@q)
    if mixture[action] > 0:
        result += (float(row["net_bb"])-q[action])*delta[action]/mixture[action]
    return result, mixture[action]


def uncertainty(blocks):
    mean = np.mean(blocks)
    half = t.ppf(.975,len(blocks)-1)*np.std(blocks,ddof=1)/np.sqrt(len(blocks))
    return np.array([mean,mean-half,mean+half])


def compare(blocks, reported):
    values = uncertainty(blocks)
    np.testing.assert_allclose(values,[reported["mean"],*reported["ci"]],atol=1e-7)
    return [fmt(x,2,True) for x in values]


def rebuild():
    sel,pilot,main = map(load,("selection","pilot","confirmation"))
    for name,digest in sel["sha256"].items():
        assert sha256((DATA/f"flop_opening_{name}.json").read_bytes()).hexdigest() == digest
    rank_families = lambda boards: {tuple(sorted(c//4 for c in board)) for board in boards}
    assert rank_families(sel["fit_flops"]).isdisjoint(rank_families(sel["test_flops"]))
    assert len(rank_families(sel["fit_flops"])) == 48 and len(rank_families(sel["test_flops"])) == 24
    validation = load("validation")
    local_rows = []
    diagnostics = {}
    for profile,label in (("historical","Historical"),("aggressive","Aggressive")):
        group = [r for r in validation if r["profile"] == profile]
        counts = Counter(r["texture"] for r in group)
        weights = [sel["texture_frequency"][r["texture"]]/counts[r["texture"]] for r in group]
        gains = [31.9*np.average([r[v]-r["A"] for r in group],weights=weights) for v in ("B","C")]
        np.testing.assert_allclose(gains,[sel["scores_bb100"][profile][v] for v in ("B","C")])
        local_rows.append([label,*(fmt(v,2,True) for v in gains),fmt(gains[1]-gains[0],2,True)])
        diagnostics[profile] = {}
        weights = np.asarray(weights)/sum(weights)
        for variant in ("B","C"):
            variance = 0.
            for board in {r["board"] for r in group}:
                indices = [i for i,r in enumerate(group) if r["board"] == board]
                gains_on_board = [group[i][variant]-group[i]["A"] for i in indices]
                variance += weights[indices].sum()**2 * np.var(gains_on_board,ddof=1)/len(indices)
            diagnostics[profile][variant] = {"paired_mc_se_bb100_conditional_on_24_boards":31.9*np.sqrt(variance)}
    table("flop-opening-local.tex","FlopLocalRows",local_rows)
    pilot_rows = read_rows("pilot")
    pscore = [score(r) for r in pilot_rows]
    projected_sd = 100*np.sqrt(sum(s*s*p*3 for s,p in pscore)/len(pscore))
    np.testing.assert_allclose(projected_sd,pilot["sd_per_deal_bb100"])
    replies = defaultdict(Counter)
    for r in pilot_rows:
        if r["action"] != "":
            replies[(0,100,267)[int(r["action"])]][r["reply"]] += 1
    assert {str(k):dict(v) for k,v in replies.items()} == pilot["response_counts"]
    size_scores = [3*(int(r["action"]=="2")-int(r["action"]=="1"))*float(r["net_bb"]) for r in pilot_rows]
    size_effect = uncertainty(np.asarray(size_scores).reshape(-1,100).sum(axis=1))
    rows = read_rows("confirmation")
    assert len(rows) == main["hands"] and len({r["seed"] for r in rows + pilot_rows}) == len(rows)+len(pilot_rows)
    blocks = np.array([score(r)[0] for r in rows]).reshape(-1,100).sum(axis=1)
    actual = {arm:[] for arm in ("A",main["selected"])}
    diagnostics["confirmation_policy_by_equity_bucket"] = {}
    for bucket in range(5):
        spots = [r for r in rows if r["bucket"]==str(bucket)]
        if spots:
            diagnostics["confirmation_policy_by_equity_bucket"][str(bucket)] = {
                "count":len(spots),"base_check":float(np.mean([float(r["base0"]) for r in spots])),
                "candidate_check":float(np.mean([float(r["new0"]) for r in spots]))}
    (GEN/"flop-opening-diagnostics.json").write_text(json.dumps(diagnostics,indent=2)+"\n",encoding="utf8")
    for i in range(0,len(rows),100):
        group = rows[i:i+100]
        for arm in actual:
            seats = [np.mean([float(r["net_bb"]) for r in group if r["arm"]==arm and r["seat"]==s])
                     for s in ("big_blind","button_sb")]
            actual[arm].append(100*np.mean(seats))
    selected = main["selected"]
    table("flop-opening-live.tex","FlopLiveRows",[
        ["A, observed",*compare(actual["A"],main["observed"]["A"])],
        [f"{selected}, observed",*compare(actual[selected],main["observed"][selected])],
        ["Raw difference",*compare(np.subtract(actual[selected],actual["A"]),main["direct"])],
        ["Registered difference",*compare(blocks,main["primary"])]])
    macro_file("flop-opening.tex",{"FlopSelected":selected,"FlopPilotSpots":str(pilot["cases"]),
               "FlopPlanned":fmt(main["planned"],0),"FlopDealt":fmt(main["hands"],0),
               "FlopSpots":str(main["target_count"]),"FlopSizeEffect":fmt(size_effect[0],1,True),
               "FlopSizeLow":fmt(size_effect[1],1,True),"FlopSizeHigh":fmt(size_effect[2],1,True),"FlopDisposition":
               ("The trial stopped for futility at its registered interim look." if main["futility"] else
                "The completed trial met the adoption rule." if main["adopt"] else
                "The completed trial fell short of the adoption rule.")})
    fig,ax = plt.subplots(figsize=(6.5,2.4),layout="constrained")
    x = np.arange(3)
    observed = [replies[k]["fold"]/sum(replies[k].values()) for k in (100,267)]
    expected = [pilot["predicted_response_counts"][str(k)]["fold"]/sum(replies[k].values()) for k in (100,267)]
    observed.insert(0,replies[0]["bet"]/sum(replies[0].values()))
    expected.insert(0,pilot["predicted_response_counts"]["0"]["bet"]/sum(replies[0].values()))
    ax.bar(x-.16,observed,.32,label="Observed",color=FOREST)
    ax.bar(x+.16,expected,.32,label="Model",color=COPPER)
    ax.set(xticks=x,xticklabels=["Bet after check","Fold to 1 BB","Fold to 2.67 BB"],ylabel="Response frequency",ylim=(0,1))
    ax.legend(frameon=False,ncol=2)
    save(fig,"flop-opening-pilot")


if __name__ == "__main__":
    rebuild()
