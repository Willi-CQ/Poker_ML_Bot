"""Compare frozen reward variants on the same fresh hands played by their parent."""

import argparse
import json
from pathlib import Path

import torch

from evaluate_slumbot import write_json
from loss_replay_deals import extract
from loss_replay_policy import load_loss_replay
from slumbot_error_batch import HEAD
from train_loss_replay import LIVE_HANDS, Trajectories, baseline, compare, probabilities, rate_bb
from train_slumbot_pilot import read_hands, test_variant
from train_slumbot_targeted import sha


def design(variants):
    return {"hands_per_run": LIVE_HANDS, "hands_per_parent_arm": LIVE_HANDS//2,
            "parent_sha256":sha(HEAD),
            "variants":{name:{key:sha(path/(key+".pt")) for key in ("weighted","unweighted")}
                        for name,path in variants.items()},
            "primary_live": "direct ABBA raw rate difference per separate live run",
            "paired": "pool fresh parent arms in order, fold at most once, include every dealt parent hand",
            "intervals": "pointwise hand-level and 500-hand block intervals; separate secondary diagnostics"}


def register(output, variants, directories):
    plan = output/"fresh-comparison-design.json"
    experiment = design(variants)
    if plan.exists():
        if json.loads(plan.read_bytes())["design"] != experiment:
            raise ValueError("Fresh comparison design differs")
        return
    counts = []
    for folder in directories:
        file = folder/"hands.jsonl"
        if file.exists():
            with file.open("rb") as f:
                counts.append(sum(row.endswith(b"\n") for row in f))
        else:
            counts.append(0)
    write_json(plan, {"design":experiment, "hands_collected_at_registration":counts}, "x")


def plot_folds(report, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    direct = report["direct"]["models"]["weighted"]["controls"]
    guarded = report["guarded"]["models"]["weighted"]["controls"]
    keys = ["costly_continuation", "profitable_continuation"]
    if any(key not in direct for key in keys):
        return
    fig, ax = plt.subplots(figsize=(8.6,3.7), layout="constrained")
    labels = [f"Weiterspielen kostete ≥ 20 BB ({direct[keys[0]]['spots']} Fälle)",
              f"Weiterspielen brachte ≥ 20 BB ({direct[keys[1]]['spots']} Fälle)"]
    for offset, name, color, data, field in (
            (-.24, "Vorgänger", "#546671", direct, "parent_fold"),
            (0., "Direkter 4×-Reward", "#a84e37", direct, "new_fold"),
            (.24, "4× mit Schutz", "#187363", guarded, "new_fold")):
        values = [100*data[key][field] for key in keys]
        bars = ax.barh([i+offset for i in range(2)], values, height=.22, label=name, color=color)
        ax.bar_label(bars, labels=[f"{v:.0f} %" for v in values], padding=3, fontsize=9)
    ax.set_yticks([0,1], labels)
    ax.invert_yaxis()
    ax.set(xlim=(0,112), xticks=range(0,101,20), xlabel="Mittlere Fold-Wahrscheinlichkeit (%)")
    fig.suptitle("Fold-Entscheidungen auf 2.000 frischen Kontrollhänden", fontsize=13)
    ax.legend(loc="upper center", bbox_to_anchor=(.5,-.22), ncols=3, frameon=False)
    ax.spines[["top","right"]].set_visible(False)
    fig.savefig(destination,dpi=150)
    plt.close(fig)


@torch.inference_mode()
def review(output, variants, directories):
    plan = json.loads((output/"fresh-comparison-design.json").read_bytes())
    if plan["design"] != design(variants):
        raise ValueError("Frozen weights differ from the comparison design")
    rows, seeds, hashes = [], set(), []
    for (name, model_dir), folder in zip(variants.items(), directories, strict=True):
        manifest = json.loads((folder/"manifest.json").read_bytes())
        live = json.loads((folder/"summary.json").read_bytes())
        if (manifest["parent_sha256"] != sha(HEAD) or manifest["candidate_sha256"] != sha(model_dir/"weighted.pt")
                or live["ledger_sha256"] != sha(folder/"hands.jsonl") or live["manifest"] != manifest):
            raise ValueError(f"Invalid live run for {name}")
        hands = read_hands(folder/"hands.jsonl", LIVE_HANDS, 1, manifest["seed"])
        if len(hands) != LIVE_HANDS:
            raise ValueError("Incomplete fresh run")
        for i,h in enumerate(hands):
            if h["policy_seed"] in seeds or h["policy_variant"] != test_variant(i):
                raise ValueError("Repeated fresh seed or wrong ABBA arm")
            seeds.add(h["policy_seed"])
            if h["policy_variant"] == "starting":
                rows.append(extract(h))
        hashes.append(live["ledger_sha256"])
    parent = baseline()
    data = Trajectories(rows)
    deltas, report = {}, {"design_sha256":sha(output/"fresh-comparison-design.json"), "ledger_sha256":hashes}
    for name, folder in variants.items():
        models = {k:load_loss_replay(parent,folder/(k+".pt"),sha(HEAD)).gate for k in ("weighted","unweighted")}
        report[name] = compare(data, models)
        _, stop = probabilities(models["weighted"], data)
        deltas[name] = (stop*data.gain).sum(dim=1).numpy()
    report["direct_reward_minus_guarded_on_same_hands"] = rate_bb(deltas["direct"]-deltas["guarded"])
    write_json(output/"fresh-paired.json",report,"w")
    plot_folds(report, output/"foldvergleich.png")
    print(json.dumps(report["direct_reward_minus_guarded_on_same_hands"]), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command",choices=("register","review"))
    for name in ("direct_model","guarded_model","direct_live","guarded_live"):
        cli.add_argument(name,type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    variants = {"direct":args.direct_model, "guarded":args.guarded_model}
    action = register if args.command == "register" else review
    action(args.guarded_model,variants,[args.direct_live,args.guarded_live])
