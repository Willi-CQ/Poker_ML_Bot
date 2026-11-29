"""Export public decision probabilities and settled returns for an independent paper rebuild."""

import shutil

from flop_opening_pilot import OUT, PILOT
from run_flop_opening_trial import MAIN, Trial, read
from run_river_consistency import records
from slumbot_equity_forecast import card_ids
from flop_opening_model import texture
from train_river_raise_curriculum import write_csv


PAPER = OUT.parents[1]/"paper"


def export():
    trial = Trial()
    data = PAPER/"data"
    for path, name in ((OUT/"training.json","training"),(OUT/"validation.json","validation"),
                       (OUT/"design.json","design"),(OUT/"model.json","model"),(OUT/"selection.json","selection"),
                       (PILOT/"report.json","pilot"),(MAIN/"report.json","confirmation")):
        shutil.copyfile(path,data/f"flop_opening_{name}.json")
    for directory, label in ((PILOT,"pilot"),(MAIN,"confirmation")):
        rows = []
        for h in records(directory):
            row = {"hand":h["hand"],"seed":h["policy_seed"],"seat":h["position"],"arm":h.get("arm","pilot"),
                   "net_bb":h["winnings_chips"]/100,"action":"","texture":"","bucket":"","reply":"",
                   **{f"{name}{i}":"" for name in ("base","new","q") for i in range(3)}}
            for d,f in zip(h["decisions"],h["server_frames"][:-1],strict=True):
                if "flop_opening" not in d:
                    continue
                hit = d["flop_opening"]
                hero, board = card_ids(f["hole_cards"]),card_ids(f["board"])
                bucket = trial.candidates.features.bucket(0,hero,board)
                new = trial.candidates.probabilities(trial.selected,0,hero,board,hit["base_check"])
                key = texture(board)
                q = trial.q.get((key,bucket),trial.q["all",bucket])
                base = (hit["base_check"],1-hit["base_check"],0.)
                row.update(action=hit["action"],texture=key,bucket=bucket,reply=h["action_history"][3]["action_kind"])
                for i in range(3):
                    row.update({f"base{i}":base[i],f"new{i}":float(new[i]),f"q{i}":float(q[i])})
            rows.append(row)
        expected = read(directory/"report.json")["pilot_hands" if label=="pilot" else "hands"]
        if len(rows) != expected:
            raise ValueError(f"Incomplete {label} export")
        write_csv(data/f"flop_opening_{label}_hands.csv",rows)


if __name__ == "__main__":
    export()
