from collections import Counter
from importlib.util import find_spec
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"ml_scripts"))


@unittest.skipUnless(all(find_spec(m) for m in ("numpy","scipy","torch","phevaluator")), "research dependencies")
class OvernightRepairTests(unittest.TestCase):
    def test_zero_residual_reproduces_parent_and_closed_actions_preserve_mass(self):
        import numpy as np
        from overnight_policy import FEATURES,predict
        from train_overnight_repair import model
        row=dict(pot=30.,price=10.,threshold=.25,win=.35,tie=0.,loss=.65,uniform=.4,
                 button=0,turn_call=0,facing_raise=1,base_call=.31,base_fold=.25)
        m=model("penalty",[0.]*len(FEATURES))
        unchanged,_=predict([row],m)
        self.assertAlmostEqual(unchanged[0],.31)
        m["coef"][0]=20.
        calls,_=predict([row],m)
        self.assertTrue(.31<calls[0]<=.56)
        sl=model("supervised",np.zeros((len(FEATURES),2)).tolist())
        call,p=predict([row],sl)
        np.testing.assert_allclose(p[0],[.35,0.,.65])
        self.assertGreater(call[0],.31)

    def test_reward_and_supervision_push_opposite_cases_apart(self):
        import numpy as np
        from train_overnight_repair import fit_penalty,fit_supervised,model,predict,synthetic_score
        rows=[]
        for i in range(100):
            hi=i%2==0
            win=.8 if hi else .05
            rows.append(dict(win=win,tie=0.,loss=1-win,uniform=win,price=60.,pot=100.,threshold=.375,
                     base_call=.28,base_fold=.28,facing_raise=1,button=0,turn_call=0,
                     gain=100. if hi else -60., target="win" if hi else "loss"))
        action=model("penalty",fit_penalty(rows,rows,.015,1.))
        self.assertTrue(synthetic_score(rows,action)["direction_pass"])
        supervised=model("supervised",fit_supervised(rows,.01))
        _,forecast=predict(rows,supervised)
        self.assertGreater(forecast[0,0],.8)
        self.assertLess(forecast[1,0],.05)

    def test_multiple_spots_cluster_within_deal(self):
        from train_overnight_repair import blocked_effect
        a=blocked_effect([9001,9001,9102],[2.,-1.,3.],9001,1000)
        self.assertEqual(a["mean"],.4)
        self.assertLess(a["ci95"][0],a["mean"])
        with self.assertRaises(ValueError):
            blocked_effect([9000],[1.],9001,1000)

    def test_randomisation_balances_each_seat_and_uses_one_deal(self):
        from run_overnight_confirmation import select_arm,OpenedHand
        from unittest.mock import Mock
        for names in (["parent","penalty"],["parent","penalty","supervised"]):
            for seat in ("big_blind","button_sb"):
                sequence=[select_arm(names,0,seat,i) for i in range(60)]
                self.assertEqual(set(Counter(sequence).values()),{60//len(names)})
                for i in range(0,60,len(names)):
                    self.assertEqual(sorted(sequence[i:i+len(names)]),sorted(names))
        client=Mock()
        first={"client_pos":1}
        opened=OpenedHand(client,first)
        self.assertEqual(opened.request("new_hand"),first)
        client.request.assert_not_called()
        opened.request("act",incr="c")
        client.request.assert_called_once_with("act",incr="c")

    def test_normal_policy_entry_matches_offline_price_and_preserves_raise(self):
        import torch
        from overnight_diagnostics import base,labelled_row
        from overnight_policy import OvernightPolicy,FEATURES,predict
        from train_overnight_repair import model
        from run_river_consistency import HEAD,TRIAL,records
        from slumbot import parse_action,information_state
        from decisions import ACTIONS
        import gzip
        import json
        fixture = Path(__file__).with_name("fixtures") / "river-repair-100.jsonl.gz"
        parent=base()
        candidate=OvernightPolicy(parent,model("penalty",[-1.]+[0.]*(len(FEATURES)-1)))
        with torch.inference_mode(), gzip.open(fixture, "rt", encoding="utf8") as stream:
            for h in map(json.loads, stream):
                for d,f in zip(h["decisions"],h["server_frames"][:-1],strict=True):
                    state=parse_action(f["action"])
                    info=information_state(state,state.actor,f["hole_cards"],f["board"])
                    before=parent.action_logits(info)
                    if info.street!="river" or "call" not in info.legal_actions:
                        self.assertTrue(torch.equal(candidate.action_logits(info),before))
                        continue
                    p=before.softmax(0)
                    row=labelled_row(h,d,f,parent,float(p[ACTIONS.index("call")]),float(p[ACTIONS.index("fold")]))
                    q,_=predict([row],candidate.model)
                    record=[]
                    candidate.begin_episode(h["policy_seed"])
                    candidate(info,decision_records=record)
                    logged=record[0]
                    self.assertAlmostEqual(logged["action_probabilities"]["call"],q[0],places=6)
                    self.assertAlmostEqual(logged["action_probabilities"]["raise"],float(p[ACTIONS.index("raise")]),places=6)
                    self.assertNotIn("target",logged["overnight_repair"])
                    self.assertAlmostEqual(sum(logged["action_probabilities"].values()),1.,places=6)
                    return
        self.fail("Expected at least one river wager in the archived prefix")

    def test_fresh_bankroll_and_closing_intervention_have_separate_denominators(self):
        from audit_overnight_confirmation import summarize
        from run_overnight_confirmation import select_arm
        names=["parent","penalty","supervised"]
        hands=[]
        counts=Counter()
        for i in range(6000):
            seat=("big_blind","button_sb")[i%2]
            key=(i//120,seat)
            arm=select_arm(names,*key,counts[key])
            counts[key]+=1
            hands.append(dict(block=key[0],seat=seat,arm=arm,decisions=1,
                              net_bb={"parent":-1.,"penalty":0.,"supervised":1.}[arm]))
        rows=[dict(hand=i*120+1,gain=10.,base_call=.5,penalty_call=.6,supervised_call=.4,
                   win=.4,tie=0.,loss=.6,supervised_win=.8,supervised_tie=0.,supervised_loss=.2,target="win")
              for i in range(50)]
        report,_=summarize(hands,rows,names)
        self.assertEqual(report["direct"]["penalty"]["vs_parent"]["mean"],100.)
        self.assertAlmostEqual(report["matched"]["penalty"]["vs_parent"]["mean"],100/120)
        self.assertAlmostEqual(report["matched"]["supervised"]["vs_parent"]["mean"],-100/120)
        self.assertEqual(report["direct"]["supervised"]["vs_parent_family"]["confidence"],.975)

    def test_hindsight_bounds_ignore_raise_mass_and_count_each_intervention_once(self):
        from audit_overnight_alternatives import CHECK, closing_ceiling, evaluate
        rows = [{"hand":1, "base_call":.05, "base_fold":.20, "gain":50.},
                {"hand":101, "base_call":.10, "base_fold":.40, "gain":-30.}]
        bound = closing_ceiling(rows,200,100)
        self.assertAlmostEqual(bound["avoidable_call_losses_bb"],3.)
        self.assertAlmostEqual(bound["missed_profitable_calls_bb"],10.)
        self.assertAlmostEqual(bound["mean"],6.5)
        branches = [{"hand":1, "branch":CHECK, "alternative_gain_bb":-4.}]
        self.assertEqual(evaluate(branches,1,200,100)["check"]["mean"],-2.)
        with self.assertRaises(ValueError):
            evaluate(branches+branches,1,200,100)

    def test_supervised_fallback_uses_completed_initial_trial_and_separate_absolute_gate(self):
        import json
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        from run_supervised_confirmation import triggered
        with tempfile.TemporaryDirectory() as temp, patch("run_supervised_confirmation.FIRST",Path(temp)):
            file = Path(temp)/"summary.json"
            penalty = {"absolute_family":{"ci":[-15.,3.]},"vs_parent_family":{"ci":[.5,5.]}}
            report = {"hands":6000, "direct":{"parent":{},"penalty":penalty},
                      "matched":{"penalty":{"vs_parent_family":{"ci":[.1,1.]}}}}
            file.write_text(json.dumps(report))
            self.assertTrue(triggered())
            penalty["absolute_family"]["ci"]=[1.,10.]
            file.write_text(json.dumps(report))
            self.assertFalse(triggered())
            penalty["absolute_family"]["ci"]=[-20.,-1.]
            report["direct"]["supervised"]={}
            file.write_text(json.dumps(report))
            self.assertFalse(triggered())
            report["hands"]=600
            file.write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                triggered()
