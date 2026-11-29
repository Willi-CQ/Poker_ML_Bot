from pathlib import Path
import sys
import unittest
from importlib.util import find_spec

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"ml_scripts"))


@unittest.skipUnless(find_spec("phevaluator") and find_spec("scipy") and find_spec("torch"),"needs poker training dependencies")
class PriorityTests(unittest.TestCase):
    def test_street_attribution_excludes_uncalled_raise(self):
        from slumbot_turn_archive import flow
        from slumbot import parse_action
        h={"action_history":parse_action("b200c/kk/b800f").history}
        matched,net=flow(h,-2.)
        self.assertEqual(sum(matched.values()),2.)
        self.assertEqual(net["preflop"],-2.)
        self.assertEqual(net["turn"],0.)

    def test_symmetric_rewards_training_split_and_parent_support(self):
        import numpy as np
        from train_turn_priority import fit_rates,FOCAL
        from slumbot_turn_archive import multipliers
        def entry(k,g,parent,split="train"):
            w=multipliers(k)
            return {"fit_action":True,"split":split,"cell":k,"parent":parent,"multiplier":w,
                    "training_gain_bb":g,"fold_reward":g*w,"continue_reward":-g*w}
        k=FOCAL
        rows=[entry(k,30,True) for _ in range(5)]+[entry(k,-25,True)]
        rows+=[entry((1,1,0,1),70,True) for _ in range(8)]
        rates,stats=fit_rates(rows,True)
        uniform,_=fit_rates(rows,False)
        self.assertAlmostEqual(np.asarray(stats["parent_reward_sum"])[k],4*(150-25))
        self.assertGreater(rates[k],uniform[k])
        self.assertEqual(float(rates[:,:,0,:].sum()),0.)
        self.assertEqual(float(rates[2,1,1,1]),0.)
        new,_=fit_rates(rows+[entry(k,-200,True,"test")]*5,True)
        np.testing.assert_array_equal(rates,new)

    def test_folds_have_no_unobserved_continuation_reward(self):
        import numpy as np
        from train_turn_priority import scored
        raw={"eligible":True,"state":[.5,.3,True],"probabilities":{"call":.2,"raise":.3},
             "move":"fold","fit_action":False,"fold_gain_bb":None}
        rate=np.zeros((3,2,2,2));rate[1,1,1,1]=.4
        gain,mass=scored(raw,rate)
        self.assertEqual(gain,0.)
        self.assertAlmostEqual(mass,.12)
