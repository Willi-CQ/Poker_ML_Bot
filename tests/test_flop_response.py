from importlib.util import find_spec
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"ml_scripts"))


@unittest.skipUnless(all(find_spec(m) for m in ("torch","numpy","scipy","phevaluator")), "research dependencies")
class FlopResponseTests(unittest.TestCase):
    def test_size_calibration_without_double_counting_and_legal_support(self):
        import numpy as np
        from flop_response_math import LEGAL,fit
        mass = np.tile(40*LEGAL,(5,1,1))
        values = np.zeros_like(mass)
        values[:,2,0] = 2
        obs = np.zeros((3,5,3,3))
        obs[:,0,2,0] = (90,270,180)   # 30 randomized folds, inverse propensity 3
        p,v,q = fit(mass,values,obs)
        np.testing.assert_allclose(p.sum(-1),1)
        self.assertTrue(np.all(p[:,0,2]==0))
        self.assertAlmostEqual(p[0,2,0],(30+24/3)/54)
        self.assertGreater(p[4,2,0],1/3)  # the other bucket supplies a size-level response
        self.assertAlmostEqual(v[0,2,0],2)
        self.assertAlmostEqual(q[0,2],2*p[0,2,0])
        np.testing.assert_allclose(p[:,1],1/3)

    def test_strong_check_guard_preserves_relative_bet_sizes(self):
        import numpy as np
        from flop_response_math import distribution
        q = np.array([5.,0.,1.])
        free = distribution(q,.15)
        guarded = distribution(q,.15,True)
        self.assertGreater(free[0],.15)
        self.assertEqual(guarded[0],.15)
        self.assertAlmostEqual(guarded.sum(),1)
        self.assertAlmostEqual(guarded[1]/guarded[2],free[1]/free[2])
        np.testing.assert_array_equal(distribution(q,1,True),distribution(q,1))

    def test_supported_validation_score_recovers_known_gain(self):
        import numpy as np
        from evaluate_flop_response import contrast
        d = np.array([.20,.65,.15])
        a = np.array([.22,.78,0.])
        m = .75*d+.25/3
        y = np.array([2.,-1.,3.])
        q = np.array([.1,48.,-7.5])
        estimate = sum(m[i]*contrast(d,a,i,m,y[i],q) for i in range(3))
        self.assertAlmostEqual(estimate,(d-a)@y)

    def test_frozen_policy_works_via_the_existing_player(self):
        from train_flop_response import load
        from slumbot import parse_action,information_state,to_wire_action
        import torch
        model = load()
        p = model.deployed()
        p.begin_episode(791)
        s = parse_action("b200c/")
        info = information_state(s,0,["Ac","Ah"],["5d","3c","2s"])
        log = []
        with torch.inference_mode():
            move = p(info,decision_records=log)
        self.assertEqual(log[0]["flop_opening"]["mode"],"D")
        self.assertIn(to_wire_action(s,move,log[0].get("raise_to_chips")),("k","b100","b267"))
