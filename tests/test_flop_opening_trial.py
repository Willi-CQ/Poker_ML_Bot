from importlib.util import find_spec
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"ml_scripts"))


@unittest.skipUnless(all(find_spec(m) for m in ("numpy","torch","scipy","phevaluator")), "research dependencies")
class FlopOpeningTrialTests(unittest.TestCase):
    def test_dominated_action_and_card_invariance(self):
        import numpy as np
        from flop_opening_model import canonical, solve
        values = np.zeros((5,5,3,3))
        values[:,:,1,:] = 10
        values[:,:,2,:] = -10
        mass = np.ones((5,3,3))
        mass[:,0,2] = 0
        for n in (2,3):
            strategy = solve(values,mass,n)
            np.testing.assert_allclose(strategy.sum(axis=1),1)
            self.assertTrue(np.all(strategy[:,1]>.99))
        hero,board = (1,14),(0,7,12)
        def permute(cards):
            return tuple(v//4*4+(v%4+1)%4 for v in reversed(cards))
        self.assertEqual(canonical(hero,board),canonical(permute(hero),permute(board)))

    def test_single_public_trigger_and_target_sizes(self):
        from flop_opening_pilot import SIZE, target
        from slumbot import information_state, parse_action, to_wire_action
        for wire, expected in (("b200c/",True),("b300c/",False),("b200c/k",False),("b200b300c/",False)):
            state = parse_action(wire)
            info = information_state(state,state.actor,["As","Th"],["2c","5d","Js"])
            self.assertEqual(target(info),expected)
            if expected:
                self.assertEqual([to_wire_action(state,"bet",v) for v in SIZE[1:]],["b100","b267"])

    def test_frozen_board_families_do_not_cross_the_local_split(self):
        import json
        from flop_opening_pilot import OUT
        from flop_opening_model import Candidates
        split = json.loads((OUT/"selection.json").read_bytes())
        def ranks(boards):
            return {tuple(sorted(c//4 for c in flop)) for flop in boards}
        self.assertFalse(ranks(split["fit_flops"]) & ranks(split["test_flops"]))
        candidates = Candidates(json.loads((OUT/"model.json").read_bytes()))
        for p in (0.,.3,1.):
            for mode in ("A","B","C"):
                probs = candidates.probabilities(mode,0,(40,41),(0,5,10),p)
                self.assertAlmostEqual(sum(probs),1.)
                self.assertGreaterEqual(min(probs),0.)
                if mode in ("A","B"):
                    self.assertEqual(probs[2],0.)

    def test_actual_seats_balance_and_futility(self):
        from collections import Counter
        from run_flop_opening_trial import POSITIONS, select_arm, summarize
        counts = Counter()
        rows = []
        for i in range(1000):
            seat = POSITIONS[i%2]
            key = i//100,seat
            arm = select_arm(["A","B"], *key, counts[key])
            counts[key] += 1
            rows.append({"net_bb":float(i%3-1),"arm":arm,"seat":seat,"hit":None})
        result = summarize(rows,"B",{"main_hands":2500,"sd_per_deal_bb100":100.,"looks":[1000]})
        self.assertEqual(result["assignment"],{"A":500,"B":500})
        self.assertEqual(result["primary"]["mean"],0.)
        self.assertTrue(result["futility"])
        self.assertFalse(result["adopt"])

    def test_multistep_pilot_replay_preserves_the_decision_index(self):
        import torch
        from run_flop_opening_trial import OpeningPolicy, PILOT, PILOT_SEED, Trial, records
        import json
        hand = json.loads((Path(__file__).with_name("fixtures") / "flop-pilot-first-hand.json").read_bytes())
        self.assertGreater(len(hand["decisions"]),1)
        with torch.inference_mode():
            result = Trial().observation(hand,OpeningPolicy(),PILOT_SEED,1)
        self.assertEqual(result["decisions"],len(hand["decisions"]))
        self.assertEqual(result["net_bb"],hand["winnings_chips"]/100)
