from importlib.util import find_spec
from itertools import combinations
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"ml_scripts"))


@unittest.skipUnless(all(find_spec(m) for m in ("numpy","torch","scipy","phevaluator")), "research dependencies")
class RiverRaiseCurriculumTests(unittest.TestCase):
    def test_exact_equity_matches_all_legal_opponents(self):
        from phevaluator import evaluate_cards
        from river_raise_curriculum import public_cards_features
        from slumbot_equity_forecast import card_ids
        for table,hand in (("As Ks Qs Js Ts","2h 3d"),("2c 3h 4s 5d 9c","6d 7h"),
                           ("2s 3s 4s 5s 9c","6s 7s"),("7h 7c 8d Ts As","Th 4h")):
            board,hero = map(lambda s:card_ids(s.split()), (table,hand))
            rank = evaluate_cards(*board,*hero)
            others = [evaluate_cards(*board,*p) for p in combinations(set(range(52))-set(board+hero),2)]
            self.assertEqual(len(others),990)
            exact = (sum(r>rank for r in others)+.5*sum(r==rank for r in others))/990
            self.assertEqual(public_cards_features(hero,board)["equity"],exact)
            with self.assertRaises(ValueError):
                public_cards_features((hero[0],board[0]),board)
            with self.assertRaises(ValueError):
                public_cards_features((hero[0],hero[0]),board)

    def test_terminal_and_folded_paths_are_repriced(self):
        import numpy as np
        from train_river_raise_curriculum import simulated_gain
        sample = {"pot":np.array([20,20]),"price":np.array([5,5]),"showdown":np.array([True,False]),
                  "end_pot":np.array([65,35]),"payment":np.array([25,15]),"played":np.array([0,20])}
        for share,expected in ((0,[20,-25]),(.5,[0,-12.5]),(1,[-20,0])):
            np.testing.assert_equal(simulated_gain(sample,np.arange(2),np.array([share,share])),expected)

    def test_generator_enforces_board_separation_and_template_hand_tiers(self):
        import numpy as np
        from phevaluator import evaluate_cards
        from train_river_raise_curriculum import generate,made
        levels = [400,2000,4000,7000]
        pairs = [(h,v) for h in levels for v in levels]
        bank = {"hero_rank":np.array([h for h,v in pairs]),"opp_rank":np.array([v for h,v in pairs]),
                "category":np.array(["bb/bet/10to49"]*16),"pot":np.full(16,40),"price":np.full(16,10),
                "showdown":np.ones(16),"end_pot":np.full(16,70),"payment":np.full(16,20),"played":np.zeros(16)}
        used = set()
        first = generate(bank,200,17,used)
        second = generate(bank,100,17,used)
        self.assertEqual(len(used),3)
        for key,value in generate(bank,200,17,set()).items():
            np.testing.assert_array_equal(first[key],value)
        for data in (first,second):
            for i,cards in enumerate(data["cards"]):
                board = tuple(map(int,data["boards"][i//100]))
                h1,h2,v1,v2 = map(int,cards)
                self.assertEqual(len(set((*board,h1,h2,v1,v2))),9)
                h,v = evaluate_cards(*board,h1,h2),evaluate_cards(*board,v1,v2)
                a,b = pairs[int(data["template"][i])]
                self.assertEqual((made(h),made(v)),(made(a),made(b)))
                share = (h<v)+.5*(h==v)
                self.assertEqual(data["gain"][i],10-20*share)

    def test_eligibility_and_wire_bounds(self):
        from river_raise_curriculum import eligible
        from run_river_raise_pilot import allocation
        from slumbot import parse_action, to_wire_action, ProtocolError
        s = parse_action("ck/kk/kk/b100")
        self.assertTrue(eligible(s))
        low,half,arm = allocation(s,.6)
        self.assertEqual((low,half),(200,300))
        self.assertAlmostEqual(sum(arm.values()),1.)
        self.assertEqual(to_wire_action(s,"raise"),"b200")
        self.assertEqual(to_wire_action(s,"raise",half),"b300")
        for value in (True,199,20000):
            with self.assertRaises(ProtocolError):
                to_wire_action(s,"raise",value)
        with self.assertRaises(ProtocolError):
            to_wire_action(s,"call",half)
        self.assertFalse(eligible(parse_action("ck/kk/kk/b100b200b400")))
        self.assertFalse(eligible(parse_action("ck/kk/b100")))
        capped = parse_action("ck/kk/kk/b15000")
        minimum,half,p = allocation(capped,.6)
        self.assertEqual((minimum,half),(19900,19900))
        self.assertEqual(p["half"],0.)

    def test_randomized_contrasts_recover_expected_gain(self):
        import numpy as np
        from run_river_raise_pilot import allocation,effects
        from slumbot import parse_action
        for action_distinct in (True,False):
            s = parse_action("ck/kk/kk/b100" if action_distinct else "ck/kk/kk/b15000")
            for f in (0,.37,.8):
                _,_,propensity = allocation(s,f)
                real = .63
                amounts = {"flat":17,"half":-6,"min":3}
                expected = np.zeros(4)
                for name,p in propensity.items():
                    if p:
                        delta = effects(name,propensity,f,real,amounts["flat"],amounts[name])
                        expected += p*np.array(list(delta.values()))
                np.testing.assert_allclose(expected,[14*f,14*real,14*(f-real),-9 if action_distinct else 0])

    def test_frozen_candidate_reallocates_only_its_first_raise(self):
        import numpy as np
        import torch
        from decisions import ACTIONS
        from river_raise_curriculum import load_candidate
        from slumbot import information_state,parse_action
        from train_river_raise_curriculum import OUT
        if not (OUT/"candidate.json").is_file():
            self.skipTest("Local fitted curriculum absent")
        head = load_candidate(OUT/"candidate.json")
        with torch.inference_mode():
            for text in ("ck/kk/kk/b100","ck/kk/kk/b100b200b400","ck/kk/b100"):
                state = parse_action(text)
                board = "9s 6h Jc 2d Qh".split()[:3+state.street-1]
                info = information_state(state,state.actor,["5h","3s"],board)
                p = head.parent.action_logits(info).softmax(0).numpy()
                q = head.action_logits(info).softmax(0).numpy()
                if text=="ck/kk/kk/b100":
                    shift = p[ACTIONS.index("raise")]*head.replacement(state,["5h","3s"],board)
                    p[ACTIONS.index("call")] += shift
                    p[ACTIONS.index("raise")] -= shift
                np.testing.assert_allclose(q,p,atol=1e-6,rtol=0)


if __name__=="__main__":
    unittest.main()
