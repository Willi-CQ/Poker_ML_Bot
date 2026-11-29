from importlib.util import find_spec
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"ml_scripts"))


@unittest.skipUnless(all(find_spec(k) for k in ("numpy","torch","scipy","phevaluator")), "research dependencies")
class RiverFrequencyTests(unittest.TestCase):
    def test_duplicating_one_trace_has_zero_effect_on_weighted_fit(self):
        import numpy as np
        from train_river_frequency import donor_weights,weighted_stats
        source = {"price":[2.,60.],"pot":[10.,125.],"opp_raise":[0,1],"button":[1,0],"aggression":[0.,2.],
                  "equity":[.3,.7],"flush":[0,1],"paired":[1,0],"gain":[-15.,70.]}
        once = np.arange(2)
        repeated = np.array([0]+[1]*199)
        reference = weighted_stats({k:np.asarray(v) for k,v in source.items()},donor_weights(once,2))
        w = donor_weights(repeated,2)
        np.testing.assert_allclose(np.bincount(repeated,weights=w),[1,1])
        actual = weighted_stats({k:np.asarray(v)[repeated] for k,v in source.items()},w)
        for x,y in zip(reference,actual):
            np.testing.assert_allclose(x,y,atol=1e-12)
        with self.assertRaises(ValueError):
            donor_weights(np.zeros(5,dtype=int),2)

    def test_missing_donor_receives_compatible_new_cards_and_own_repriced_trace(self):
        from phevaluator import Card, evaluate_cards
        import numpy as np
        from train_river_frequency import ensure_coverage
        board = tuple(Card.to_id(s) for s in "Ah Ks 9d 2h 4c".split())
        four = tuple(Card.to_id(s) for s in "As Ad Jh Jc".split())
        h,v = evaluate_cards(*board,*four[:2]),evaluate_cards(*board,*four[2:])
        bank = {"hero_rank":np.array([h,h]),"opp_rank":np.array([v,v]),"pot":np.array([10.,30.]),
                "price":np.array([2.,12.]),"showdown":np.ones(2),"end_pot":np.array([18.,66.]),
                "played":np.zeros(2),"gain":np.zeros(2),"payment":np.array([5.,24.])}
        d = {"template":np.zeros(2,dtype=int),"cards":np.array([four,four]),"boards":np.array([board]),"gain":np.zeros(2)}
        self.assertEqual(ensure_coverage(bank,d),1)
        self.assertEqual(d["template"].tolist(),[0,1])
        self.assertEqual(d["gain"][1],30-(66-24))
        self.assertEqual(ensure_coverage(bank,d),0)

    def test_paired_endpoint_counts_all_deals_and_ignores_unchanged_actions(self):
        import numpy as np
        from train_river_frequency import contrasts
        data = {"price":np.array([50.,10.]),"pot":np.array([60.,20.]),"opp_raise":np.ones(2),
                "button":np.zeros(2),"aggression":np.ones(2),"equity":np.full(2,.5),"flush":np.zeros(2),
                "paired":np.zeros(2),"hand":np.array([100,201]),"gain":np.array([20.,-5.])}
        def const(f):
            return {"coef":[f/4]+[0.]*15}
        models = {"weighted":const(.8),"raw":const(.8),"real":const(0),"previous":const(.2)}
        result = contrasts(data,models,300)
        self.assertAlmostEqual(result["weighted_vs_previous"]["mean"],3.)
        self.assertEqual(result["weighted_vs_raw"]["ci"],[0.,0.])
        self.assertAlmostEqual(result["weighted_vs_minimum"]["mean"],4.)
