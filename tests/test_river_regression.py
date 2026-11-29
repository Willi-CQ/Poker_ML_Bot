from importlib.util import find_spec
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"ml_scripts"))


@unittest.skipUnless(all(find_spec(k) for k in ("numpy","scipy","torch","phevaluator")),"research dependencies")
class DirectDeploymentTests(unittest.TestCase):
    def test_retained_raise_estimator_prices_an_unobserved_continuation_in_expectation(self):
        from audit_river_regression import effects
        for f,old in ((0.,.4),(.3,.1),(.8,.7)):
            r = {"hand":101,"move":"raise","weighted":f,"previous":old,"raw":.6,"gain":-70}
            closed = {**r,"move":"call","gain":None}
            played = effects([r],200,True)["previous"]
            skipped = effects([closed],200,True)["previous"]
            self.assertEqual(played[0],0.)
            self.assertAlmostEqual((1-f)*played[1]+f*skipped[1],(f-old)*-70)
            self.assertAlmostEqual(effects([r],200,False)["previous"][1],(f-old)*-70)
        with self.assertRaises(ValueError):
            effects([r,r],200,True)

    def test_stratified_mean_and_single_sample_t(self):
        import numpy as np
        from scipy.stats import t
        from audit_river_regression import estimate
        a,b = np.arange(30,dtype=float),np.arange(10,dtype=float)-4
        single = estimate([b],.975)
        self.assertAlmostEqual(single["df"],9)
        self.assertAlmostEqual(single["ci"][0],b.mean()-t.ppf(.9875,9)*np.std(b,ddof=1)/np.sqrt(10))
        pooled = estimate([a,b],.975)
        self.assertAlmostEqual(pooled["mean"],.75*a.mean()+.25*b.mean())
        self.assertEqual(estimate([np.zeros(10)],.95)["ci"],[0.,0.])
