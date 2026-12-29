import sys
import unittest
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from experiment import read, partitions, augment, history, metrics, cutoff, MODES
from temporal import windows


class CycleEvaluationTests(unittest.TestCase):
    def test_group_boundaries(self):
        for mode in MODES:
            d = read(mode)
            for tr, va, te in partitions(d, False):
                self.assertFalse(set(d["g"][tr]) & set(d["g"][te]))
                self.assertFalse(set(d["g"][va]) & set(d["g"][te]))
                self.assertFalse(set(d["g"][tr]) & set(d["g"][va]))

    def test_no_future_or_previous_cycle(self):
        d = {"x":np.arange(6).reshape(-1,1), "g":np.array([0,0,0,1,1,1])}
        ix = np.arange(6)
        w = windows(d,ix,StandardScaler(with_mean=False,with_std=False).fit(d["x"]),3)
        np.testing.assert_array_equal(w[4,:,0], [3,3,4])
        np.testing.assert_array_equal(history(d,ix)[3], [3,0,0,0])
        with self.assertRaises(AssertionError):
            windows(d,np.array([4]),StandardScaler().fit(d["x"]))

    def test_resampling(self):
        a = read("standard")
        tr, _, _ = next(partitions(a,False))
        x, y = a["x"][tr], a["y"][tr]
        original = set(map(tuple,x[y==1]))
        for method in ("under","blocks","smote"):
            u,w,_ = augment(x,y,a["e"][tr],method)
            self.assertEqual(w.sum()*2,len(w))
            if method=="blocks":
                self.assertTrue(set(map(tuple,u[w==1]))<=original)

    def test_threshold_and_segments(self):
        t = cutoff([0,1,1], [.1,.7,.9])
        self.assertAlmostEqual(t,.7)
        r = metrics(np.array([0,1,1,0,1]),np.array([.1,.7,.9,.8,.2]),t,np.array([1,2,2,3,4]))
        self.assertEqual((r["hits"],r["segments"],r["fp"],r["fn"]),(1,2,1,1))


if __name__=="__main__":
    unittest.main()
