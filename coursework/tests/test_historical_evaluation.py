import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from historical_evaluation import WeightedRanking

class TestPhase5(unittest.TestCase):

    def test_ties_and_zero_weights(self):
        y = np.array([0, 1, 0, 1, 1, 0])
        p = np.array([0.2, 0.2, 0.7, 0.7, 0.4, 0.1])
        w = np.array([2, 3, 0, 4, 1, 0])
        i = np.repeat(np.arange(len(y)), w)
        expected = [roc_auc_score(y[i], p[i]), average_precision_score(y[i],
            p[i]), brier_score_loss(y[i], p[i])]
        np.testing.assert_allclose(WeightedRanking(y,
            p).metrics(w.astype(float)), expected, rtol=0, atol=1e-14)

    def test_random_bootstrap(self):
        r = np.random.default_rng(67)
        y = r.integers(0, 2, 200)
        p = np.round(r.random(200), 2)
        a = WeightedRanking(y, p)
        for _ in range(30):
            i = r.integers(0, len(y), len(y))
            w = np.bincount(i, minlength=len(y)).astype(float)
            np.testing.assert_allclose(a.metrics(w), [roc_auc_score(y[i], p[i]),
                average_precision_score(y[i], p[i]), brier_score_loss(y[i],
                p[i])], rtol=0, atol=1e-14)

    def test_constant(self):
        y = np.array([0, 0, 1, 0, 1])
        p = np.full(5, 0.4)
        w = np.ones(5)
        np.testing.assert_allclose(WeightedRanking(y, p).metrics(w), [0.5, 0.4,
            0.24], atol=1e-14)
if __name__ == '__main__':
    unittest.main()
