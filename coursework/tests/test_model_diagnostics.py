import unittest
import json
from pathlib import Path
import numpy as np
from model_diagnostics import calibrate, apply, choose, remove

class Phase4BTests(unittest.TestCase):

    def test_calibrators(self):
        p = np.linspace(0.01, 0.9, 200)
        y = (np.arange(200) % 3 == 0).astype(int)
        for m in ['raw', 'sigmoid', 'isotonic']:
            q = apply(m, calibrate(m, p, y), p[::-1])
            self.assertEqual(q.shape, p.shape)
            self.assertTrue(np.isfinite(q).all())
            self.assertTrue(((q >= 0) & (q <= 1)).all())

    def test_raw_identity(self):
        p = np.array([0.0, 0.1, 1.0])
        np.testing.assert_array_equal(apply('raw', None, p), p)

    def test_tie_rule(self):
        r = [{'method': 'raw', 'logloss': 0.20008}, {'method': 'sigmoid',
            'logloss': 0.2}, {'method': 'isotonic', 'logloss': 0.20003}]
        self.assertEqual(choose(r), 'raw')
        r[0]['logloss'] = 0.201
        self.assertEqual(choose(r), 'sigmoid')

    def test_source_sets(self):
        root = Path(__file__).resolve().parents[1]
        g = json.loads((root / 'outputs/feature_groups_abcd.json').read_text())
        cfg = json.loads((root / 'configs/phase4b.json').read_text())
        for s in cfg['sources']:
            self.assertTrue(remove(g, s, cfg))
            self.assertTrue(remove(g, s, cfg) <= set(g['D']))
        self.assertEqual(len(remove(g, 'external_scores', cfg)), 7)
        self.assertEqual(remove(g, 'bureau_combined', cfg), remove(g, 'bureau',
            cfg) | remove(g, 'bureau_balance', cfg))
        self.assertTrue({'DAYS_BIRTH', 'age_years'} <= remove(g,
            'selected_proxies', cfg))
if __name__ == '__main__':
    unittest.main()
