import json
import unittest
from pathlib import Path
import pandas as pd
from model_selection import validate_config, choose

class TestTuning(unittest.TestCase):

    def test_config(self):
        validate_config(json.loads((Path(__file__).resolve().parents[1] / 'configs/phase4a.json').read_text()))

    def test_selection(self):
        s = pd.DataFrame(dict(folds=[5, 5, 4, 5], auc_mean=[0.75, 0.75, 0.9,
            0.74], rank=[1, 0, 0, 0], logloss_mean=[0.2, 0.3, 0.1, 0.1],
            candidate=['a', 'b', 'c', 'd']))
        self.assertEqual(choose(s).candidate, 'b')

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            choose(pd.DataFrame({'folds': [4]}))

    def test_bad_config(self):
        c = json.loads((Path(__file__).resolve().parents[1] / 'configs/phase4a.json').read_text())
        c['candidates']['logistic'][1]['overrides']['class_weight'] = 'balanced'
        with self.assertRaises(AssertionError):
            validate_config(c)
