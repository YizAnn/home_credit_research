import unittest
import numpy as np
import pandas as pd
from model_comparison import evaluate, tree_frames, BaselineRunner
from applicant_features import make_preprocessor
from tempfile import TemporaryDirectory
from pathlib import Path

class TestPhase3B(unittest.TestCase):

    def test_metrics(self):
        y = np.array([0, 1, 0, 1])
        p = np.array([0.1, 0.8, 0.2, 0.9])
        r = evaluate(y, p, [1, 2, 3, 4])
        self.assertEqual(r['auc'], 1)
        self.assertEqual(r['ap'], 1)
        self.assertEqual(r['precision10'], 1)
        self.assertEqual(r['recall10'], 0.5)

    def test_invalid_probabilities(self):
        with self.assertRaises(ValueError):
            evaluate([0, 1], [0.5, np.nan], [1, 2])

    def test_training_vocab(self):
        a, b = tree_frames(pd.DataFrame({'NAME_CONTRACT_TYPE': ['Cash', 'Cash',
            None], 'age_years': [1.0, 2.0, 3.0]}),
            pd.DataFrame({'NAME_CONTRACT_TYPE': ['Unknown'],
            'age_years': [100.0]}))
        self.assertTrue(b.NAME_CONTRACT_TYPE.isna().all())
        self.assertEqual(list(a.NAME_CONTRACT_TYPE.cat.categories), ['Cash'])

    def test_fold_preprocessor(self):
        a = pd.DataFrame({'age_years': [10.0, 20.0, np.nan],
            'NAME_CONTRACT_TYPE': ['Cash', 'Cash', 'Cash']})
        b = pd.DataFrame({'age_years': [1000.0],
            'NAME_CONTRACT_TYPE': ['Unknown']})
        p = make_preprocessor(list(a))
        p.fit(a)
        p.transform(b)
        self.assertEqual(p.named_transformers_['num'].named_steps['impute'].statistics_[0], 15.0)

    def test_label_exclusion(self):
        for c in ['TARGET', 'SK_ID_CURR']:
            with self.assertRaises(ValueError):
                make_preprocessor([c])

    def test_duplicate_oof(self):
        x = pd.DataFrame({'TARGET': [0, 1, 0, 1], 'SK_ID_CURR': [1, 2, 3, 4]})
        with TemporaryDirectory() as d:
            r = BaselineRunner(x, {}, [], Path(d))
            r.record('m', 'A', 0, [2, 3], [0, 1], [0.2, 0.8], 0)
            with self.assertRaises(ValueError):
                r.record('m', 'A', 1, [2, 3], [0, 1], [0.2, 0.8], 0)
if __name__ == '__main__':
    unittest.main()
