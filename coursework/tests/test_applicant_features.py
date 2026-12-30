import sys
import unittest
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from applicant_features import *

class Tests(unittest.TestCase):

    def main_sample(self):
        x = pd.DataFrame({c: ['test', 'test'] for c in CAT})
        x['REGION_RATING_CLIENT'] = [1, 3]
        for c in NUM:
            x[c] = [10.0, 20.0]
        for c in SCORES:
            x[c] = [0.5, 1.5]
        x[ID] = [1, 2]
        x['DAYS_BIRTH'] = [-10000, -20000]
        x['DAYS_EMPLOYED'] = [365243, -200]
        x['AMT_INCOME_TOTAL'] = [0, 100]
        x['AMT_CREDIT'] = [50, 50]
        x['NAME_FAMILY_STATUS'] = ['XNA', 'Single']
        return x

    def bureau(self):
        return pd.DataFrame({ID: [1, 1, 1, 2, 4], 'SK_ID_BUREAU': [11, 12, 13,
            21, 41], 'DAYS_CREDIT': [-20, -50, -100, -15, -1],
            'DAYS_CREDIT_UPDATE': [-1, 2, -2, 3, -1],
            'CREDIT_ACTIVE': ['Active', 'Closed', 'Closed', 'Active',
            'Closed'], 'CREDIT_CURRENCY': ['currency 1', 'currency 1',
            'currency 2', 'currency 1', 'currency 1'],
            'CREDIT_DAY_OVERDUE': [5, 100, 0, 0, 0], 'CNT_CREDIT_PROLONG': [0,
            0, 0, 0, 0], 'AMT_CREDIT_SUM': [100, 900, 300, 50, 10],
            'AMT_CREDIT_SUM_DEBT': [40, 900, 20, 0, 0],
            'AMT_CREDIT_SUM_OVERDUE': [5, 900, 0, 0, 0]})

    def test_main_clean(self):
        x = prepare_main(self.main_sample())
        self.assertTrue(pd.isna(x.loc[0, 'DAYS_EMPLOYED']))
        self.assertEqual(x.loc[0, 'employment_sentinel'], 1)
        self.assertTrue(pd.isna(x.loc[0, 'credit_income_ratio']))
        self.assertEqual(x.loc[1, 'credit_income_ratio'], 0.5)
        self.assertTrue(pd.isna(x.loc[1, 'EXT_SOURCE_1']))
        self.assertTrue(pd.isna(x.loc[0, 'NAME_FAMILY_STATUS']))
        self.assertEqual(list(x), [ID] + B)

    def test_future_currency(self):
        x, q = aggregate(self.bureau(), 'bureau', pd.Series([1, 2, 3]))
        x = x.set_index(ID)
        p = 'bureau__'
        self.assertEqual(q['excluded_rows'], 2)
        self.assertEqual(q['raw_but_no_eligible'], 1)
        self.assertEqual(x.loc[1, p + 'eligible_count'], 2)
        self.assertEqual(x.loc[1, p + 'amt_credit_sum_sum'], 100)
        self.assertEqual(x.loc[1, p + 'credit_day_overdue_max'], 5)
        self.assertEqual(x.loc[1, p + 'credit_day_overdue_positive_share'], 0.5)
        self.assertNotIn(p + 'raw_history_present', x)

    def test_no_history(self):
        x, q = aggregate(self.bureau(), 'bureau', pd.Series([1, 2, 3]))
        x = x.set_index(ID)
        p = 'bureau__'
        self.assertEqual(x.loc[3, p + 'eligible_count'], 0)
        self.assertTrue(pd.isna(x.loc[3, p + 'amt_credit_sum_sum']))
        self.assertTrue(pd.isna(x.loc[2, p + 'status_active_share']))
        self.assertEqual(x.loc[2, p + 'eligible_history_present'], 0)

    def test_previous_status(self):
        d = pd.DataFrame({ID: [1, 1, 1], 'SK_ID_PREV': [1, 2, 3],
            'DAYS_DECISION': [-10, -20, 1],
            'NAME_CONTRACT_STATUS': ['Approved', 'Refused', 'Approved'],
            'AMT_APPLICATION': [100, 200, 999], 'AMT_CREDIT': [90, 0, 999],
            'AMT_ANNUITY': [9, 0, 99], 'CNT_PAYMENT': [10, 0, 10]})
        x, q = aggregate(d, 'previous_application', pd.Series([1, 2]))
        p = 'previous_application__'
        self.assertEqual(x.loc[0, p + 'amt_application_mean'], 150)
        self.assertEqual(x.loc[0, p + 'amt_credit_mean'], 90)
        self.assertEqual(x.loc[0, p + 'status_approved_share'], 0.5)
        self.assertEqual(q['excluded_rows'], 1)

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            aggregate(pd.concat([self.bureau(), self.bureau().iloc[:1]]),
                'bureau', pd.Series([1]))

    def test_input_schema(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'x.csv'
            path.write_text('a\n1\n')
            with self.assertRaises(ValueError):
                read_columns(path, ['b'])
            with self.assertRaises(FileNotFoundError):
                read_columns(Path(d) / 'missing.csv', ['b'])

    def test_preprocessing(self):
        x = pd.DataFrame({'AMT_CREDIT': [1.0, 3.0, np.nan],
            'NAME_INCOME_TYPE': ['A', 'A', np.nan]})
        v = pd.DataFrame({'AMT_CREDIT': [100.0, np.nan],
            'NAME_INCOME_TYPE': ['new', 'A']})
        p = make_preprocessor(list(x))
        p.fit(x)
        p.transform(v)
        self.assertEqual(p.named_transformers_['num']['impute'].statistics_[0],
            2.0)
        self.assertNotIn('new',
            p.named_transformers_['cat']['encode'].categories_[0])

    def test_id_exclusion(self):
        for c in [ID, Y, 'SK_ID_PREV']:
            with self.assertRaises(ValueError):
                make_preprocessor([c])
if __name__ == '__main__':
    unittest.main()
