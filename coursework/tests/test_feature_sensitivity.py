import unittest
import numpy as np
import pandas as pd
from feature_sensitivity import *

class Phase4CTests(unittest.TestCase):

    def bureau(self):
        return pd.DataFrame({ID: [1, 1, 1, 2], BBID: [11, 12, 13, 21],
            'DAYS_CREDIT': [-20, 0, -1, -15], 'DAYS_CREDIT_UPDATE': [-1, -2, 0,
            1], 'CREDIT_ACTIVE': ['Active'] * 4,
            'CREDIT_CURRENCY': ['currency 1', 'currency 1', 'currency 2',
            'currency 1'], 'CREDIT_DAY_OVERDUE': [0] * 4,
            'CNT_CREDIT_PROLONG': [0] * 4, 'AMT_CREDIT_SUM': [100] * 4,
            'AMT_CREDIT_SUM_DEBT': [-40, 20, -500, 10],
            'AMT_CREDIT_SUM_OVERDUE': [0] * 4})

    def test_strict_time(self):
        d = self.bureau()
        a, _ = aggregate_variant(d, 'bureau', np.array([1, 2]), strict=True)
        self.assertEqual(a['bureau__eligible_count'].tolist(), [1, 0])

    def test_signed_debt(self):
        a, _ = aggregate_variant(self.bureau(), 'bureau', np.array([1, 2]),
            negative=True)
        self.assertEqual(a.loc[0, 'bureau__amt_credit_sum_debt_sum'], -20)
        self.assertEqual(a.loc[0, 'bureau__amt_credit_sum_debt_observed_count'],
            2)

    def test_signed_cc(self):
        a = pd.DataFrame({PREV: [1] * 3, ID: [10] * 3, M: [-1, -2, -3],
            'SK_DPD': [0] * 3, 'SK_DPD_DEF': [0] * 3, 'AMT_BALANCE': [-1, 10,
            2], 'AMT_CREDIT_LIMIT_ACTUAL': [10, 5, 0]})
        z = signed_cc(a, [10])
        self.assertAlmostEqual(z.loc[0,
            CC + '__nonnegative_balance_to_limit_mean'], 0.95)
        self.assertEqual(z.loc[0,
            CC + '__nonnegative_balance_to_limit_observed_count'], 2)

    def test_bill_rates(self):
        d = pd.DataFrame({ID: [1] * 5, PREV: [2] * 5,
            'NUM_INSTALMENT_VERSION': [1] * 5, 'NUM_INSTALMENT_NUMBER': [1, 1,
            1, 2, 3], 'DAYS_INSTALMENT': [-10, -10, -10, -5, -2],
            'DAYS_ENTRY_PAYMENT': [-12, -8, -8, -6, 1],
            'AMT_INSTALMENT': [100] * 5, 'AMT_PAYMENT': [40, 60, 60, 100,
            100]})
        z = bill_rates(d, np.array([1, 3]))
        self.assertEqual(z.loc[0, INS + '__all_late_record_known_count'], 2)
        self.assertEqual(z.loc[0, INS + '__all_late_record_share'], 0.5)
        self.assertTrue(pd.isna(z.loc[1, INS + '__all_late_record_share']))

