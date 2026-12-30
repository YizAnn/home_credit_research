import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from credit_history import *

class TestD(unittest.TestCase):

    def test_ownership_across_sources(self):
        a = pd.DataFrame({PREV: [1, 2], ID: [10, 20]})
        b = pd.DataFrame({PREV: [1, 2, 3, 3], ID: [11, 20, 30, 31]})
        self.assertEqual(set(conflicts([owners(a), owners(b)])), {1, 3})

    def test_month_dedup(self):
        a = pd.DataFrame({PREV: [1, 1, 2, 2, 3], M: [-1] * 5, ID: [10] * 5,
            'SK_DPD': [0, 0, 1, 2, 3]})
        q = {}
        d = unique_months(a, PREV, q)
        self.assertEqual(set(d[PREV]), {1, 3})
        self.assertEqual(q['exact_projected_duplicate_rows'], 1)
        self.assertEqual(q['conflicting_month_keys'], 1)

    def test_bureau_status_and_window(self):
        a = pd.DataFrame({BBID: [1] * 5 + [2], ID: [10] * 6, M: [-1, -2, -3, -7,
            0, -1], 'STATUS': ['0', 'X', 'C', '5', '1', 'X']})
        q = {}
        d = monthly(a, [10, 11], BB, q).set_index(ID)
        p = BB + '__'
        self.assertEqual(d.loc[10, p + 'month_count'], 5)
        self.assertEqual(d.loc[10, p + 'all_adverse_status_known_count'], 2)
        self.assertEqual(d.loc[10, p + 'all_adverse_status_share'], 0.5)
        self.assertEqual(d.loc[10, p + 'last6_adverse_status_share'], 0)
        self.assertTrue(np.isnan(d.loc[11, p + 'all_adverse_status_share']))
        self.assertEqual(d.loc[11, p + 'month_count'], 0)

    def test_card_balance(self):
        a = pd.DataFrame({PREV: [1] * 4, ID: [10] * 4, M: [-1, -2, -3, -4],
            'SK_DPD': [0, 2, 3, -1], 'SK_DPD_DEF': [0, 1, 0, 0],
            'AMT_BALANCE': [-1, 10, 2, 4], 'AMT_CREDIT_LIMIT_ACTUAL': [10, 5,
            0, 4]})
        d = monthly(a, [10], CC, {})
        p = CC + '__'
        self.assertEqual(d.loc[0,
            p + 'nonnegative_balance_to_limit_observed_count'], 2)
        self.assertEqual(d.loc[0, p + 'nonnegative_balance_to_limit_mean'], 1.5)
        self.assertAlmostEqual(d.loc[0, p + 'all_dpd_positive_share'], 2 / 3)

    def test_partial_payment_and_dates(self):
        a = pd.DataFrame({ID: [10] * 5, PREV: [1] * 5,
            'NUM_INSTALMENT_VERSION': [1] * 5, 'NUM_INSTALMENT_NUMBER': [1, 1,
            1, 2, 3], 'DAYS_INSTALMENT': [-10, -10, -10, -2, -1],
            'DAYS_ENTRY_PAYMENT': [-12, -8, -8, 1, np.nan],
            'AMT_INSTALMENT': [100] * 5, 'AMT_PAYMENT': [40, 60, 60, 100,
            np.nan]})
        q = {}
        d = installments(a, [10, 11], q)
        p = INS + '__'
        self.assertEqual(q['exact_duplicate_rows'], 1)
        self.assertEqual(q['multi_payment_keys'], 1)
        self.assertEqual(q['invalid_due_or_payment_time_rows'], 2)
        self.assertEqual(d.loc[0, p + 'record_count'], 2)
        self.assertEqual(d.loc[0, p + 'all_late_record_share'], 0.5)
        self.assertTrue(np.isnan(d.loc[1, p + 'all_late_record_share']))

    def test_partition_across_chunks(self):
        a = pd.DataFrame({PREV: [1, 2, 1, 3, 1], ID: [10, 11, 10, 11, 10],
            M: [-1, -1, -1, -2, -2], 'SK_DPD': [2, 0, 2, 0, 0],
            'SK_DPD_DEF': [0] * 5})
        with tempfile.TemporaryDirectory() as t:
            for j, chunk in enumerate([a.iloc[:2], a.iloc[2:]]):
                store_partition(chunk, Path(t), POS, j, 2)
            out = []
            q = {}
            for k in range(2):
                part = load_partition(Path(t), POS, k)
                pa = {}
                out.append(monthly(part, np.array([10 + k]), POS, pa))
                add_audit(q, pa)
            direct_q = {}
            direct = monthly(a, [10, 11], POS, direct_q)
            pd.testing.assert_frame_equal(pd.concat(out, ignore_index=True),
                direct, check_dtype=False)
            self.assertEqual(q, direct_q)

    def test_d_no_id_target(self):
        with self.assertRaises(ValueError):
            make_preprocessor([ID, 'x'])
        with self.assertRaises(ValueError):
            make_preprocessor([Y, 'x'])
if __name__ == '__main__':
    unittest.main()
