"""Exercise the actual historical feature and CV functions on invented tables.

All applicant IDs and values below are synthetic. No external input is read.
The resulting scores are software checks, never research evidence.
"""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from data_exploration import ID, Y, SEED, SCORES, split_data, digest
from applicant_features import CAT, NUM, FeatureBuilder
from credit_history import PREV, BBID, M, POS, CC, BB, INS, build_d
from model_comparison import BaselineRunner, verify
from course_io import ROOT, load_json


def write_fixture(root: Path, n: int = 320) -> pd.DataFrame:
    """Create seven invented input tables with the required source schemas."""
    rng = np.random.default_rng(71)
    ids = np.arange(1, n + 1, dtype=np.int32)
    y = (ids % 5 == 0).astype(int)
    main = pd.DataFrame({ID: ids, Y: y})
    for name in CAT:
        main[name] = np.where(ids % 3 == 0, 'A', 'B')
    main['REGION_RATING_CLIENT'] = ids % 3 + 1
    for name in NUM:
        main[name] = rng.integers(10, 500, n)
    main['DAYS_BIRTH'] = -rng.integers(8000, 23000, n)
    main['DAYS_EMPLOYED'] = -rng.integers(10, 5000, n)
    main.loc[0, 'DAYS_EMPLOYED'] = 365243
    main.loc[1, 'AMT_INCOME_TOTAL'] = 0
    for score in SCORES:
        main[score] = rng.uniform(0, 1, n)
    main.loc[::9, SCORES[0]] = np.nan
    main.to_csv(root / 'application_train.csv', index=False)
    bureau = pd.DataFrame({ID: ids, BBID: ids + 10000,
                           'DAYS_CREDIT': -365, 'DAYS_CREDIT_UPDATE': -30,
                           'CREDIT_ACTIVE': 'Active',
                           'CREDIT_CURRENCY': 'currency 1',
                           'CREDIT_DAY_OVERDUE': ids % 4,
                           'CNT_CREDIT_PROLONG': 0,
                           'AMT_CREDIT_SUM': 1000,
                           'AMT_CREDIT_SUM_DEBT': 500,
                           'AMT_CREDIT_SUM_OVERDUE': 0})
    bureau.to_csv(root / 'bureau.csv', index=False)
    previous = pd.DataFrame({ID: ids, PREV: ids + 20000,
                             'DAYS_DECISION': -500,
                             'NAME_CONTRACT_STATUS': 'Approved',
                             'AMT_APPLICATION': 1000,
                             'AMT_CREDIT': 950, 'AMT_ANNUITY': 50,
                             'CNT_PAYMENT': 20})
    previous.to_csv(root / 'previous_application.csv', index=False)
    repeated = np.repeat(ids, 2)
    months = np.tile([-2, -8], n)
    monthly = pd.DataFrame({ID: repeated, PREV: repeated + 20000,
                            M: months, 'SK_DPD': repeated % 3,
                            'SK_DPD_DEF': repeated % 2})
    monthly.to_csv(root / (POS + '.csv'), index=False)
    monthly.assign(AMT_BALANCE=50, AMT_CREDIT_LIMIT_ACTUAL=100).to_csv(
        root / (CC + '.csv'), index=False)
    pd.DataFrame({BBID: repeated + 10000, M: months,
                  'STATUS': np.where(repeated % 5 == 0, '1', '0')}).to_csv(
        root / (BB + '.csv'), index=False)
    pd.DataFrame({ID: repeated, PREV: repeated + 20000,
                  'NUM_INSTALMENT_VERSION': 1,
                  'NUM_INSTALMENT_NUMBER': np.tile([1, 2], n),
                  'DAYS_INSTALMENT': np.tile([-100, -250], n),
                  'DAYS_ENTRY_PAYMENT': np.tile([-100, -248], n),
                  'AMT_INSTALMENT': 50, 'AMT_PAYMENT': 50}).to_csv(
        root / (INS + '.csv'), index=False)
    return main[[ID, Y]]


def synthetic_manifest(labels: pd.DataFrame) -> dict:
    """Register the invented split and folds using the historical rules."""
    dev, other = split_data(labels)
    dev = dev.sort_values(ID).reset_index(drop=True)
    folds = []
    splitter = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for i, (tr, va) in enumerate(splitter.split(dev, dev[Y])):
        folds.append(dict(fold=i, train_n=len(tr), val_n=len(va),
                          train_id_sha256=digest(dev.iloc[tr][ID]),
                          val_id_sha256=digest(dev.iloc[va][ID])))
    return dict(dev_n=len(dev), dev_events=int(dev[Y].sum()),
                holdout_n=len(other), dev_id_sha256=digest(dev[ID]),
                holdout_id_sha256=digest(other[ID]), folds=folds)


def run_demo(out: Path) -> dict:
    """Validate the 122-feature pipeline and three models on synthetic data.

    Fit one historical baseline configuration per family in each of five
    invented folds of the D information set. The actual historical matrix
    and holdout are never opened.
    """
    with TemporaryDirectory(prefix='credit_synthetic_') as tmp:
        data = Path(tmp)
        labels = write_fixture(data)
        manifest = synthetic_manifest(labels)
        features, target, groups, _ = FeatureBuilder(data).build(manifest)
        additional, _ = build_d(data, features[ID].to_numpy(),
                                chunk_size=127, nparts=3)
        features = features.merge(additional, on=ID, how='left',
                                  validate='one_to_one', sort=False)
        groups['D'] = [c for c in features if c != ID]
        frozen_groups = load_json(ROOT / 'outputs/feature_groups_abcd.json')
        if groups != frozen_groups:
            raise ValueError('Synthetic feature names/order differ from D schema')
        features[Y] = target.to_numpy()
        # Exercise actual CSV round-trip, not only in-memory frames.
        features.to_csv(data / 'invented_development.csv', index=False)
        features = pd.read_csv(data / 'invented_development.csv')
        folds = verify(features, groups, manifest)
        runner = BaselineRunner(features, {'D': groups['D']}, folds, out)
        with threadpool_limits(limits=1):
            runner.run(['logistic', 'random_forest', 'lightgbm'])
        if runner.failures or len(runner.rows) != 20:
            raise RuntimeError('Synthetic baseline checks failed')
        if not all(np.isfinite(p).all() for p in runner.oof.values()):
            raise RuntimeError('Synthetic OOF prediction coverage failed')
    receipt = {'scope': 'synthetic software test, not study evidence',
               'invented_applications': len(labels),
               'invented_development_rows': manifest['dev_n'],
               'feature_counts': {k: len(v) for k, v in groups.items()},
               'completed_folds_including_constant': len(runner.rows),
               'synthetic_model_fits': 15,
               'real_model_fits': 0, 'real_holdout_reads': 0,
               'status': 'passed'}
    (out / 'demo_receipt.json').write_text(json.dumps(receipt, indent=2),
                                         encoding='utf-8')
    return receipt
