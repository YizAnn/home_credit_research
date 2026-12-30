"""Development-only, deterministic applicant-level features. No model training."""
import argparse
import json
import platform
import time
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold
from data_exploration import ID, Y, SEED, SCORES, split_data, digest
CAT = ['NAME_CONTRACT_TYPE', 'NAME_INCOME_TYPE', 'NAME_EDUCATION_TYPE',
    'NAME_FAMILY_STATUS', 'NAME_HOUSING_TYPE', 'FLAG_OWN_CAR',
    'FLAG_OWN_REALTY', 'REGION_RATING_CLIENT']
NUM = ['AMT_INCOME_TOTAL', 'AMT_CREDIT', 'AMT_ANNUITY', 'AMT_GOODS_PRICE',
    'DAYS_BIRTH', 'DAYS_EMPLOYED', 'CNT_CHILDREN', 'CNT_FAM_MEMBERS']
A = CAT + NUM + ['age_years', 'employment_years', 'employment_sentinel',
    'credit_income_ratio', 'annuity_income_ratio']
B = A + SCORES + [s + '_missing' for s in SCORES] + ['score_count']
BU = [ID, 'SK_ID_BUREAU', 'DAYS_CREDIT', 'DAYS_CREDIT_UPDATE', 'CREDIT_ACTIVE',
    'CREDIT_CURRENCY', 'CREDIT_DAY_OVERDUE', 'CNT_CREDIT_PROLONG',
    'AMT_CREDIT_SUM', 'AMT_CREDIT_SUM_DEBT', 'AMT_CREDIT_SUM_OVERDUE']
PR = [ID, 'SK_ID_PREV', 'DAYS_DECISION', 'NAME_CONTRACT_STATUS',
    'AMT_APPLICATION', 'AMT_CREDIT', 'AMT_ANNUITY', 'CNT_PAYMENT']

def read_columns(path, cols):
    """Read only required CSV columns after checking the file and schema."""
    if not path.is_file():
        raise FileNotFoundError(path)
    missing = set(cols) - set(pd.read_csv(path, nrows=0).columns)
    if missing:
        raise ValueError(f'{path.name}: missing {sorted(missing)}')
    return pd.read_csv(path, usecols=cols)

def numeric(x):
    """Convert to numeric values and treat nonfinite values as missing."""
    return pd.to_numeric(x, errors='raise').replace([np.inf, -np.inf], np.nan)

def nonnegative(x):
    """Keep nonnegative numeric values; preserve missing values."""
    x = numeric(x)
    return x.where(x >= 0)

def ratio(a, b):
    """Return a ratio only when the denominator is strictly positive."""
    return (a / b.where(b > 0)).replace([np.inf, -np.inf], np.nan)

def unique(d, k):
    """Reject missing or duplicated primary keys."""
    if d[k].isna().any() or d[k].duplicated().any():
        raise ValueError(f'Invalid unique key {k}')

def prepare_main(d):
    """Clean application fields and construct basic and external-score features."""
    unique(d, ID)
    x = d[[ID] + CAT + NUM + SCORES].copy()
    for c in CAT:
        x[c] = x[c].astype(object).mask(x[c].isin(['XNA', 'Unknown']), np.nan)
        if c == 'REGION_RATING_CLIENT':
            x[c] = x[c].map(lambda v: str(int(v)) if pd.notna(v) and v in (1, 2,
                3) else np.nan)
    for c in NUM:
        x[c] = numeric(x[c])
    x['employment_sentinel'] = x.DAYS_EMPLOYED.eq(365243).astype('int8')
    x['DAYS_EMPLOYED'] = x.DAYS_EMPLOYED.where(x.DAYS_EMPLOYED <= 0)
    x['DAYS_BIRTH'] = x.DAYS_BIRTH.where((-x.DAYS_BIRTH / 365.25).between(18,
        100))
    for c in ['AMT_INCOME_TOTAL', 'AMT_CREDIT', 'AMT_ANNUITY',
        'AMT_GOODS_PRICE', 'CNT_CHILDREN', 'CNT_FAM_MEMBERS']:
        x[c] = nonnegative(x[c])
    x['age_years'] = -x.DAYS_BIRTH / 365.25
    x['employment_years'] = -x.DAYS_EMPLOYED / 365.25
    x['credit_income_ratio'] = ratio(x.AMT_CREDIT, x.AMT_INCOME_TOTAL)
    x['annuity_income_ratio'] = ratio(x.AMT_ANNUITY, x.AMT_INCOME_TOTAL)
    for s in SCORES:
        x[s] = numeric(x[s])
        x[s] = x[s].where(x[s].between(0, 1))
        x[s + '_missing'] = x[s].isna().astype('int8')
    x['score_count'] = x[SCORES].notna().sum(axis=1)
    return x[[ID] + B]

def check_split(raw, m):
    """Check frozen membership and five development folds against the manifest."""
    dev, hold = split_data(raw[[ID, Y]])
    dev = dev.sort_values(ID).reset_index(drop=True)
    a = {'dev_n': len(dev), 'holdout_n': len(hold),
        'dev_id_sha256': digest(dev[ID]),
        'holdout_id_sha256': digest(hold[ID]), 'folds': []}
    for i, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True,
        random_state=SEED).split(dev, dev[Y])):
        a['folds'].append({'fold': i, 'train_n': len(tr), 'val_n': len(va),
            'train_id_sha256': digest(dev.iloc[tr][ID]),
            'val_id_sha256': digest(dev.iloc[va][ID])})
    for k, v in a.items():
        if v != m[k]:
            raise ValueError(f'Split mismatch: {k}')
    return (dev, a)

def aggregate(df, kind, ids):
    """Aggregate eligible bureau or previous-application records by applicant."""
    bu = kind == 'bureau'
    unique(df, 'SK_ID_BUREAU' if bu else 'SK_ID_PREV')
    if df[ID].isna().any():
        raise ValueError('Missing parent ID')
    d = df[df[ID].isin(ids)].copy()
    seen = d.groupby(ID).size()
    day = 'DAYS_CREDIT' if bu else 'DAYS_DECISION'
    p = kind + '__'
    dt = numeric(d[day])
    ok = dt.notna() & dt.le(0)
    q = {'source_rows': len(df), 'dev_rows': len(d), 'raw_coverage': len(seen),
        'invalid_origin_date': int((~ok).sum()),
        'origin_day_zero': int(dt.eq(0).sum())}
    if bu:
        u = numeric(d.DAYS_CREDIT_UPDATE)
        good = u.notna() & u.le(0)
        q['invalid_update_date'] = int((~good).sum())
        q['update_day_zero'] = int(u.eq(0).sum())
        ok &= good
    d = d[ok].copy()
    g = d.groupby(ID)
    q['eligible_rows'] = len(d)
    q['excluded_rows'] = q['dev_rows'] - len(d)
    q['eligible_origin_day_zero'] = int(d[day].eq(0).sum())
    if bu:
        q['eligible_update_day_zero'] = int(d.DAYS_CREDIT_UPDATE.eq(0).sum())
        q['eligible_either_day_zero'] = int((d[day].eq(0) | d.DAYS_CREDIT_UPDATE.eq(0)).sum())
    f = pd.DataFrame(index=pd.Index(ids, name=ID))
    f[p + 'raw_history_present'] = f.index.isin(seen.index).astype('int8')
    f[p + 'eligible_count'] = g.size().reindex(f.index, fill_value=0)
    f[p + 'eligible_history_present'] = f[p + 'eligible_count'].gt(0).astype('int8')
    f[p + 'days_since_latest'] = -g[day].max()
    f[p + 'days_since_oldest'] = -g[day].min()
    col, states = ('CREDIT_ACTIVE', ['Active', 'Closed', 'Sold',
        'Bad debt']) if bu else ('NAME_CONTRACT_STATUS', ['Approved',
        'Refused', 'Canceled', 'Unused offer'])
    den = d[col].isin(states).groupby(d[ID]).sum()
    f[p + 'status_known_count'] = den.reindex(f.index, fill_value=0)
    for s in states:
        f[p + 'status_' + s.lower().replace(' ',
            '_') + '_share'] = ratio(d[col].eq(s).groupby(d[ID]).sum(), den)
    money = ['AMT_CREDIT_SUM', 'AMT_CREDIT_SUM_DEBT', 'AMT_CREDIT_SUM_OVERDUE']
    if bu:
        q['eligible_other_currency'] = int((~d.CREDIT_CURRENCY.eq('currency 1')).sum())
    for c in ['CREDIT_DAY_OVERDUE',
        'CNT_CREDIT_PROLONG'] + money if bu else ['AMT_APPLICATION',
        'AMT_CREDIT', 'AMT_ANNUITY', 'CNT_PAYMENT']:
        q.setdefault('negative_numeric_rows',
            {})[c] = int(numeric(d[c]).lt(0).sum())
        v = nonnegative(d[c])
        if bu and c in money:
            v = v.where(d.CREDIT_CURRENCY.eq('currency 1'))
        if not bu and c != 'AMT_APPLICATION':
            v = v.where(d.NAME_CONTRACT_STATUS.eq('Approved'))
        grp = v.groupby(d[ID])
        name = p + c.lower()
        f[name + '_mean'] = grp.mean()
        f[name + '_observed_count'] = grp.count().reindex(f.index, fill_value=0)
        if bu and c in money:
            f[name + '_sum'] = grp.sum(min_count=1)
        if c == 'CREDIT_DAY_OVERDUE':
            f[name + '_max'] = grp.max()
            f[name + '_positive_share'] = ratio(v.gt(0).where(v.notna()).groupby(d[ID]).sum(min_count=1), grp.count())
    assert int(f[p + 'eligible_count'].sum()) == len(d)
    shares = [p + 'status_' + s.lower().replace(' ',
        '_') + '_share' for s in states]
    assert np.allclose(f.loc[f[p + 'status_known_count'] > 0,
        shares].sum(axis=1), 1)
    for c in [c for c in f if c.endswith('_observed_count')]:
        assert f[c].le(f[p + 'eligible_count']).all()
    assert f.loc[f[p + 'eligible_count'].eq(0),
        p + 'days_since_latest'].isna().all()
    q['aggregate_invariants_passed'] = True
    q['eligible_coverage'] = int(f[p + 'eligible_history_present'].sum())
    q['raw_but_no_eligible'] = int((f[p + 'raw_history_present'].eq(1) & f[p + 'eligible_history_present'].eq(0)).sum())
    return (f.drop(columns=[p + 'raw_history_present']).reset_index(), q)

class FeatureBuilder:
    """Build the A, B and C feature groups from the original input tables."""

    def __init__(self, data_dir):
        self.data_dir = Path(data_dir)

    def build(self, manifest):
        """Return applicant features, aligned labels, nested groups and an audit."""
        raw = read_columns(self.data_dir / 'application_train.csv', [ID,
            Y] + CAT + NUM + SCORES)
        dev, split = check_split(raw, manifest)
        x = prepare_main(raw[raw[ID].isin(dev[ID])].drop(columns=Y).sort_values(ID).reset_index(drop=True))
        del raw
        audit = {'split': split, 'history': {}, 'dev_n': len(x)}
        for kind, cols in [('bureau', BU), ('previous_application', PR)]:
            h = read_columns(self.data_dir / (kind + '.csv'), cols)
            agg, q = aggregate(h, kind, x[ID])
            del h
            x = x.merge(agg, on=ID, validate='one_to_one', how='left',
                sort=False)
            del agg
            if len(x) != len(dev) or not x[ID].equals(dev[ID]):
                raise ValueError('Join changed order/count')
            audit['history'][kind] = q
        groups = {'A': A, 'B': B, 'C': [c for c in x if c != ID]}
        if not set(A) < set(B) < set(groups['C']) or any((c == Y or c.startswith('SK_ID') for c in groups['C'])):
            raise ValueError('Invalid group schema')
        if np.isinf(x.select_dtypes(include='number').to_numpy()).any():
            raise ValueError('Infinite feature')
        audit['feature_counts'] = {k: len(v) for k, v in groups.items()}
        return (x, dev[Y], groups, audit)

def make_preprocessor(columns):
    """Build the fold-local numeric and categorical preprocessing pipeline."""
    if any((c == Y or c.startswith('SK_ID') for c in columns)):
        raise ValueError('ID/target not allowed')
    cat = [c for c in columns if c in CAT]
    num = [c for c in columns if c not in CAT]
    return ColumnTransformer([('num', Pipeline([('impute',
        SimpleImputer(strategy='median', add_indicator=True,
        keep_empty_features=True)), ('scale', StandardScaler())]), num),
        ('cat', Pipeline([('impute', SimpleImputer(strategy='constant',
        fill_value='__MISSING__', keep_empty_features=True)), ('encode',
        OneHotEncoder(handle_unknown='ignore'))]), cat)])

def run(a):
    t = time.monotonic()
    a.out.mkdir(parents=True, exist_ok=True)
    x, y, g, q = FeatureBuilder(a.data_dir).build(json.loads(a.manifest.read_text()))
    pd.DataFrame([{'feature': c, 'group_added': next((k for k,
        v in g.items() if c in v)), 'dtype': str(x[c].dtype),
        'missing_n': int(x[c].isna().sum()),
        'missing_rate': float(x[c].isna().mean()),
        'unique_nonmissing': int(x[c].nunique())} for c in g['C']]).to_csv(a.out / 'feature_quality.csv', index=False)
    (a.out / 'feature_groups.json').write_text(json.dumps(g, indent=2))
    pre = make_preprocessor(g['C'])
    z = pre.fit_transform(x.iloc[:5000][g['C']])
    v = pre.transform(x.iloc[5000:6000][g['C']])
    assert all((np.isfinite(i.data if hasattr(i,
        'tocsr') else i).all() for i in [z, v]))
    q['smoke_test'] = {'train_n': 5000, 'validation_n': 1000,
        'columns': z.shape[1], 'finite': True, 'fitted_object_discarded': True}
    q['source_sha256'] = {}
    for name in ['application_train.csv', 'HomeCredit_columns_description.csv',
        'bureau.csv', 'previous_application.csv']:
        with (a.data_dir / name).open('rb') as stream:
            q['source_sha256'][name] = hashlib.file_digest(stream,
                'sha256').hexdigest()
    q['environment'] = {'python': platform.python_version(),
        'numpy': np.__version__, 'pandas': pd.__version__,
        'sklearn': sklearn.__version__}
    q['seconds'] = round(time.monotonic() - t, 2)
    (a.out / 'phase2a_audit.json').write_text(json.dumps(q, indent=2))
    print(json.dumps({k: v for k, v in q.items() if k != 'split'}, indent=2))
    if a.local_features:
        if a.local_features.suffix.lower() != '.csv':
            raise ValueError('Use a private CSV destination')
        a.local_features.parent.mkdir(parents=True, exist_ok=True)
        x.assign(TARGET=y.to_numpy()).to_csv(a.local_features, index=False)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--local-features', type=Path)
    run(p.parse_args())
