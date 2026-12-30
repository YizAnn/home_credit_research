"""D features on fixed development set; no model training. Private temporary files only."""
import argparse
import hashlib
import json
import tempfile
import time
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from applicant_features import FeatureBuilder, ID, Y, ratio, unique, make_preprocessor
PREV = 'SK_ID_PREV'
BBID = 'SK_ID_BUREAU'
M = 'MONTHS_BALANCE'
POS = 'POS_CASH_balance'
CC = 'credit_card_balance'
BB = 'bureau_balance'
INS = 'installments_payments'
SCHEMAS = {POS: {PREV: 'int32', ID: 'int32', M: 'int16', 'SK_DPD': 'float32',
    'SK_DPD_DEF': 'float32'}, CC: {PREV: 'int32', ID: 'int32', M: 'int16',
    'SK_DPD': 'float32', 'SK_DPD_DEF': 'float32', 'AMT_BALANCE': 'float64',
    'AMT_CREDIT_LIMIT_ACTUAL': 'float64'}, BB: {BBID: 'int32', M: 'int16',
    'STATUS': 'category'}, INS: {PREV: 'int32', ID: 'int32',
    'NUM_INSTALMENT_VERSION': 'float64', 'NUM_INSTALMENT_NUMBER': 'int32',
    'DAYS_INSTALMENT': 'float64', 'DAYS_ENTRY_PAYMENT': 'float64',
    'AMT_INSTALMENT': 'float64', 'AMT_PAYMENT': 'float64'}}

def read_source(root, name):
    s = SCHEMAS[name]
    p = root / (name + '.csv')
    if name == INS and (not p.exists()):
        with zipfile.ZipFile(root / (name + '.zip')) as z, z.open(name + '.csv') as f:
            return pd.read_csv(f, usecols=list(s), dtype=s)
    return pd.read_csv(p, usecols=list(s), dtype=s)

def owners(d):
    """Summarize the minimum and maximum owner ID of each previous loan."""
    return d.groupby(PREV, sort=False)[ID].agg(['min', 'max'])

def conflicts(maps):
    """Identify loans with inconsistent owners across historical sources."""
    z = pd.concat(maps).groupby(level=0).agg({'min': 'min', 'max': 'max'})
    return z.index[z['min'] != z['max']]

def unique_months(d, key, q):
    """Deduplicate projected records and remove conflicting loan-month keys."""
    q['exact_projected_duplicate_rows'] = int(d.duplicated().sum())
    d = d.drop_duplicates()
    m = d.duplicated([key, M], keep=False)
    q['conflicting_month_rows'] = int(m.sum())
    q['conflicting_month_keys'] = int(d.loc[m, [key,
        M]].drop_duplicates().shape[0])
    return d.loc[~m].copy()

def count(f, n, s):
    f[n] = s.reindex(f.index, fill_value=0).astype('int32')

def stats(f, p, d, v):
    v = v.where(np.isfinite(v))
    g = v.groupby(d[ID], sort=False)
    count(f, p + '_observed_count', g.count())
    f[p + '_mean'] = g.mean()
    f[p + '_max'] = g.max()

def rate(f, p, d, valid, event):
    """Aggregate event shares using only eligible denominator records."""
    den = valid.groupby(d[ID], sort=False).sum()
    num = (valid & event).groupby(d[ID], sort=False).sum()
    count(f, p + '_known_count', den)
    f[p + '_share'] = ratio(num, den)
    assert f[p + '_share'].dropna().between(0, 1).all()

def monthly(d, ids, name, q, include_zero=False):
    """Construct all-history and recent-window monthly account features."""
    key = BBID if name == BB else PREV
    p = name + '__'
    f = pd.DataFrame(index=pd.Index(ids, name=ID))
    q['zero_month_rows'] = int(d[M].eq(0).sum())
    q['positive_month_rows'] = int(d[M].gt(0).sum())
    d = unique_months(d[d[M].le(0 if include_zero else -1)], key, q)
    q['eligible_rows'] = len(d)
    g = d.groupby(ID, sort=False)
    count(f, p + 'month_count', g.size())
    count(f, p + 'loan_count', g[key].nunique())
    q['coverage'] = int(f[p + 'month_count'].gt(0).sum())
    assert f[p + 'month_count'].sum() == len(d)
    for w in [None, 6, 12]:
        a = d if w is None else d[d[M].ge(-w)]
        prefix = p + ('all' if w is None else f'last{w}')
        if name == BB:
            rate(f, prefix + '_adverse_status', a,
                a.STATUS.isin(list('012345')), a.STATUS.isin(list('12345')))
        else:
            v = a.SK_DPD
            rate(f, prefix + '_dpd_positive', a,
                v.notna() & np.isfinite(v) & v.ge(0), v.gt(0))
    if name == BB:
        q['status_counts'] = {str(k): int(v) for k,
            v in d.STATUS.value_counts(dropna=False).items()}
    else:
        q['negative_dpd_rows'] = int(d.SK_DPD.lt(0).sum())
        stats(f, p + 'dpd', d, d.SK_DPD.where(d.SK_DPD.ge(0)))
        stats(f, p + 'dpd_def', d, d.SK_DPD_DEF.where(d.SK_DPD_DEF.ge(0)))
        if name == CC:
            q['negative_balance_rows'] = int(d.AMT_BALANCE.lt(0).sum())
            q['nonpositive_limit_rows'] = int(d.AMT_CREDIT_LIMIT_ACTUAL.le(0).sum())
            stats(f, p + 'nonnegative_balance_to_limit', d,
                ratio(d.AMT_BALANCE.where(d.AMT_BALANCE.ge(0)),
                d.AMT_CREDIT_LIMIT_ACTUAL))
    return f.reset_index()
BILL = [ID, PREV, 'NUM_INSTALMENT_VERSION', 'NUM_INSTALMENT_NUMBER',
    'DAYS_INSTALMENT']

def installments(d, ids, q):
    """Aggregate eligible installment records and record-level late payments."""
    p = INS + '__'
    f = pd.DataFrame(index=pd.Index(ids, name=ID))
    valid = d.DAYS_INSTALMENT.le(0) & d.DAYS_ENTRY_PAYMENT.le(0) & np.isfinite(d.DAYS_INSTALMENT) & np.isfinite(d.DAYS_ENTRY_PAYMENT)
    q['invalid_due_or_payment_time_rows'] = int((~valid).sum())
    q['missing_payment_date_rows'] = int(d.DAYS_ENTRY_PAYMENT.isna().sum())
    q['missing_payment_amount_rows'] = int(d.AMT_PAYMENT.isna().sum())
    q['day_zero_rows'] = int((d.DAYS_INSTALMENT.eq(0) | d.DAYS_ENTRY_PAYMENT.eq(0)).sum())
    d = d[valid].copy()
    q['exact_duplicate_rows'] = int(d.duplicated().sum())
    d = d.drop_duplicates()
    q['eligible_record_rows'] = len(d)
    a = d.dropna(subset=BILL)
    dup = a.duplicated(BILL, keep=False)
    g = a.loc[dup].groupby(BILL, sort=False)
    size = g.size()
    q['versioned_schedule_keys'] = int((~dup).sum()) + len(size)
    q['multi_payment_keys'] = len(size)
    q['records_in_multi_payment_keys'] = int(dup.sum())
    q['inconsistent_prescribed_amount_keys'] = int(g.AMT_INSTALMENT.nunique(dropna=True).gt(1).sum())
    q['incomplete_schedule_key_rows'] = len(d) - len(a)
    del a, dup, g, size
    gv = d.groupby(ID, sort=False)
    count(f, p + 'record_count', gv.size())
    count(f, p + 'loan_count', gv[PREV].nunique())
    q['coverage'] = int(f[p + 'record_count'].gt(0).sum())
    assert f[p + 'record_count'].sum() == len(d)
    delay = d.DAYS_ENTRY_PAYMENT - d.DAYS_INSTALMENT
    for w in [None, 180, 365]:
        m = d.DAYS_INSTALMENT.ge(-w) if w else pd.Series(True, index=d.index)
        a = d[m]
        v = delay[m]
        rate(f, p + ('all' if w is None else f'due_last{w}d') + '_late_record',
            a, v.notna(), v.gt(0))
    stats(f, p + 'positive_delay_days_record', d, delay.clip(lower=0))
    stats(f, p + 'payment_amount_record', d,
        d.AMT_PAYMENT.where(d.AMT_PAYMENT.ge(0)))
    q['negative_payment_amount_rows'] = int(d.AMT_PAYMENT.lt(0).sum())
    q['negative_prescribed_amount_rows'] = int(d.AMT_INSTALMENT.lt(0).sum())
    return f.reset_index()

def source_chunks(root, name, chunk_size):
    """Stream projected columns with explicitly registered data types."""
    s = SCHEMAS[name]
    path = root / (name + '.csv')
    if name == INS and (not path.exists()):
        with zipfile.ZipFile(root / (name + '.zip')) as z, z.open(name + '.csv') as f:
            yield from pd.read_csv(f, usecols=list(s), dtype=s,
                chunksize=chunk_size)
    else:
        yield from pd.read_csv(path, usecols=list(s), dtype=s,
            chunksize=chunk_size)

def store_partition(d, tmp, name, j, nparts):
    """Write local temporary partitions by applicant ID modulo partition count."""
    for k, v in d.groupby(d[ID] % nparts, sort=False):
        v.to_pickle(tmp / f'{name}_{k}_{j}.pkl')

def load_partition(tmp, name, k):
    """Read a single temporary partition, including empty partitions."""
    paths = sorted(tmp.glob(f'{name}_{k}_*.pkl'))
    if not paths:
        return pd.DataFrame({c: pd.Series(dtype=t) for c,
            t in SCHEMAS[name].items()}).assign(**{ID: pd.Series(dtype='int32')})
    return pd.concat([pd.read_pickle(p) for p in paths], ignore_index=True)

def add_audit(a, b):
    """Recursively sum counts from disjoint applicant partitions."""
    for k, v in b.items():
        if isinstance(v, dict):
            add_audit(a.setdefault(k, {}), v)
        else:
            a[k] = a.get(k, 0) + v

def build_d(root, ids, chunk_size=400000, nparts=12):
    """Construct D features using chunked ingestion and applicant partitions."""
    root = Path(root)
    q = {}
    parts = []
    prev = pd.read_csv(root / 'previous_application.csv', usecols=[PREV, ID,
        'DAYS_DECISION'], dtype={PREV: 'int32', ID: 'int32'})
    unique(prev, PREV)
    maps = [owners(prev)]
    pmap = prev.set_index(PREV)[ID]
    pdate = prev.set_index(PREV).DAYS_DECISION
    with tempfile.TemporaryDirectory(prefix='hc2b_') as td:
        tmp = Path(td)
        for name in [POS, CC, INS]:
            t = time.monotonic()
            a = q[name] = {'source_rows': 0, 'dev_rows': 0}
            local = []
            for j, d in enumerate(source_chunks(root, name, chunk_size)):
                a['source_rows'] += len(d)
                local.append(owners(d))
                d = d[d[ID].isin(ids)]
                a['dev_rows'] += len(d)
                store_partition(d, tmp, name, j, nparts)
            maps.append(pd.concat(local).groupby(level=0).agg({'min': 'min',
                'max': 'max'}))
            del local, d
            print(name, 'partitioned', a, round(time.monotonic() - t, 2),
                flush=True)
        bad = conflicts(maps)
        q['cross_source_conflicting_prev_ids'] = len(bad)
        del maps, prev
        for name in [POS, CC, INS]:
            a = q[name]
            pieces = []
            for k in range(nparts):
                d = load_partition(tmp, name, k)
                pa = {'raw_coverage': int(d[ID].nunique())}
                p = d[PREV].map(pmap)
                dt = d[PREV].map(pdate)
                pa['unmatched_previous_rows'] = int(p.isna().sum())
                pa['owner_conflict_rows'] = int(d[PREV].isin(bad).sum())
                pa['matched_invalid_decision_rows'] = int((p.notna() & ~dt.le(0)).sum())
                ok = ~d[PREV].isin(bad) & (p.isna() | dt.le(0))
                d = d[ok]
                pa['rows_after_owner_and_decision_checks'] = len(d)
                del p, dt, ok
                k_ids = ids[ids % nparts == k]
                pieces.append(installments(d, k_ids,
                    pa) if name == INS else monthly(d, k_ids, name, pa))
                add_audit(a, pa)
                del d
            parts.append(pd.concat(pieces, ignore_index=True))
            del pieces
            print(name, 'aggregated', a, flush=True)
        b = pd.read_csv(root / 'bureau.csv', usecols=[ID, BBID, 'DAYS_CREDIT',
            'DAYS_CREDIT_UPDATE'], dtype={ID: 'int32', BBID: 'int32'})
        unique(b, BBID)
        bm = b.set_index(BBID)[ID]
        valid = b[b.DAYS_CREDIT.le(0) & b.DAYS_CREDIT_UPDATE.le(0) & b[ID].isin(ids)]
        vm = valid.set_index(BBID)[ID]
        del b, valid
        devkeys = bm.index[bm.isin(ids)]
        a = q[BB] = {'source_rows': 0, 'unmatched_bureau_rows': 0,
            'matched_dev_rows': 0, 'rows_after_eligible_bureau_link': 0}
        for j, d in enumerate(source_chunks(root, BB, chunk_size)):
            a['source_rows'] += len(d)
            a['unmatched_bureau_rows'] += int((~d[BBID].isin(bm.index)).sum())
            a['matched_dev_rows'] += int(d[BBID].isin(devkeys).sum())
            d = d[d[BBID].isin(vm.index)].copy()
            d[ID] = d[BBID].map(vm).astype('int32')
            a['rows_after_eligible_bureau_link'] += len(d)
            store_partition(d, tmp, BB, j, nparts)
        del d, bm, vm, devkeys
        pieces = []
        for k in range(nparts):
            d = load_partition(tmp, BB, k)
            pa = {'raw_coverage': int(d[ID].nunique())}
            pieces.append(monthly(d, ids[ids % nparts == k], BB, pa))
            add_audit(a, pa)
            del d
        parts.append(pd.concat(pieces, ignore_index=True))
        del pieces
        print(BB, 'aggregated', a, flush=True)
    f = pd.DataFrame({ID: ids})
    for part in parts:
        f = f.merge(part, on=ID, how='left', validate='one_to_one', sort=False)
    assert np.array_equal(f[ID], ids) and (not f[ID].duplicated().any())
    return (f, q)

def run(args):
    start = time.monotonic()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    old = json.loads(args.phase2a_audit.read_text())
    x, y, groups, a = FeatureBuilder(args.data_dir).build(json.loads(args.manifest.read_text()))
    assert a['split'] == old['split'] and a['history'] == old['history']
    assert groups == json.loads(args.phase2a_groups.read_text())
    print('Phase2A verified', flush=True)
    for name, expected in old['source_sha256'].items():
        with (args.data_dir / name).open('rb') as f:
            assert hashlib.file_digest(f,
                'sha256').hexdigest() == expected, name
    d, q = build_d(args.data_dir, x[ID].to_numpy())
    x = x.merge(d, on=ID, how='left', validate='one_to_one', sort=False)
    assert x[ID].equals(d[ID])
    groups['D'] = [c for c in x if c != ID]
    new = [c for c in groups['D'] if c not in groups['C']]
    assert set(groups['C']) < set(groups['D']) and (not any((c.startswith('SK_ID') or c == Y for c in groups['D'])))
    assert not np.isinf(x[new].to_numpy()).any()
    pd.DataFrame([{'feature': c, 'missing_n': int(x[c].isna().sum()),
        'missing_rate': float(x[c].isna().mean()),
        'unique_nonmissing': int(x[c].nunique()), 'min': x[c].min(),
        'max': x[c].max()} for c in new]).to_csv(out / 'd_feature_quality.csv',
        index=False)
    (out / 'feature_groups_abcd.json').write_text(json.dumps(groups, indent=2))
    pre = make_preprocessor(groups['D'])
    z = pre.fit_transform(x.iloc[:5000][groups['D']])
    v = pre.transform(x.iloc[5000:6000][groups['D']])
    assert all((np.isfinite(i.data if hasattr(i,
        'tocsr') else i).all() for i in [z, v]))
    q = {'phase2a_reproduced': True, 'split': a['split'], 'sources': q,
        'feature_counts': {k: len(v) for k, v in groups.items()},
        'preprocess_smoke': {'train_n': 5000, 'validation_n': 1000,
        'encoded_columns': z.shape[1]}, 'source_sha256': {}}
    for name in [POS, CC, BB, INS]:
        path = args.data_dir / (name + '.csv')
        path = path if path.exists() else args.data_dir / (name + '.zip')
        with path.open('rb') as f:
            q['source_sha256'][path.name] = hashlib.file_digest(f,
                'sha256').hexdigest()
    q['seconds'] = round(time.monotonic() - start, 2)
    (out / 'phase2b_audit.json').write_text(json.dumps(q, indent=2))
    print('COMPLETE', q['feature_counts'], q['seconds'], flush=True)
    if args.local_features:
        args.local_features.parent.mkdir(parents=True, exist_ok=True)
        x.assign(TARGET=y.to_numpy()).to_csv(args.local_features, index=False)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--phase2a-audit', type=Path, required=True)
    p.add_argument('--phase2a-groups', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--local-features', type=Path)
    run(p.parse_args())
