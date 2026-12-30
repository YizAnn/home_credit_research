"""Development-only EDA and deterministic split. No row-level records exported."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split, StratifiedKFold
from statistics import NormalDist
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
SEED = 20261124
ID = 'SK_ID_CURR'
Y = 'TARGET'
SCORES = ['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']

def wilson(k, n):
    """Return the pointwise 95% Wilson interval for a binomial rate."""
    if not n:
        return (np.nan, np.nan)
    z = NormalDist().inv_cdf(0.975)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))

def digest(ids):
    """Hash sorted application IDs, without persisting membership."""
    return hashlib.sha256('\n'.join(map(str, sorted(ids))).encode()).hexdigest()

def split_data(d):
    """Create the historical stratified development/holdout split."""
    if d[ID].isna().any() or d[ID].duplicated().any() or set(d[Y].unique()) != {0, 1}:
        raise ValueError('Invalid ID or TARGET')
    d = d.sort_values(ID).reset_index(drop=True)
    a, b = train_test_split(np.arange(len(d)), test_size=0.2, random_state=SEED,
        stratify=d[Y])
    return (d.iloc[a].copy(), d.iloc[b].copy())

def group_rates(g, y):
    """Summarize event counts, rates and Wilson intervals by group."""
    z = pd.DataFrame({'group': g.astype('string').fillna('Missing'),
        'y': y}).groupby('group', sort=False, observed=True).y.agg(['size',
        'sum']).reset_index()
    z.columns = ['group', 'n', 'events']
    z['rate'] = z.events / z.n
    z[['lo95', 'hi95']] = pd.DataFrame([wilson(k, n) for k, n in zip(z.events,
        z.n)], index=z.index)
    return z

def prepare(d):
    """Derive the historical exploratory variables."""
    d = d.copy()
    d['employment_sentinel'] = d.DAYS_EMPLOYED.eq(365243)
    d['employment_years'] = -d.DAYS_EMPLOYED.where(d.DAYS_EMPLOYED <= 0) / 365.25
    d['age_years'] = -d.DAYS_BIRTH / 365.25
    d['credit_income_ratio'] = d.AMT_CREDIT / d.AMT_INCOME_TOTAL.where(d.AMT_INCOME_TOTAL > 0)
    d['annuity_income_ratio'] = d.AMT_ANNUITY / d.AMT_INCOME_TOTAL.where(d.AMT_INCOME_TOTAL > 0)
    d['score_count'] = d[SCORES].notna().sum(axis=1)
    return d

def run(data_dir, out):
    """Historical EDA entry point; do not run as part of the default course checks."""
    out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(data_dir / 'application_train.csv', low_memory=False)
    dev, hold = split_data(d)
    folds = []
    dev = dev.sort_values(ID).reset_index(drop=True)
    for i, (a, b) in enumerate(StratifiedKFold(5, shuffle=True,
        random_state=SEED).split(dev, dev[Y])):
        folds.append({'fold': i, 'train_n': len(a), 'val_n': len(b),
            'train_id_sha256': digest(dev.iloc[a][ID]),
            'val_id_sha256': digest(dev.iloc[b][ID])})
    meta = {'seed': SEED,
        'split': 'stratified 80/20; sort ID before split and 5-fold CV',
        'dev_n': len(dev), 'dev_events': int(dev[Y].sum()),
        'holdout_n': len(hold), 'dev_id_sha256': digest(dev[ID]),
        'holdout_id_sha256': digest(hold[ID]), 'folds': folds,
        'versions': {'python': platform.python_version(),
        'pandas': pd.__version__, 'numpy': np.__version__,
        'sklearn': sklearn.__version__},
        'holdout_analysis': 'No subgroup EDA or model evaluation on holdout in this script. Prior full-sample aggregate audit predated split.'}
    (out / 'split_manifest.json').write_text(json.dumps(meta, indent=2),
        encoding='utf-8')
    del d, hold
    y = dev[Y]
    miss = []
    for c in dev.columns:
        if c in [ID, Y]:
            continue
        m = dev[c].isna()
        n = int(m.sum())
        miss.append({'feature': c, 'dtype': str(dev[c].dtype), 'missing_n': n,
            'missing_rate': n / len(dev),
            'unique_nonmissing': dev[c].nunique(dropna=True),
            'event_rate_missing': y[m].mean(),
            'event_rate_observed': y[~m].mean(),
            'rate_diff': y[m].mean() - y[~m].mean()})
    miss = pd.DataFrame(miss).sort_values('missing_rate', ascending=False)
    miss.to_csv(out / 'missingness.csv', index=False)
    p = prepare(dev)
    del dev
    groups = {c: p[c] for c in ['NAME_CONTRACT_TYPE', 'NAME_EDUCATION_TYPE',
        'NAME_INCOME_TYPE', 'CODE_GENDER', 'employment_sentinel',
        'score_count']}
    bins = {'age_years': [0, 25, 35, 45, 55, 65, 100],
        'credit_income_ratio': [0, 1, 2, 4, 6, 10, np.inf],
        'annuity_income_ratio': [0, 0.1, 0.2, 0.3, 0.5, 1, np.inf], **{s: [0,
        0.2, 0.4, 0.6, 0.8, 1.000001] for s in SCORES}}
    for c, b in bins.items():
        groups[c] = pd.cut(p[c], b,
            include_lowest=True).cat.remove_unused_categories()
    tables = []
    for c, g in groups.items():
        t = group_rates(g, y)
        t.insert(0, 'feature', c)
        tables.append(t)
    rates = pd.concat(tables, ignore_index=True)
    rates.to_csv(out / 'group_risk.csv', index=False)
    num = ['AMT_INCOME_TOTAL', 'AMT_CREDIT', 'AMT_ANNUITY', 'age_years',
        'employment_years', 'credit_income_ratio', 'annuity_income_ratio',
        *SCORES]
    sentinel_income = p.groupby('NAME_INCOME_TYPE',
        dropna=False).employment_sentinel.agg(['size', 'sum',
        'mean']).reset_index()
    sentinel_income.to_csv(out / 'sentinel_by_income_type.csv', index=False)
    patterns = p[SCORES].isna().astype(int).astype(str).agg(''.join, axis=1)
    group_rates(patterns, y).to_csv(out / 'score_missing_patterns.csv',
        index=False)
    p[num].describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95,
        0.99]).T.to_csv(out / 'numeric_summary.csv')
    p[num].corr(method='spearman').to_csv(out / 'spearman.csv')
    qa = {'dev_n': len(p), 'events': int(y.sum()),
        'event_rate': float(y.mean()),
        'event_rate_wilson95': wilson(int(y.sum()), len(y)),
        'missing_fields': int((miss.missing_n > 0).sum()),
        'missing_gt50pct': int((miss.missing_rate > 0.5).sum()),
        'employment_sentinel': int(p.employment_sentinel.sum()),
        'any_missing_rows': int(p.drop(columns=['employment_years',
        'credit_income_ratio',
        'annuity_income_ratio']).isna().any(axis=1).sum()),
        'nonpositive_income': int((p.AMT_INCOME_TOTAL <= 0).sum()),
        'income_max': float(p.AMT_INCOME_TOTAL.max()),
        'gender_XNA': int(p.CODE_GENDER.eq('XNA').sum()),
        'age_outside_18_100': int((~p.age_years.between(18, 100)).sum())}
    (out / 'eda_summary.json').write_text(json.dumps(qa, indent=2),
        encoding='utf-8')
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
        'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(8, 6))
    top = miss.head(20).iloc[::-1]
    ax.barh(top.feature, top.missing_rate * 100, color='#507a9b')
    ax.set_xlabel('Missing (%)')
    ax.set_title('Development set: 20 highest missingness rates')
    fig.tight_layout()
    fig.savefig(out / 'missingness_top20.png', dpi=160)
    plt.close(fig)
    for c, filename in [('age_years', 'age_risk'), ('EXT_SOURCE_2',
        'ext2_risk'), ('score_count', 'score_availability_risk'),
        ('credit_income_ratio', 'credit_income_risk'), ('NAME_EDUCATION_TYPE',
        'education_risk')]:
        t = rates[rates.feature == c].copy()
        t = t[t.n >= 100]
        if c in bins:
            t['order'] = t.group.map(lambda x: float(x.split(',')[0].strip('([')) if x != 'Missing' else np.inf)
            t = t.sort_values('order')
        elif c == 'score_count':
            t = t.sort_values('group')
        else:
            t = t.sort_values('rate')
        fig, ax = plt.subplots(figsize=(8, 4.5))
        xx = np.arange(len(t))
        ax.errorbar(xx, t.rate * 100, yerr=np.array([t.rate - t.lo95,
            t.hi95 - t.rate]) * 100, fmt='o', capsize=3, color='#315d7f')
        ax.axhline(y.mean() * 100, color='gray', ls='--', lw=1)
        ax.set_xticks(xx, t.group, rotation=30, ha='right')
        ax.set_ylabel('Payment difficulties (%)')
        ax.set_title(c + ' — unadjusted risk (95% Wilson CI)')
        fig.tight_layout()
        fig.savefig(out / (filename + '.png'), dpi=160)
        plt.close(fig)
    print(json.dumps(qa, indent=2))
if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--data-dir', type=Path, required=True)
    a.add_argument('--out', type=Path, required=True)
    args = a.parse_args()
    run(args.data_dir, args.out)
