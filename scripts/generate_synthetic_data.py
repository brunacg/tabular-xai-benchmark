"""Generate reproducible synthetic fixtures without overwriting existing data."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def make_basic(seed=42):
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1, 2], [90, 60, 30]); rng.shuffle(y)
    signal = rng.normal(y, 0.7); signal[rng.choice(len(y), 12, replace=False)] = np.nan
    return pd.DataFrame({'target': y, 'signal': signal, 'noise': rng.normal(size=len(y)), 'group': rng.choice(['a','b','c'],len(y))})


def make_advanced(seed=42):
    rng = np.random.default_rng(seed)
    n = 300
    signal = rng.normal(size=n)
    second = rng.normal(size=n)
    group = rng.choice(['a','b','c'], n).astype(object)
    ordinal = rng.choice(['low','medium','high'], n).astype(object)
    score = 1.8*signal + second**2 + 1.4*second*(group=='b') + .6*(ordinal=='high') + rng.normal(0,.5,n)
    y = np.digitize(score, np.quantile(score,[.5,.8]))
    frame = pd.DataFrame({'row_id':np.arange(n), 'target':y, 'signal':signal,
        'correlated':signal+rng.normal(0,.03,n), 'second':second, 'noise':rng.normal(size=n),
        'group':group, 'ordinal':ordinal, 'constant':1., 'empty':np.nan})
    for c in ['signal','second','group','ordinal']:
        frame.loc[rng.choice(n, 15, replace=False),c] = np.nan
    return frame


def make_agreement(seed=42):
    """Independent class-conditional signals for exercising multi-feature ranking comparisons."""
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1, 2], [150, 90, 60]); rng.shuffle(y)
    n = len(y)
    signal = 1.8*y + rng.normal(size=n)
    second = 3.5*(y==1) + rng.normal(size=n)
    third = 3.5*(y==2) + rng.normal(size=n)
    group = np.array(['a','b','c'], dtype=object)[y]
    change = rng.random(n)<.30; group[change] = rng.choice(['a','b','c'],change.sum())
    ordinal = np.array(['low','medium','high'], dtype=object)[y]
    change = rng.random(n)<.45; ordinal[change] = rng.choice(['low','medium','high'],change.sum())
    frame = pd.DataFrame(dict(row_id=np.arange(n),target=y,signal=signal,second=second,third=third,group=group,ordinal=ordinal,noise=rng.normal(size=n),correlated=signal+rng.normal(0,.03,n),constant=1.,empty=np.nan))
    for c in ['signal','second','group','ordinal']:
        frame.loc[rng.choice(n, 15, replace=False),c] = np.nan
    return frame


def main():
    parser = argparse.ArgumentParser()
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--advanced', action='store_true')
    modes.add_argument('--agreement', action='store_true')
    args = parser.parse_args()
    if args.agreement: frame, name=make_agreement(), 'agreement.csv'
    elif args.advanced: frame, name=make_advanced(), 'advanced.csv'
    else: frame, name=make_basic(), 'example.csv'
    path = Path('data/raw') / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='') as stream:
        frame.to_csv(stream,index=False)
    print(path)

if __name__ == '__main__': main()
