"""Generate a private, reproducible example CSV for smoke testing."""
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    rng = np.random.default_rng(42)
    y = np.repeat([0, 1, 2], [90, 60, 30]); rng.shuffle(y)
    signal = rng.normal(y, 0.7); signal[rng.choice(len(y), 12, replace=False)] = np.nan
    frame = pd.DataFrame({'target': y, 'signal': signal, 'noise': rng.normal(size=len(y)), 'group': rng.choice(['a','b','c'],len(y))})
    path = Path('data/raw/example.csv'); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='') as stream:
        frame.to_csv(stream,index=False)
    print(path)

if __name__ == '__main__': main()
