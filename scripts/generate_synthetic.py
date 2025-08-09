import pandas as pd
import numpy as np
from pathlib import Path
import argparse

def generate(countries=['Italy','France','Spain','Germany','UK'], periods=60, out='data/dataset.csv', seed=42):
    np.random.seed(seed)
    rows = []
    dates = pd.date_range(end=pd.Timestamp.today(), periods=periods, freq='M')
    for c in countries:
        base = np.random.uniform(20000, 80000)
        trend = np.linspace(0, base*0.2, periods)
        seasonal = 10000 * np.sin(np.arange(periods) * 2 * np.pi / 12)
        noise = np.random.normal(0, base*0.05, periods)
        sales = base + trend + seasonal + noise
        for dt, s in zip(dates, sales):
            rows.append({'country': c, 'year_month': dt, 'sales': max(0.0, float(s))})
    df = pd.DataFrame(rows)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print('Synthetic data saved to', out)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='data/dataset.csv')
    args = p.parse_args()
    generate(out=args.out)
