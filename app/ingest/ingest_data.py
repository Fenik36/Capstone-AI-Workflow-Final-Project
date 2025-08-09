import os
import pandas as pd
from pathlib import Path
import subprocess
import sys

def download_from_kaggle(dataset_slug: str, file_name: str, out_dir="data"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cmd = ["kaggle", "datasets", "download", "-d", dataset_slug, "-f", file_name, "-p", str(out), "--unzip"]
    print("Running:", " ".join(cmd))
    subprocess.check_call(cmd)

def aggregate_monthly_sales(superstore_csv_path: str, out_path="data/dataset.csv"):
    df = pd.read_csv(superstore_csv_path, parse_dates=["Order Date", "Ship Date"], dayfirst=False, infer_datetime_format=True)
    if "Country" not in df.columns:
        possible = [c for c in df.columns if 'Country' in c or 'country' in c.lower()]
        if not possible:
            raise ValueError("No country column found in CSV.")
        country_col = possible[0]
    else:
        country_col = "Country"
    if "Sales" not in df.columns:
        possible_sales = [c for c in df.columns if 'sales' in c.lower()]
        if not possible_sales:
            raise ValueError("No Sales column found in CSV.")
        sales_col = possible_sales[0]
    else:
        sales_col = "Sales"

    df = df[[country_col, "Order Date", sales_col]].dropna()
    df = df.rename(columns={country_col: "country", "Order Date": "order_date", sales_col: "sales"})
    df['year_month'] = df['order_date'].dt.to_period('M').dt.to_timestamp()
    monthly = df.groupby(['country', 'year_month'], as_index=False)['sales'].sum()
    monthly['year'] = monthly['year_month'].dt.year
    monthly['month'] = monthly['year_month'].dt.month
    outp = Path(out_path)
    outp.parent.mkdir(parents=True, exist_ok=True)
    monthly.to_csv(outp, index=False)
    print("Saved aggregated monthly dataset to", outp)
    return str(outp)

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--kaggle", action="store_true")
    p.add_argument("--kaggle-slug", default="vivek468/superstore-dataset-final")
    p.add_argument("--file", default="Sample - Superstore.csv")
    p.add_argument("--csv", default=None)
    args = p.parse_args()

    if args.kaggle:
        download_from_kaggle(args.kaggle_slug, args.file, out_dir="data")
        csv_path = os.path.join("data", args.file)
    elif args.csv:
        csv_path = args.csv
    else:
        print("Provide --csv local path or --kaggle to download. Exiting.")
        sys.exit(1)
    aggregate_monthly_sales(csv_path, out_path="data/dataset.csv")
