import os, glob
import pandas as pd

def load_power_csvs(trace_root):
    records = []
    for model in sorted(os.listdir(trace_root)):
        model_dir = os.path.join(trace_root, model)
        if not os.path.isdir(model_dir): 
            continue

        pattern = os.path.join(model_dir, "rank*", f"power_{model}_rank*.csv")
        files = glob.glob(pattern)

        for fpath in files:
            df = pd.read_csv(fpath)
            if df.empty:
                continue

            if "time" in df.columns:
                df.rename(columns={"time": "timestamp_s"}, inplace=True)
            if "power_w" in df.columns:
                df.rename(columns={"power_w": "power_W"}, inplace=True)

            df["model"] = model
            df["rank"] = os.path.basename(os.path.dirname(fpath))
            records.append(df)

    if not records:
        raise RuntimeError("No valid power CSVs found.")

    return pd.concat(records, ignore_index=True)
