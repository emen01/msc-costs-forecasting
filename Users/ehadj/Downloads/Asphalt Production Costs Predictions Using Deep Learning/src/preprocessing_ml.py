import pandas as pd
import numpy as np
import json
import warnings
from pathlib import Path
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features_common import (
    parse_dates, build_target, treat_outliers,
    add_climatological_weather, build_features,
    get_feature_cols, TARGET, TRAIN_END
)

warnings.filterwarnings("ignore")

RAW_FILE   = "data/asphalt_data_augmented.csv"
OUT_DIR    = Path("data/ml")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_END = "2023-12-01"
VAL_END   = "2024-06-01"
HORIZON    = 3   # predict 3 months ahead


def build_ml_datasets(filepath: str = RAW_FILE, config: str = 'A') -> tuple:
    print("\n" + "="*55)
    print("  ML PREPROCESSING  (XGBoost / LightGBM)")
    print("="*55)

    # Load and build base features
    df = parse_dates(pd.read_csv(filepath) if filepath.endswith(".csv")
                     else pd.read_excel(filepath))
    df = df[(df["date"] >= "2020-01-01") & (df["date"] <= "2025-12-01")].copy()

    # Only real plants (no _v augmented IDs)
    df = df[~df["id"].astype(str).str.contains("_v")].copy()
    df = build_target(df)
    df = treat_outliers(df, train_end=TRAIN_END)
    df = add_climatological_weather(df, train_end=TRAIN_END)
    df = build_features(df, train_end=TRAIN_END, config=config)

    # Each row predicts cost_per_ton HORIZON months in the future
    df["target_h3"] = df.groupby("id")[TARGET].transform(
        lambda s: s.shift(-HORIZON))
    df = df.dropna(subset=["target_h3"]).copy()

    # Add plant ID encoding for tree models
    df["id_enc"] = df["id"].astype("category").cat.codes

    feature_cols = get_feature_cols(config) + ["id_enc"]

    if config.upper() in ("B", "C"):
        remove = ["brent_cost_pressure", "energy_cost_pressure",
                  "brent_roll3", "gas_roll3", "brent_gas_ratio"]
        feature_cols = [c for c in feature_cols if c not in remove]

        # Add price-cost divergence: how much did prices move vs what costs reflected?
        # If brent_yoy >> cost_yoy_pct, costs haven't caught up yet → future cost rise
        if "brent_yoy" in df.columns and "cost_yoy_pct" in df.columns:
            df["brent_cost_divergence"] = (
                df["brent_yoy"] - df["cost_yoy_pct"]
            ).clip(-100, 150)
            if "brent_cost_divergence" not in feature_cols:
                feature_cols.append("brent_cost_divergence")

        if "gas_yoy" in df.columns and "cost_yoy_pct" in df.columns:
            df["gas_cost_divergence"] = (
                df["gas_yoy"] - df["cost_yoy_pct"]
            ).clip(-100, 150)
            if "gas_cost_divergence" not in feature_cols:
                feature_cols.append("gas_cost_divergence")

        for col in ["brent_yoy", "gas_yoy"]:
            if col in df.columns and col not in feature_cols:
                feature_cols.append(col)

    feature_cols = [c for c in feature_cols if c in df.columns]

    # Splits
    train_df = df[df["date"] <= TRAIN_END].copy()
    val_df   = df[(df["date"] > TRAIN_END) & (df["date"] <= VAL_END)].copy()
    test_df  = df[df["date"] > VAL_END].copy()

    print(f"✅ Feature matrix built")
    print(f"   Features  : {len(feature_cols)}")
    print(f"   Training  : {len(train_df):,} rows | "
          f"{train_df['date'].min().date()} → {train_df['date'].max().date()}")
    print(f"   Validation: {len(val_df):,} rows")
    print(f"   Test      : {len(test_df):,} rows")

    # Save
    train_df.to_parquet(OUT_DIR / "train.parquet", index=False)
    val_df.to_parquet(OUT_DIR   / "val.parquet",   index=False)
    test_df.to_parquet(OUT_DIR  / "test.parquet",  index=False)

    cfg = {
        "feature_cols": feature_cols,
        "target": "target_h3",
        "horizon": HORIZON,
        "config": config.upper(),
        "train_end": TRAIN_END,
        "val_end": VAL_END,
        "n_train": len(train_df),
        "n_val":   len(val_df),
        "n_test":  len(test_df),
    }
    with open(OUT_DIR / "config.json", "w") as f:
        json.dump(cfg, f, indent=2)

    print(f"\n💾 Saved to {OUT_DIR}/  (Config {config.upper()})")
    print(f"   train.parquet | val.parquet | test.parquet | config.json")
    print(f"\n  Next → run ml_models.py\n")
    return train_df, val_df, test_df, cfg


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="A", choices=["A","B","C","W"],
                        help="Feature config: A=internal, B=+energy, C=+macro")
    args = parser.parse_args()
    build_ml_datasets(config=args.config)