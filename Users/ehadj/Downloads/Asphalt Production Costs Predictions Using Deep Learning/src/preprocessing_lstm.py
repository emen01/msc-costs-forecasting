import json, pickle, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features_common import (
    parse_dates, build_target, treat_outliers,
    add_climatological_weather, build_features,
    get_feature_cols, TARGET, TRAIN_END
)

warnings.filterwarnings("ignore")

RAW_FILE      = "data/asphalt_data_augmented.csv"
OUT_DIR       = Path("data/lstm")
OUT_DIR.mkdir(parents=True, exist_ok=True)

ENCODER_LENGTH = 24
HORIZON        = 3
TRAIN_END      = "2024-06-01"
VAL_END        = "2024-12-01"


def make_sequences(df: pd.DataFrame,
                   feature_cols: list,
                   scalers: dict,
                   fit_scalers: bool = False,
                   min_forecast_date: str = None):

    X_list, y_list, meta = [], [], []
    min_date = pd.Timestamp(min_forecast_date) if min_forecast_date else None

    for pid, grp in df.groupby("id"):
        grp = grp.sort_values("date").reset_index(drop=True)
        feat_vals = grp[feature_cols].values.astype(float)

        if fit_scalers:
            sc = StandardScaler()
            feat_vals = sc.fit_transform(feat_vals)
            scalers[pid] = sc
        elif pid in scalers:
            feat_vals = scalers[pid].transform(feat_vals)

        target_vals = grp[TARGET].values

        for start in range(len(grp) - ENCODER_LENGTH - HORIZON + 1):
            enc_end       = start + ENCODER_LENGTH
            pred_end      = enc_end + HORIZON
            forecast_date = grp["date"].iloc[enc_end]
            if min_date is not None and forecast_date <= min_date:
                continue
            X_list.append(feat_vals[start:enc_end])
            y_list.append(target_vals[enc_end:pred_end])
            meta.append((pid, forecast_date))

    if not X_list:
        n_feat = len(feature_cols)
        return (np.zeros((0, ENCODER_LENGTH, n_feat), dtype=np.float32),
                np.zeros((0, HORIZON), dtype=np.float32),
                [], scalers)

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)
    return X, y, meta, scalers


def build_lstm_datasets(filepath: str = RAW_FILE, config: str = 'A'):
    print("\n" + "="*55)
    print("  LSTM PREPROCESSING")
    print("="*55)

    df = parse_dates(pd.read_csv(filepath) if filepath.endswith(".csv")
                     else pd.read_excel(filepath))
    df = df[(df["date"] >= "2020-01-01") & (df["date"] <= "2025-12-01")]
    df = df[~df["id"].astype(str).str.contains("_v")].copy()

    df = build_target(df)
    df = treat_outliers(df, train_end=TRAIN_END)
    df = add_climatological_weather(df, train_end=TRAIN_END)
    df = build_features(df, train_end=TRAIN_END, config=config)

    feature_cols = get_feature_cols(config)
    feature_cols = [c for c in feature_cols if c in df.columns]

    # Splits
    train_df = df[df["date"] <= TRAIN_END].copy()
    val_df   = df[df["date"] <= VAL_END].copy()
    test_df  = df.copy()

    scalers = {}
    X_train, y_train, meta_train, scalers = make_sequences(
        train_df, feature_cols, scalers, fit_scalers=True)
    X_val,   y_val,   meta_val,   scalers = make_sequences(
        val_df,   feature_cols, scalers, fit_scalers=False,
        min_forecast_date=TRAIN_END)   # only windows forecasting after train end
    X_test,  y_test,  meta_test,  scalers = make_sequences(
        test_df,  feature_cols, scalers, fit_scalers=False,
        min_forecast_date=VAL_END)   # only windows forecasting after val period

    print(f"✅ Sequences built")
    print(f"   X_train : {X_train.shape}  y_train : {y_train.shape}")
    print(f"   X_val   : {X_val.shape}  y_val   : {y_val.shape}")
    print(f"   X_test  : {X_test.shape}  y_test  : {y_test.shape}")
    print(f"   Features: {len(feature_cols)}")

    # Save
    np.save(OUT_DIR / "X_train.npy", X_train)
    np.save(OUT_DIR / "y_train.npy", y_train)
    np.save(OUT_DIR / "X_val.npy",   X_val)
    np.save(OUT_DIR / "y_val.npy",   y_val)
    np.save(OUT_DIR / "X_test.npy",  X_test)
    np.save(OUT_DIR / "y_test.npy",  y_test)

    with open(OUT_DIR / "scalers.pkl", "wb") as f:
        pickle.dump(scalers, f)
    with open(OUT_DIR / "meta_test.pkl", "wb") as f:
        pickle.dump(meta_test, f)

    cfg = {
        "feature_cols":    feature_cols,
        "n_features":      len(feature_cols),
        "encoder_length":  ENCODER_LENGTH,
        "horizon":         HORIZON,
        "config":          config.upper(),
        "train_end":       TRAIN_END,
        "val_end":         VAL_END,
        "n_train":         len(X_train),
        "n_val":           len(X_val),
        "n_test":          len(X_test),
    }
    with open(OUT_DIR / "config.json", "w") as f:
        json.dump(cfg, f, indent=2)

    print(f"\n💾 Saved to {OUT_DIR}/  (Config {config.upper()})")
    print(f"\n  Next → run lstm_model.py\n")
    return X_train, y_train, X_val, y_val, X_test, y_test, scalers, cfg


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="A", choices=["A","B","C","W"],
                        help="Feature config: A=internal, B=+energy, C=+macro")
    args = parser.parse_args()
    build_lstm_datasets(config=args.config)