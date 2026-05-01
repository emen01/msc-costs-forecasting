import pandas as pd
import numpy as np
import warnings
import pickle
import json
from pathlib import Path

from pytorch_forecasting import TimeSeriesDataSet
from pytorch_forecasting.data import EncoderNormalizer
from pytorch_forecasting.data.encoders import NaNLabelEncoder
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features_common import (
    load_external_data, add_energy_features, add_weather_features,
    FEATURE_COLS_ENERGY, FEATURE_COLS_WEATHER
)

warnings.filterwarnings("ignore")

# =============================================================================
# CONFIG
RAW_FILE   = "data/asphalt_data_augmented.csv"
OUT_DIR    = Path("data/tft")
OUT_DIR.mkdir(parents=True, exist_ok=True)

START_DATE = "2020-01-01"
END_DATE   = "2025-12-01"

ENCODER_LENGTH    = 24
PREDICTION_LENGTH = 3
MIN_SERIES_LENGTH = ENCODER_LENGTH + PREDICTION_LENGTH  # 27

TRAIN_END = "2024-06-01"
VAL_END   = "2024-12-01"

OUTLIER_LOW_PCT  = 1
OUTLIER_HIGH_PCT = 99
LOW_PROD_PCT     = 10

COST_COLS = [
    "Total Energy COSTS", "RAP COSTS", "Bitumen COSTS",
    "White costs", "Fixed costs", "Other costs",
]
TARGET = "cost_per_ton"

# VARIABLE GROUPS
STATIC_CATEGORICALS = ["id", "COUNTRY"]
STATIC_REALS        = []

# Known future: cyclical time only — year REMOVED
TIME_VARYING_KNOWN_REALS = [
    "month",
    "month_sin", "month_cos",
    "season_enc",
    "temp_clim",
    "rain_clim",
]

# Past observed: operational ratios + direction + momentum features
TIME_VARYING_UNKNOWN_REALS = [
    "energy_intensity",
    "rap_ratio",
    "bitumen_ratio",
    "white_ratio",
    "energy_cost_share",
    "log_production",
    "is_low_production",
    "cost_yoy_pct",            # YoY % change — inflation/deflation trend
    "cost_mom_pct",            # MoM % change — short-term momentum
    "cost_direction",          # 1=rising vs 3m ago, 0=falling
    "cost_vs_plant_mean",      # deviation from plant rolling mean
    "plant_seasonal_idx",      # per-plant seasonal pattern
    "country_seasonal_idx",    # per-country seasonal pattern — fixes SK/CZ/HU Q1 miss
]

TIME_VARYING_KNOWN_CATEGORICALS = []


# 1. LOAD & FILTER
def load_and_filter(filepath: str) -> pd.DataFrame:
    print("\n" + "="*55)
    print("  TFT PREPROCESSING  (h=3, year-fix)")
    print("="*55)
    df = (pd.read_csv(filepath) if filepath.endswith(".csv")
          else pd.read_excel(filepath))

    for fmt in ("%b-%Y", "%B-%Y", "%Y-%m", "%m/%Y", "%m-%Y",
                "%b-%y", "%B-%y", "%d/%m/%Y", "%m/%d/%Y"):
        try:
            df["date"] = pd.to_datetime(df["Month_Year"], format=fmt); break
        except (ValueError, TypeError): continue
    else:
        try:
            df["date"] = pd.to_datetime(df["Month_Year"], format="mixed",
                                         dayfirst=False)
        except Exception:
            df["date"] = pd.to_datetime(df["Month_Year"])

    df = df[(df["date"] >= START_DATE) & (df["date"] <= END_DATE)].copy()
    df = df.sort_values(["id", "date"]).reset_index(drop=True)
    print(f"✅ Loaded: {len(df):,} rows | {df['id'].nunique()} plants | "
          f"{df['date'].min().date()} → {df['date'].max().date()}")
    return df


# 2. BUILD TARGET
def build_target(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Total Cost"] = df[COST_COLS].sum(axis=1)
    df[TARGET]       = df["Total Cost"] / df["Production (T)"].replace(0, np.nan)
    df = df.dropna(subset=[TARGET]).copy()
    print(f"✅ Target built | mean={df[TARGET].mean():.2f} | "
          f"std={df[TARGET].std():.2f}")
    return df


# 3. PANEL REINDEX
def reindex_panel(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    all_dates  = pd.date_range(START_DATE, END_DATE, freq="MS")
    all_plants = df["id"].unique()
    full_idx   = pd.MultiIndex.from_product(
        [all_plants, all_dates], names=["id", "date"])
    df = (df.set_index(["id", "date"])
            .reindex(full_idx)
            .reset_index())
    df["COUNTRY"] = df.groupby("id")["COUNTRY"].transform(
        lambda s: s.ffill().bfill())
    n = df[TARGET].isna().sum()
    print(f"✅ Panel reindexed | {n} month-plant combinations filled with NaN")
    return df
# 4. OUTLIER TREATMENT
def treat_outliers(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    train_mask = df["date"] <= TRAIN_END
    cap_lo   = df[train_mask].groupby("id")[TARGET].quantile(
        OUTLIER_LOW_PCT / 100)
    cap_hi   = df[train_mask].groupby("id")[TARGET].quantile(
        OUTLIER_HIGH_PCT / 100)
    prod_lo  = df[train_mask].groupby("id")["Production (T)"].quantile(
        LOW_PROD_PCT / 100)
    n = 0
    for pid in df["id"].unique():
        mask = df["id"] == pid
        lo = cap_lo.get(pid, df.loc[mask, TARGET].min())
        hi = cap_hi.get(pid, df.loc[mask, TARGET].max())
        before = df.loc[mask, TARGET].copy()
        df.loc[mask, TARGET] = df.loc[mask, TARGET].clip(lower=lo, upper=hi)
        n += (df.loc[mask, TARGET] != before).sum()
        pl = prod_lo.get(pid, 0)
        df.loc[mask, "is_low_production"] = (
            df.loc[mask, "Production (T)"].fillna(0) < pl).astype(float)
    print(f"✅ Outliers capped: {n} values | is_low_production added")
    return df

# 5. CLIMATOLOGICAL WEATHER
def add_climatological_weather(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["month_num"] = df["date"].dt.month
    train = df[df["date"] <= TRAIN_END].copy()
    clim_temp = (train.groupby(["COUNTRY", "month_num"])["Temperature (C°)"]
                 .mean().rename("temp_clim"))
    clim_rain = (train.groupby(["COUNTRY", "month_num"])
                 ["rain precipitation (mm)"].mean().rename("rain_clim"))

    for country in df["COUNTRY"].dropna().unique():
        for agg in [clim_temp, clim_rain]:
            if (country, 2) not in agg.index:
                jan = agg.get((country, 1), np.nan)
                mar = agg.get((country, 3), np.nan)
                if not np.isnan(jan) and not np.isnan(mar):
                    agg[(country, 2)] = (jan + mar) / 2

    clim = pd.concat([clim_temp, clim_rain], axis=1).reset_index()
    df   = df.merge(clim, on=["COUNTRY", "month_num"], how="left")
    for col in ["temp_clim", "rain_clim"]:
        df[col] = df.groupby("COUNTRY")[col].transform(
            lambda s: s.ffill().bfill())
    print(f"✅ Climatological weather added (temp_clim, rain_clim)")
    return df

# 6. FEATURES
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Calendar
    df["month"]      = df["date"].dt.month
    df["year"]       = df["date"].dt.year
    df["month_sin"]  = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"]  = np.cos(2 * np.pi * df["month"] / 12)
    df["season_enc"] = df["month"].map({
        12:0, 1:0, 2:0, 3:1, 4:1, 5:1,
         6:2, 7:2, 8:2, 9:3, 10:3, 11:3,
    }).astype(float)

    # Operational ratios
    prod       = df["Production (T)"].replace(0, np.nan)
    total_cost = df["Total Cost"].replace(0, np.nan)
    df["energy_intensity"]  = df["Total energy (kwh)"] / prod
    df["rap_ratio"]         = df["RAP pr (T)"]          / prod
    df["bitumen_ratio"]     = df["Bitumen pr (T)"]      / prod
    df["white_ratio"]       = df["Total white pr (T)"]  / prod
    df["log_production"]    = np.log1p(df["Production (T)"].fillna(0))
    df["energy_cost_share"] = df["Total Energy COSTS"]  / total_cost

    # YoY and MoM momentum (year-dominance fix)
    df["cost_yoy_pct"] = df.groupby("id")[TARGET].transform(
        lambda s: s.pct_change(periods=12) * 100)
    df["cost_mom_pct"] = df.groupby("id")[TARGET].transform(
        lambda s: s.pct_change(periods=1) * 100)

    # Direction features
    cost_3m_ago = df.groupby("id")[TARGET].transform(
        lambda s: s.shift(3))
    df["cost_direction"] = (df[TARGET] > cost_3m_ago).astype(float)

    trail_mean = df.groupby("id")[TARGET].transform(
        lambda s: s.shift(1).rolling(12, min_periods=3).mean())
    df["cost_vs_plant_mean"] = df[TARGET] - trail_mean

    # Per-plant seasonal index (training data only — no leakage)
    train_mask = df["date"] <= TRAIN_END
    plant_month_avg = (df[train_mask]
                       .groupby(["id", "month_num"])[TARGET]
                       .mean().rename("_pm_avg"))
    plant_annual_avg = (df[train_mask]
                        .groupby("id")[TARGET]
                        .mean().rename("_pa_avg"))
    df = df.merge(plant_month_avg.reset_index(), on=["id","month_num"], how="left")
    df = df.merge(plant_annual_avg.reset_index(), on=["id"], how="left")
    df["plant_seasonal_idx"] = (
        (df["_pm_avg"] / df["_pa_avg"].replace(0, np.nan) - 1) * 100
    ).fillna(0)
    df.drop(columns=["_pm_avg","_pa_avg"], inplace=True)

    # COUNTRY-LEVEL SEASONAL INDEX
    # Per (COUNTRY, month): avg cost relative to country annual mean
    # Computed on training data only — no leakage
    country_month_avg = (df[train_mask]
                         .groupby(["COUNTRY", "month_num"])[TARGET]
                         .mean().rename("_cm_avg"))
    country_annual_avg = (df[train_mask]
                          .groupby("COUNTRY")[TARGET]
                          .mean().rename("_ca_avg"))
    df = df.merge(country_month_avg.reset_index(),
                  on=["COUNTRY", "month_num"], how="left")
    df = df.merge(country_annual_avg.reset_index(),
                  on=["COUNTRY"], how="left")
    df["country_seasonal_idx"] = (
        (df["_cm_avg"] / df["_ca_avg"].replace(0, np.nan) - 1) * 100
    ).fillna(0)
    df.drop(columns=["_cm_avg", "_ca_avg"], inplace=True)
    # ─────────────────────────────────────────────────────────────────────────

    print(f"✅ Features added | year removed from known-future | "
          f"direction + plant + country seasonal features added")
    return df

# 7. CATEGORICALS
def encode_categoricals(df: pd.DataFrame) -> tuple:
    df = df.copy()
    for col in ["id", "COUNTRY"]:
        df[col] = df[col].astype(str)
    enc = {"n_plants": df["id"].nunique(),
           "n_countries": df["COUNTRY"].nunique()}
    print(f"✅ Categoricals ready: {enc['n_plants']} plants, "
          f"{enc['n_countries']} countries")
    return df, enc

# 8. TIME INDEX
def add_time_index(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    start = pd.Timestamp(START_DATE)
    df["time_idx"] = (
        (df["date"].dt.year  - start.year)  * 12
        + (df["date"].dt.month - start.month)
    ).astype(int)
    print(f"✅ time_idx added — all contiguous")
    return df

# 9. ELIGIBILITY + DROP NaN TARGET
def filter_eligible(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    lengths  = df.groupby("id")["time_idx"].count()
    eligible = lengths[lengths >= MIN_SERIES_LENGTH].index
    dropped  = df["id"].nunique() - len(eligible)
    df       = df[df["id"].isin(eligible)].copy()
    print(f"✅ Eligibility: {len(eligible)} plants kept, "
          f"{dropped} dropped (< {MIN_SERIES_LENGTH} months)")
    n_before = len(df)
    df = df.dropna(subset=[TARGET]).copy()
    print(f"✅ Dropped {n_before - len(df)} rows with NaN target")
    return df

# 10. FILL NaNs
def fill_feature_nans(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    fill_cols = TIME_VARYING_UNKNOWN_REALS + TIME_VARYING_KNOWN_REALS
    for col in fill_cols:
        if col in df.columns:
            df[col] = df[col].replace([np.inf, -np.inf], np.nan)
            df[col] = df.groupby("id")[col].transform(
                lambda s: s.ffill().bfill()).fillna(0)

    for col in ["cost_yoy_pct", "cost_mom_pct"]:
        if col in df.columns:
            df[col] = df[col].clip(-200, 200)
    if "cost_vs_plant_mean" in df.columns:
        df["cost_vs_plant_mean"] = df["cost_vs_plant_mean"].clip(-50, 50)
    if "cost_direction" in df.columns:
        df["cost_direction"] = df["cost_direction"].fillna(0.5)
    if "plant_seasonal_idx" in df.columns:
        df["plant_seasonal_idx"] = df["plant_seasonal_idx"].clip(-50, 50)
    if "country_seasonal_idx" in df.columns:
        df["country_seasonal_idx"] = df["country_seasonal_idx"].clip(-50, 50)
    # Energy YoY features — clip to exclude 2020 COVID crash extremes
    # and 2022 gas crisis spike from distorting the training distribution
    for col in ["brent_yoy", "gas_yoy"]:
        if col in df.columns:
            df[col] = df[col].clip(-60, 120)
    # Interaction features — bounded by construction but clip to be safe
    for col in ["brent_cost_pressure", "energy_cost_pressure"]:
        if col in df.columns:
            df[col] = df[col].clip(-1.5, 1.5)
    # Rolling averages — no clipping needed but fill zeros
    for col in ["brent_roll3", "gas_roll3"]:
        if col in df.columns:
            df[col] = df[col].replace(0, np.nan)
            df[col] = df.groupby("id")[col].transform(
                lambda s: s.ffill().bfill()).fillna(0)

    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
    print(f"✅ NaNs/Infs fixed | NaNs: 0 | Infs: 0")
    return df


# 11. BUILD DATASETS
def build_datasets(df: pd.DataFrame) -> tuple:
    # Training : all plants (real + augmented)
    # Validation: real + _v1 only
    # Test      : real plants only — strict honest evaluation
    real_mask = ~df["id"].astype(str).str.contains("_v")
    v1_mask   = df["id"].astype(str).str.endswith("_v1")
    df_real   = df[real_mask].copy()
    df_val    = df[real_mask | v1_mask].copy()   # real + _v1 only

    train_df = df[df["date"] <= TRAIN_END].copy()
    val_df   = df_val[df_val["date"] <= VAL_END].copy()
    test_df  = df_real.copy()

    n_real = df_real["id"].nunique()
    n_aug  = df["id"].nunique() - n_real
    print(f"   Training plants : {df['id'].nunique()} ({n_real} real + {n_aug} augmented)")
    print(f"   Val plants      : {df_val['id'].nunique()} (real + _v1 copies)")
    print(f"   Test plants     : {n_real} real only (strict evaluation)")

    for col in TIME_VARYING_UNKNOWN_REALS + TIME_VARYING_KNOWN_REALS:
        for d in [train_df, val_df, test_df]:
            if col in d.columns:
                d[col] = d[col].replace([np.inf, -np.inf], np.nan).fillna(0)
                fv = d[col].replace(0, np.nan).dropna()
                if len(fv):
                    d[col] = d[col].clip(fv.quantile(0.001), fv.quantile(0.999))

    training = TimeSeriesDataSet(
        train_df,
        time_idx              = "time_idx",
        target                = TARGET,
        group_ids             = ["id"],
        min_encoder_length    = ENCODER_LENGTH // 2,
        max_encoder_length    = ENCODER_LENGTH,
        min_prediction_length = PREDICTION_LENGTH,
        max_prediction_length = PREDICTION_LENGTH,
        static_categoricals          = STATIC_CATEGORICALS,
        static_reals                 = STATIC_REALS,
        time_varying_known_categoricals  = TIME_VARYING_KNOWN_CATEGORICALS,
        time_varying_known_reals         = TIME_VARYING_KNOWN_REALS,
        time_varying_unknown_reals       = TIME_VARYING_UNKNOWN_REALS,
        target_normalizer     = EncoderNormalizer(method="robust", center=True),
        categorical_encoders  = {
            "id":      NaNLabelEncoder(add_nan=True),
            "COUNTRY": NaNLabelEncoder(add_nan=True),
        },
        allow_missing_timesteps = True,
        add_relative_time_idx   = True,
        add_target_scales       = True,
        add_encoder_length      = True,
    )

    validation = TimeSeriesDataSet.from_dataset(
        training, val_df, predict=True, stop_randomization=True)
    testing = TimeSeriesDataSet.from_dataset(
        training, test_df, predict=True, stop_randomization=True)

    print(f"\n✅ Training  : {len(training):,} samples | "
          f"{train_df['id'].nunique()} plants | "
          f"{train_df['date'].min().date()} → {train_df['date'].max().date()}")
    print(f"✅ Validation: {len(validation):,} samples")
    print(f"✅ Test      : {len(testing):,} samples")
    return training, validation, testing

# 12. DATALOADERS
def build_dataloaders(training, validation, testing, batch_size=64):
    train_loader = training.to_dataloader(
        train=True, batch_size=batch_size,
        num_workers=0, shuffle=True, persistent_workers=False)
    val_loader = validation.to_dataloader(
        train=False, batch_size=batch_size*4,
        num_workers=0, persistent_workers=False)
    test_loader = testing.to_dataloader(
        train=False, batch_size=batch_size*4,
        num_workers=0, persistent_workers=False)
    print(f"✅ DataLoaders built | batch_size={batch_size}")
    return train_loader, val_loader, test_loader


# 13. SAVE
def save_artifacts(df, training, validation, testing, cfg_label="A"):
    df.to_parquet(OUT_DIR / "asphalt_tft_clean.parquet", index=False)
    with open(OUT_DIR / "tft_training_dataset.pkl",   "wb") as f: pickle.dump(training,   f)
    with open(OUT_DIR / "tft_validation_dataset.pkl", "wb") as f: pickle.dump(validation, f)
    with open(OUT_DIR / "tft_test_dataset.pkl",       "wb") as f: pickle.dump(testing,    f)
    cfg_dict = {
        "encoder_length":    ENCODER_LENGTH,
        "prediction_length": PREDICTION_LENGTH,
        "known_reals":       TIME_VARYING_KNOWN_REALS,
        "unknown_reals":     TIME_VARYING_UNKNOWN_REALS,
        "target":            TARGET,
        "train_end":         TRAIN_END,
        "val_end":           VAL_END,
        "n_plants":          df["id"].nunique(),
        "n_countries":       df["COUNTRY"].nunique(),
        "config":            cfg_label.upper(),
    }
    with open(OUT_DIR / "tft_config.json", "w") as f:
        json.dump(cfg_dict, f, indent=2)
    print(f"\n💾 Saved to {OUT_DIR}/")

# SUMMARY
def print_summary(df, training):
    print(f"\n{'='*55}")
    print(f"  PREPROCESSING COMPLETE")
    print(f"{'='*55}")
    print(f"  Rows             : {len(df):,}")
    print(f"  Plants           : {df['id'].nunique()}")
    print(f"  Countries        : {df['COUNTRY'].nunique()}")
    print(f"  Date range       : {df['date'].min().date()} → {df['date'].max().date()}")
    print(f"  Training samples : {len(training):,}")
    print(f"  Encoder length   : {ENCODER_LENGTH} months")
    print(f"  Prediction length: {PREDICTION_LENGTH} months")
    print(f"\n  Variable groups:")
    print(f"    Static          : {STATIC_CATEGORICALS}")
    print(f"    Known future    : {TIME_VARYING_KNOWN_REALS}")
    print(f"    Past observed   : {TIME_VARYING_UNKNOWN_REALS}")
    print(f"    Target          : {TARGET}")
    print(f"\n  Next step → run tft_model.py\n")

# MASTER PIPELINE
def run_tft_preprocessing(filepath=RAW_FILE, batch_size=64, config='A'):
    df = load_and_filter(filepath)
    df = build_target(df)
    df = reindex_panel(df)
    df = treat_outliers(df)
    df = add_climatological_weather(df)
    df = add_features(df)

    # EXTERNAL VARIABLES (Configs B and C)
    config = config.upper()
    if config in ("B", "C"):  # W skips energy — weather only
        ext = load_external_data()
        if ext is not None:
            df = add_energy_features(df, ext, train_end=TRAIN_END)
            energy_feats = [f for f in FEATURE_COLS_ENERGY if f in df.columns]

            # Split energy features into known-future vs past-observed:
            # Known future: YoY % changes — you can compute these at forecast time
            #   (you know last year's price and have current market price)
            # Past observed: rolling averages and interactions — depend on
            #   plant-specific operational data not known in the future
            known_energy   = [f for f in energy_feats
                              if any(k in f for k in ["yoy", "ratio"])]
            unknown_energy = [f for f in energy_feats
                              if f not in known_energy]

            TIME_VARYING_KNOWN_REALS.extend(
                [f for f in known_energy
                 if f not in TIME_VARYING_KNOWN_REALS])
            TIME_VARYING_UNKNOWN_REALS.extend(
                [f for f in unknown_energy
                 if f not in TIME_VARYING_UNKNOWN_REALS])

            print(f"   TFT routing — known future  : {known_energy}")
            print(f"   TFT routing — past observed : {unknown_energy}")
        else:
            config = "A"

    if config in ("C", "W"):
        ext = load_external_data()
        if ext is not None:
            df = add_weather_features(df, ext, train_end=TRAIN_END)
            weather_feats = [f for f in FEATURE_COLS_WEATHER if f in df.columns]
            # All weather vars → past observed (future weather not known at forecast time)
            TIME_VARYING_UNKNOWN_REALS.extend(
                [f for f in weather_feats if f not in TIME_VARYING_UNKNOWN_REALS])

    df, enc = encode_categoricals(df)
    df = add_time_index(df)
    df = filter_eligible(df)
    df = fill_feature_nans(df)
    training, validation, testing = build_datasets(df)
    build_dataloaders(training, validation, testing, batch_size)
    save_artifacts(df, training, validation, testing, cfg_label=config)
    print_summary(df, training)
    return df, training, validation, testing


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="A", choices=["A","B","C","W"],
                        help="Feature config: A=internal, B=+energy, C=+macro")
    args = parser.parse_args()
    run_tft_preprocessing(RAW_FILE, config=args.config)