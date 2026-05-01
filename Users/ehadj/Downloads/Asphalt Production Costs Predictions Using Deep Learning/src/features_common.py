import pandas as pd
import numpy as np
import warnings
from pathlib import Path
warnings.filterwarnings("ignore")

COST_COLS = [
    "Total Energy COSTS", "RAP COSTS", "Bitumen COSTS",
    "White costs", "Fixed costs", "Other costs",
]
TARGET    = "cost_per_ton"
TRAIN_END = "2024-06-01"

EXTERNAL_FILE = Path("data/external/external_data.csv")

# BASE FEATURE LIST (Config A — internal only)
FEATURE_COLS_A = [
    "rap_ratio","bitumen_ratio","white_ratio","energy_cost_share",
    "energy_intensity","log_production","is_low_production",
    "month","quarter","month_sin","month_cos","season_enc",
    "temp_clim","rain_clim",
    "cost_yoy_pct","cost_mom_pct","cost_direction","cost_vs_plant_mean",
    "cost_lag1","cost_lag2","cost_lag3","cost_lag6","cost_lag12",
    "cost_roll3_mean","cost_roll3_std","cost_roll6_mean","cost_roll6_std",
    "plant_seasonal_idx","country_seasonal_idx",
]

# Config B: energy price SIGNALS → Bitumen COSTS + Total Energy COSTS
FEATURE_COLS_ENERGY = [
    # Rate of change — stable across train/test periods
    "brent_yoy",              # Brent year-over-year % change
    "gas_yoy",               # gas year-over-year % change
    # Smoothed trend — removes week-to-week noise
    "brent_roll3",            # 3-month rolling Brent average (shifted 1m)
    "gas_roll3",             # 3-month rolling gas average (shifted 1m)
    # Relative ratio — captures refinery margin dynamics
    "brent_gas_ratio",        # Brent/gas ratio (bitumen vs energy cost pressure)
    # Domain-knowledge interactions — pre-computed expected cost impact
    "brent_cost_pressure", # bitumen_ratio × brent_yoy / 100
    "energy_cost_pressure",  # energy_cost_share × gas_yoy / 100
]

# Config C: weather signals on top of B → Total Energy COSTS
# hdd = heating degree days (how cold the month was → heating energy)
# temp_actual = actual temperature (year-to-year variation that temp_clim misses)
FEATURE_COLS_WEATHER = [
    "hdd_lag1",                             # HDD lag 1 — heating energy last month
    "hdd_roll3",                            # 3-month rolling HDD — seasonal trend
    "temp_actual",                          # actual measured temperature this month
    "temp_deviation",                       # temp_actual − temp_clim (anomaly signal)
]

FEATURE_COLS_B = FEATURE_COLS_A + FEATURE_COLS_ENERGY
FEATURE_COLS_C = FEATURE_COLS_B + FEATURE_COLS_WEATHER
FEATURE_COLS_W = FEATURE_COLS_A + FEATURE_COLS_WEATHER  # Weather only — no energy prices (clean ablation)


def get_feature_cols(config: str = "A") -> list:
    """Return the feature column list for a given config."""
    mapping = {"A": FEATURE_COLS_A, "B": FEATURE_COLS_B,
               "C": FEATURE_COLS_C, "W": FEATURE_COLS_W}
    return mapping[config.upper()]

# DATE PARSING
def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for fmt in ("%b-%Y", "%B-%Y", "%Y-%m", "%m/%Y", "%m-%Y",
                "%b-%y", "%B-%y", "%d/%m/%Y", "%m/%d/%Y"):
        try:
            df["date"] = pd.to_datetime(df["Month_Year"], format=fmt); break
        except (ValueError, TypeError): continue
    else:
        try:
            df["date"] = pd.to_datetime(df["Month_Year"], format="mixed")
        except Exception:
            df["date"] = pd.to_datetime(df["Month_Year"])
    return df.sort_values(["id", "date"]).reset_index(drop=True)


# TARGET
def build_target(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Total Cost"] = df[COST_COLS].sum(axis=1)
    df[TARGET]       = df["Total Cost"] / df["Production (T)"].replace(0, np.nan)
    return df.dropna(subset=[TARGET]).copy()

# OUTLIER TREATMENT
def treat_outliers(df: pd.DataFrame,
                   low_pct: int = 1, high_pct: int = 99,
                   prod_pct: int = 10,
                   train_end: str = TRAIN_END) -> pd.DataFrame:
    df = df.copy()
    train_mask = df["date"] <= train_end
    cap_lo  = df[train_mask].groupby("id")[TARGET].quantile(low_pct  / 100)
    cap_hi  = df[train_mask].groupby("id")[TARGET].quantile(high_pct / 100)
    prod_lo = df[train_mask].groupby("id")["Production (T)"].quantile(
        prod_pct / 100)
    for pid in df["id"].unique():
        mask = df["id"] == pid
        df.loc[mask, TARGET] = df.loc[mask, TARGET].clip(
            lower=cap_lo.get(pid, -np.inf),
            upper=cap_hi.get(pid,  np.inf))
        df.loc[mask, "is_low_production"] = (
            df.loc[mask, "Production (T)"].fillna(0) < prod_lo.get(pid, 0)
        ).astype(float)
    return df

# CLIMATOLOGICAL WEATHER
def add_climatological_weather(df: pd.DataFrame,
                                train_end: str = TRAIN_END) -> pd.DataFrame:
    df = df.copy()
    df["month_num"] = df["date"].dt.month
    train = df[df["date"] <= train_end]
    clim_t = train.groupby(["COUNTRY","month_num"])["Temperature (C°)"].mean()
    clim_r = train.groupby(["COUNTRY","month_num"])["rain precipitation (mm)"].mean()
    for country in df["COUNTRY"].dropna().unique():
        for agg in [clim_t, clim_r]:
            if (country, 2) not in agg.index:
                j = agg.get((country,1), np.nan)
                m = agg.get((country,3), np.nan)
                if not (np.isnan(j) or np.isnan(m)):
                    agg[(country,2)] = (j + m) / 2
    clim = pd.concat([clim_t.rename("temp_clim"),
                      clim_r.rename("rain_clim")], axis=1).reset_index()
    df   = df.merge(clim, on=["COUNTRY","month_num"], how="left")
    for col in ["temp_clim","rain_clim"]:
        df[col] = df.groupby("COUNTRY")[col].transform(
            lambda s: s.ffill().bfill()).fillna(0)
    return df

# INTERNAL FEATURE ENGINEERING  (Config A)
def build_internal_features(df: pd.DataFrame,
                             train_end: str = TRAIN_END) -> pd.DataFrame:
    """All features derived from the raw asphalt dataset."""
    df = df.copy()
    df["id"]       = df["id"].astype(str)
    df["month_num"] = df["date"].dt.month

    # Calendar
    df["month"]      = df["date"].dt.month
    df["quarter"]    = df["date"].dt.quarter
    df["year"]       = df["date"].dt.year
    df["month_sin"]  = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"]  = np.cos(2 * np.pi * df["month"] / 12)
    df["season_enc"] = df["month"].map({
        12:0,1:0,2:0, 3:1,4:1,5:1,
         6:2,7:2,8:2, 9:3,10:3,11:3}).astype(float)

    # Operational ratios
    prod       = df["Production (T)"].replace(0, np.nan)
    total_cost = df["Total Cost"].replace(0, np.nan)
    df["energy_intensity"]  = df["Total energy (kwh)"] / prod
    df["rap_ratio"]         = df["RAP pr (T)"]          / prod
    df["bitumen_ratio"]     = df["Bitumen pr (T)"]      / prod
    df["white_ratio"]       = df["Total white pr (T)"]  / prod
    df["log_production"]    = np.log1p(df["Production (T)"].fillna(0))
    df["energy_cost_share"] = df["Total Energy COSTS"]  / total_cost

    # Momentum
    df["cost_yoy_pct"] = df.groupby("id")[TARGET].transform(
        lambda s: s.pct_change(12) * 100)
    df["cost_mom_pct"] = df.groupby("id")[TARGET].transform(
        lambda s: s.pct_change(1) * 100)

    # Direction
    cost_3m = df.groupby("id")[TARGET].transform(lambda s: s.shift(3))
    df["cost_direction"] = (df[TARGET] > cost_3m).astype(float)

    trail = df.groupby("id")[TARGET].transform(
        lambda s: s.shift(1).rolling(12, min_periods=3).mean())
    df["cost_vs_plant_mean"] = (df[TARGET] - trail).clip(-50, 50)

    # Lags
    for lag in [1, 2, 3, 6, 12]:
        df[f"cost_lag{lag}"] = df.groupby("id")[TARGET].transform(
            lambda s: s.shift(lag))

    # Rolling
    for win in [3, 6]:
        df[f"cost_roll{win}_mean"] = df.groupby("id")[TARGET].transform(
            lambda s: s.shift(1).rolling(win, min_periods=1).mean())
        df[f"cost_roll{win}_std"]  = df.groupby("id")[TARGET].transform(
            lambda s: s.shift(1).rolling(win, min_periods=2).std().fillna(0))

    # Seasonal indices (train-set only — no leakage)
    train_mask = df["date"] <= train_end
    pm_avg = df[train_mask].groupby(["id","month_num"])[TARGET].mean()
    pa_avg = df[train_mask].groupby("id")[TARGET].mean()
    df = df.merge(pm_avg.rename("_pm").reset_index(), on=["id","month_num"], how="left")
    df = df.merge(pa_avg.rename("_pa").reset_index(), on="id", how="left")
    df["plant_seasonal_idx"] = (
        (df["_pm"] / df["_pa"].replace(0,np.nan) - 1) * 100
    ).fillna(0).clip(-50, 50)
    df.drop(columns=["_pm","_pa"], inplace=True)

    cm_avg = df[train_mask].groupby(["COUNTRY","month_num"])[TARGET].mean()
    ca_avg = df[train_mask].groupby("COUNTRY")[TARGET].mean()
    df = df.merge(cm_avg.rename("_cm").reset_index(), on=["COUNTRY","month_num"], how="left")
    df = df.merge(ca_avg.rename("_ca").reset_index(), on="COUNTRY", how="left")
    df["country_seasonal_idx"] = (
        (df["_cm"] / df["_ca"].replace(0,np.nan) - 1) * 100
    ).fillna(0).clip(-50, 50)
    df.drop(columns=["_cm","_ca"], inplace=True)

    return df
# EXTERNAL FEATURE ENGINEERING  (Configs B and C)
def load_external_data() -> pd.DataFrame | None:
    """Load the pre-fetched external data CSV."""
    if not EXTERNAL_FILE.exists():
        print(f"  ⚠️  External data not found at {EXTERNAL_FILE}")
        print(f"      Run: python src/fetch_external_data.py first")
        return None
    ext = pd.read_csv(EXTERNAL_FILE)
    ext["date"] = pd.to_datetime(ext["date"])
    return ext


def add_energy_features(df: pd.DataFrame,
                         ext: pd.DataFrame,
                         train_end: str = TRAIN_END) -> pd.DataFrame:

    df    = df.copy()
    ext_g = ext[["date","brent_eur_bbl","gas_eur_mwh"]].drop_duplicates("date").copy()
    ext_g = ext_g.sort_values("date").reset_index(drop=True)

    # YoY % change (lag 1 applied after YoY to avoid leakage)
    ext_g["brent_yoy"]   = ext_g["brent_eur_bbl"].pct_change(12).shift(1) * 100
    ext_g["gas_yoy"]    = ext_g["gas_eur_mwh"].pct_change(12).shift(1) * 100

    # 3-month rolling average shifted 1 month (smoothed trend, no leakage)
    ext_g["brent_roll3"] = ext_g["brent_eur_bbl"].rolling(3, min_periods=1).mean().shift(1)
    ext_g["gas_roll3"]  = ext_g["gas_eur_mwh"].rolling(3, min_periods=1).mean().shift(1)

    # Brent/gas ratio (both shifted — relative cost dynamics)
    brent_s = ext_g["brent_eur_bbl"].shift(1)
    gas_s  = ext_g["gas_eur_mwh"].shift(1)
    ext_g["brent_gas_ratio"] = (brent_s / gas_s.replace(0, np.nan)).clip(0, 50)
    # Merge to panel — global series, join on date only
    ext_merge = ext_g[["date","brent_yoy","gas_yoy",
                        "brent_roll3","gas_roll3","brent_gas_ratio"]]
    df = df.merge(ext_merge, on="date", how="left")

    # Clip YoY to prevent extreme values from 2020 crash / 2022 spike
    for col in ["brent_yoy","gas_yoy"]:
        if col in df.columns:
            df[col] = df[col].clip(-80, 150)
    # brent_cost_pressure: this plant's bitumen weight × Brent price change
    # = expected % impact on bitumen cost for this specific plant
    if "bitumen_ratio" in df.columns and "brent_yoy" in df.columns:
        df["brent_cost_pressure"] = (
            df["bitumen_ratio"] * df["brent_yoy"] / 100
        ).clip(-2, 2)

    # energy_cost_pressure: this plant's energy weight × gas price change
    # = expected % impact on energy cost for this specific plant
    if "energy_cost_share" in df.columns and "gas_yoy" in df.columns:
        df["energy_cost_pressure"] = (
            df["energy_cost_share"] * df["gas_yoy"] / 100
        ).clip(-2, 2)

    energy_added = [c for c in FEATURE_COLS_ENERGY if c in df.columns]
    print(f"   ✅ Energy features added ({len(energy_added)}): "
          f"YoY changes, rolling averages, ratio, interactions")
    print(f"      No raw price levels — rate-of-change + plant interactions only")
    return df


def add_weather_features(df: pd.DataFrame,
                          ext: pd.DataFrame,
                          train_end: str = TRAIN_END) -> pd.DataFrame:
    df = df.copy()

    weather_cols = [c for c in ["date","COUNTRY","hdd","temp_actual"]
                    if c in ext.columns]
    if len(weather_cols) < 4:
        print(f"   ⚠️  Weather columns missing from external data: "
              f"{set(['date','COUNTRY','hdd','temp_actual']) - set(ext.columns)}")
        return df

    ext_w = ext[["date", "COUNTRY", "hdd", "temp_actual"]].copy()

    # HDD lag 1 (last month's cold drives this month's energy bill)
    ext_w["hdd_lag1"] = ext_w.groupby("COUNTRY")["hdd"].shift(1)

    # 3-month rolling HDD (seasonal heating trend)
    ext_w["hdd_roll3"] = (
        ext_w.groupby("COUNTRY")["hdd"]
        .transform(lambda s: s.rolling(3, min_periods=1).mean().shift(1))
    )

    # Temperature deviation from climatological average (anomaly)
    # temp_clim is already in df — merge temp_actual then compute deviation
    keep = ["date", "COUNTRY", "temp_actual", "hdd_lag1", "hdd_roll3"]
    df = df.merge(ext_w[keep], on=["date", "COUNTRY"], how="left")

    # Compute anomaly: actual − climatological average
    if "temp_clim" in df.columns and "temp_actual" in df.columns:
        df["temp_deviation"] = (df["temp_actual"] - df["temp_clim"]).clip(-20, 20)
    else:
        df["temp_deviation"] = 0.0

    weather_added = [c for c in FEATURE_COLS_WEATHER if c in df.columns]
    print(f"   ✅ Weather features added ({len(weather_added)}): "
          f"hdd_lag1, hdd_roll3, temp_actual, temp_deviation")
    print(f"      HDD + temp → Total Energy COSTS")
    return df



# MASTER FEATURE BUILDER
def build_features(df: pd.DataFrame,
                   train_end: str = TRAIN_END,
                   config: str = "A") -> pd.DataFrame:
    config = config.upper()
    df = build_internal_features(df, train_end=train_end)

    if config in ("B", "C"):
        ext = load_external_data()
        if ext is not None:
            df = add_energy_features(df, ext, train_end=train_end)
        else:
            print(f"  ⚠️  Falling back to Config A (external data missing)")
            config = "A"

    if config == "C":
        ext = load_external_data()
        if ext is not None:
            df = add_weather_features(df, ext, train_end=train_end)

    # Final NaN / Inf cleanup
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].replace([np.inf,-np.inf], np.nan)
    for col in num_cols:
        if df[col].isna().any():
            if col in df.columns:
                df[col] = df.groupby("id")[col].transform(
                    lambda s: s.ffill().bfill()).fillna(0)
    for col in ["cost_yoy_pct","cost_mom_pct",
                "brent_yoy","gas_yoy"]:
        if col in df.columns:
            df[col] = df[col].clip(-200, 200)

    return df


FEATURE_COLS = FEATURE_COLS_A