import pandas as pd
import numpy as np
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

OUT_DIR = Path("data/external")
OUT_DIR.mkdir(parents=True, exist_ok=True)

START = "2019-01-01"   # extra year for lag / YoY computation
END   = "2025-12-31"

COUNTRIES = {
    "HU": "Hungary",
    "SK": "Slovakia",
    "CZ": "Czechia",
    "SI": "Slovenia",
    "PL": "Poland",
    "RO": "Romania",
    "HR": "Croatia",
}



# 1. BRENT CRUDE + NATURAL GAS  (EUR values)
def fetch_energy_prices() -> pd.DataFrame:
    print("\n  Fetching energy prices (Brent crude + natural gas)...")
    try:
        import pandas_datareader as pdr

        # ── Brent crude (USD/barrel, daily)
        brent = pdr.get_data_fred("DCOILBRENTEU", start=START, end=END)
        brent = brent.resample("MS").mean()
        brent.columns = ["brent_usd_bbl"]

        # ── EUR/USD exchange rate
        # DEXUSEU: USD per 1 EUR (e.g. 1.08 means 1 EUR = 1.08 USD)
        # To convert USD price → EUR: divide by DEXUSEU
        fx = pdr.get_data_fred("DEXUSEU", start=START, end=END)
        fx = fx.resample("MS").mean()
        fx.columns = ["fx_usd_per_eur"]

        # ── Natural gas (USD/MMBtu, monthly)
        # PNGASEUUSDM = IMF European natural gas, USD per million BTU
        # Tracks NBP/TTF prices — relevant for Central European industrial buyers
        gas = pdr.get_data_fred("PNGASEUUSDM", start=START, end=END)
        gas = gas.resample("MS").mean()
        gas.columns = ["gas_usd_mmbtu"]

        # ── Combine and convert to EUR
        df = pd.concat([brent, gas, fx], axis=1).reset_index()
        df.columns = ["date", "brent_usd_bbl", "gas_usd_mmbtu", "fx_usd_per_eur"]
        df["date"] = pd.to_datetime(df["date"]).dt.to_period("M").dt.to_timestamp()

        # Brent: USD/barrel → EUR/barrel
        # Division by fx_usd_per_eur: (USD/bbl) / (USD/EUR) = EUR/bbl
        df["brent_eur_bbl"] = df["brent_usd_bbl"] / df["fx_usd_per_eur"]

        # Gas: USD/MMBtu → EUR/MWh
        # 1 MMBtu = 0.29307 MWh
        # (USD/MMBtu) / (USD/EUR) / 0.293 = EUR/MWh
        df["gas_eur_mwh"] = (df["gas_usd_mmbtu"] / df["fx_usd_per_eur"]) / 0.293

        result = df[["date", "brent_eur_bbl", "gas_eur_mwh"]].copy()
        result = result.dropna(subset=["brent_eur_bbl", "gas_eur_mwh"])

        print(f"  ✅ Energy prices fetched: {len(result)} monthly rows")
        print(f"     Brent range : {result['brent_eur_bbl'].min():.1f}–"
              f"{result['brent_eur_bbl'].max():.1f} EUR/barrel")
        print(f"     Gas range   : {result['gas_eur_mwh'].min():.1f}–"
              f"{result['gas_eur_mwh'].max():.1f} EUR/MWh")
        print(f"     Date range  : {result['date'].min().date()} → "
              f"{result['date'].max().date()}")
        return result

    except ImportError:
        print(f"  ⚠️  pandas_datareader not installed")
        print(f"      Run: pip install pandas-datareader")
        return _placeholder_energy()
    except Exception as e:
        print(f"  ⚠️  Energy price fetch failed: {e}")
        print(f"      Falling back to placeholder data")
        return _placeholder_energy()


def _placeholder_energy() -> pd.DataFrame:

    print(f"\n  ⚠️  WARNING: Using placeholder energy data.")
    print(f"      This will invalidate Config B/C results.")
    print(f"      Install pandas-datareader and rerun.")
    dates = pd.date_range(START, END, freq="MS")
    np.random.seed(42)
    brent = 55 + np.cumsum(np.random.randn(len(dates)) * 3)
    brent = np.clip(brent, 18, 110)
    # 2022 energy crisis spike
    spike = np.where(
        (dates >= "2022-01-01") & (dates < "2023-01-01"),
        np.linspace(0, 80, sum(
            (dates >= "2022-01-01") & (dates < "2023-01-01"))), 0)
    gas = 25 + np.cumsum(np.random.randn(len(dates)) * 1.5)
    gas = np.clip(gas, 8, 240)
    return pd.DataFrame({
        "date":         dates,
        "brent_eur_bbl": brent,
        "gas_eur_mwh":   gas,
    })



# 2. HEATING DEGREE DAYS + ACTUAL TEMPERATURE

def fetch_weather_data() -> pd.DataFrame:

    print("\n  Fetching weather data (HDD + temperature) from Eurostat...")
    try:
        import eurostat
        country_codes = list(COUNTRIES.keys())

        hdd_raw = eurostat.get_data_df(
            "nrg_chdd_m",
            filter_pars={"geo": country_codes, "indic_nrg": "HDD"}
        )
        hdd_long = _eurostat_wide_to_long(hdd_raw, "hdd")

        if len(hdd_long) == 0:
            raise ValueError("Empty HDD dataset returned from Eurostat")

        # Derive actual temperature from HDD
        hdd_long["days_in_month"] = pd.to_datetime(hdd_long["date"]).dt.days_in_month
        hdd_long["temp_actual"]   = (
            15 - hdd_long["hdd"] / hdd_long["days_in_month"]
        ).clip(-25, 35)
        hdd_long.drop(columns=["days_in_month"], inplace=True)

        n_countries = hdd_long["COUNTRY"].nunique()
        print(f"  ✅ Weather data fetched: {len(hdd_long)} country-month rows")
        print(f"     Countries   : {sorted(hdd_long['COUNTRY'].unique().tolist())}")
        print(f"     HDD range   : {hdd_long['hdd'].min():.0f}–"
              f"{hdd_long['hdd'].max():.0f} degree-days/month")
        print(f"     Temp range  : {hdd_long['temp_actual'].min():.1f}–"
              f"{hdd_long['temp_actual'].max():.1f} °C")
        print(f"     Date range  : {hdd_long['date'].min().date()} → "
              f"{hdd_long['date'].max().date()}")

        # Warn if any target country is missing
        missing = set(country_codes) - set(hdd_long["COUNTRY"].unique())
        if missing:
            print(f"  ⚠️  Countries missing from Eurostat HDD: {missing}")
            print(f"      Will use placeholder values for these countries")

        return hdd_long

    except ImportError:
        print(f"  ⚠️  eurostat package not installed: pip install eurostat")
        return _placeholder_weather()
    except Exception as e:
        print(f"  ⚠️  Weather fetch failed: {e}")
        print(f"      Falling back to placeholder weather data")
        return _placeholder_weather()


def _eurostat_wide_to_long(df: pd.DataFrame, value_name: str) -> pd.DataFrame:
    """Convert Eurostat wide-format (years as columns) to long format."""
    # Handle different column name formats across eurostat package versions
    geo_col = next(
        (c for c in df.columns if "geo" in str(c).lower()), None)
    if geo_col is None:
        raise ValueError(f"No geo column found. Columns: {list(df.columns)}")

    # Time columns: YYYY-MM format or numeric year
    time_cols = [
        c for c in df.columns
        if str(c) != geo_col and (
            (len(str(c)) == 7 and "-" in str(c) and "Q" not in str(c)) or
            (len(str(c)) == 4 and str(c).isdigit())
        )
    ]

    long = df[[geo_col] + time_cols].melt(
        id_vars=[geo_col], var_name="period", value_name=value_name)
    long.rename(columns={geo_col: "COUNTRY"}, inplace=True)

    # Parse date
    long["date"] = pd.to_datetime(
        long["period"].astype(str).str[:7],
        format="%Y-%m", errors="coerce")
    long = long.dropna(subset=["date"])
    long[value_name] = pd.to_numeric(long[value_name], errors="coerce")

    # Keep target countries only
    long = long[long["COUNTRY"].isin(list(COUNTRIES.keys()))]
    long = long[["date", "COUNTRY", value_name]].dropna()
    long["date"] = long["date"].dt.to_period("M").dt.to_timestamp()

    return long.sort_values(["COUNTRY", "date"]).reset_index(drop=True)


def _placeholder_weather() -> pd.DataFrame:
    print(f"\n  ⚠️  WARNING: Using placeholder weather data.")
    print(f"      Install eurostat package and rerun.")
    dates = pd.date_range(START, END, freq="MS")
    np.random.seed(42)

    country_profiles = {
        "HU": {"hdd_jan": 390, "hdd_jul": 5,  "temp_jan": 0},
        "SK": {"hdd_jan": 430, "hdd_jul": 4,  "temp_jan": -2},
        "CZ": {"hdd_jan": 410, "hdd_jul": 5,  "temp_jan": -1},
        "SI": {"hdd_jan": 350, "hdd_jul": 6,  "temp_jan": 1},
        "PL": {"hdd_jan": 460, "hdd_jul": 4,  "temp_jan": -3},
        "RO": {"hdd_jan": 450, "hdd_jul": 4,  "temp_jan": -2},
        "HR": {"hdd_jan": 280, "hdd_jul": 3,  "temp_jan": 4},
    }

    rows = []
    for code, prof in country_profiles.items():
        months = np.array([d.month for d in pd.DatetimeIndex(dates)])
        hdd_base = np.where(
            months <= 2,  prof["hdd_jan"],
            np.where(months == 3,  prof["hdd_jan"] * 0.6,
            np.where(months >= 11, prof["hdd_jan"] * 0.7,
            np.where(months >= 5,  prof["hdd_jul"],
                     prof["hdd_jan"] * 0.3))))
        hdd_vals  = (hdd_base + np.random.randn(len(dates)) * 25).clip(0, 650)
        days      = np.array([d.days_in_month
                               for d in pd.DatetimeIndex(dates)])
        temp_vals = (15 - hdd_vals / days).clip(-20, 35)
        rows.append(pd.DataFrame({
            "date":        dates,
            "COUNTRY":     code,
            "hdd":         hdd_vals,
            "temp_actual": temp_vals,
        }))
    return pd.concat(rows, ignore_index=True)


# 3. ASSEMBLE + SAVE
def build_external_dataset() -> pd.DataFrame:
    print("\n" + "="*60)
    print("  EXTERNAL DATA FETCHER")
    print("  Variable → cost column traceability:")
    print("    brent_eur_bbl  → Bitumen COSTS   (crude = bitumen feedstock)")
    print("    gas_eur_mwh    → Energy COSTS    (plant heating fuel)")
    print("    hdd            → Energy COSTS    (heating volume per month)")
    print("    temp_actual    → Energy COSTS    (year-to-year variation)")
    print(f"  Countries: {', '.join(COUNTRIES.keys())}")
    print("="*60)

    energy_df  = fetch_energy_prices()   # global — same for all countries
    weather_df = fetch_weather_data()    # per country

    # Base grid: all countries × all months in range
    all_dates     = pd.date_range(START, END, freq="MS")
    all_countries = list(COUNTRIES.keys())
    base = pd.DataFrame(
        [(c, d) for c in all_countries for d in all_dates],
        columns=["COUNTRY", "date"]
    )

    # Energy is global — join on date only (same value for all countries)
    merged = base.merge(
        energy_df[["date", "brent_eur_bbl", "gas_eur_mwh"]],
        on="date", how="left"
    )

    # Weather is country-level — join on date + country
    merged = merged.merge(
        weather_df[["date", "COUNTRY", "hdd", "temp_actual"]],
        on=["date", "COUNTRY"], how="left"
    )

    # Fill remaining gaps per country
    # Forward-fill first (recent data propagates forward for recent missing months)
    # Backward-fill second (handles missing data at start of series)
    for col in ["brent_eur_bbl", "gas_eur_mwh", "hdd", "temp_actual"]:
        merged[col] = merged.groupby("COUNTRY")[col].transform(
            lambda s: s.ffill().bfill())

    # Filter to dataset range
    merged = merged[
        (merged["date"] >= "2019-01-01") &
        (merged["date"] <= "2025-12-31")
    ].copy()
    merged = merged.sort_values(["COUNTRY", "date"]).reset_index(drop=True)

    # ── Quality check
    n_nan = merged.isna().sum().sum()
    if n_nan > 0:
        print(f"\n  ⚠️  {n_nan} NaN values remain after fill:")
        print(merged.isna().sum()[merged.isna().sum() > 0])
    else:
        print(f"\n  ✅ No missing values after fill")

    # ── Save
    out_path = OUT_DIR / "external_data.csv"
    merged.to_csv(out_path, index=False)

    print(f"\n  ✅ Saved → {out_path}")
    print(f"     Rows      : {len(merged):,}")
    print(f"     Countries : {merged['COUNTRY'].nunique()} "
          f"({', '.join(sorted(merged['COUNTRY'].unique()))})")
    print(f"     Columns   : {list(merged.columns)}")
    print(f"     Date range: {merged['date'].min().date()} → "
          f"{merged['date'].max().date()}")

    print(f"\n  Sanity check — expected values:")
    print(f"     Brent April 2020 ≈ 18–22 EUR/bbl (COVID collapse)")
    print(f"     Brent June 2022  ≈ 95–110 EUR/bbl (energy crisis)")
    print(f"     Gas  Aug  2022   ≈ 200–230 EUR/MWh (energy crisis peak)")
    print(f"     HDD  Jan  2022 SK ≈ 350–500 degree-days")

    # Print actual values for verification
    for label, filt, col in [
        ("Brent Apr 2020", merged["date"] == "2020-04-01", "brent_eur_bbl"),
        ("Brent Jun 2022", merged["date"] == "2022-06-01", "brent_eur_bbl"),
        ("Gas   Aug 2022", merged["date"] == "2022-08-01", "gas_eur_mwh"),
    ]:
        val = merged.loc[filt, col].mean()
        print(f"     {label}: {val:.1f}")

    sk_jan22 = merged.loc[
        (merged["date"] == "2022-01-01") & (merged["COUNTRY"] == "SK"), "hdd"
    ]
    if not sk_jan22.empty:
        print(f"     HDD Jan 2022 SK: {sk_jan22.values[0]:.0f}")

    print(f"\n  Next steps:")
    print(f"    python src/preprocessing_ml.py   --config C")
    print(f"    python src/preprocessing_lstm.py --config C")
    print(f"    python src/preprocessing_tft.py  --config C\n")
    return merged


if __name__ == "__main__":
    build_external_dataset()