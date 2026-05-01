import json, argparse, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

warnings.filterwarnings("ignore")

OUT_DIR  = Path("data")
OUT_DIR.mkdir(parents=True, exist_ok=True)

COUNTRY_NAMES = {
    "HU": "Hungary",  "SK": "Slovakia", "CZ": "Czechia",
    "SI": "Slovenia", "PL": "Poland",   "RO": "Romania",  "HR": "Croatia",
}

# 1. LOAD
def load_margin_data(filepath: str) -> pd.DataFrame:
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    if path.suffix.lower() in [".xlsx", ".xls"]:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)

    print(f"  Loaded: {len(df)} rows from {path.name}")
    print(f"  Columns: {list(df.columns)}")

    # Normalise column names — handle variations in spacing and symbols
    rename = {}
    for col in df.columns:
        col_clean = col.strip().lower()
        # Country column
        if "countr" in col_clean:
            rename[col] = "COUNTRY"
        # Year column
        elif col_clean == "year":
            rename[col] = "year"
        # Production cost: "Prod cost €/T" or similar
        elif ("prod" in col_clean and "cost" in col_clean) or              (col_clean.startswith("prod") and "cost" in col_clean):
            rename[col] = "prod_cost_ton"
        # Sales price: "SALES PRICE €/T" or "SALE PRICE €/T"
        elif ("sales" in col_clean or "sale" in col_clean) and              ("price" in col_clean or "prix" in col_clean):
            rename[col] = "sale_price_ton"
        # Margin ratio: "Margin ratio %" — must check before margin_ton
        elif "margin" in col_clean and ("ratio" in col_clean or "%" in col_clean):
            rename[col] = "margin_ratio_pct"
        # Margin per ton: "Margin €/T"
        elif "margin" in col_clean:
            rename[col] = "margin_ton"

    df = df.rename(columns=rename)

    # Validate required columns
    required = ["COUNTRY", "year", "prod_cost_ton",
                "sale_price_ton", "margin_ton", "margin_ratio_pct"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"\n  Available columns after rename: {list(df.columns)}")
        raise ValueError(
            f"Missing columns after rename: {missing}\n"
            f"Please check your file column names match the expected format.")

    # Clean
    df["COUNTRY"] = df["COUNTRY"].astype(str).str.strip().str.upper()
    df["year"]    = pd.to_numeric(df["year"], errors="coerce")
    for col in ["prod_cost_ton","sale_price_ton","margin_ton","margin_ratio_pct"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["COUNTRY","year","margin_ton","margin_ratio_pct"])
    print(f"  Valid rows: {len(df)} | "
          f"Countries: {sorted(df['COUNTRY'].unique())} | "
          f"Years: {sorted(df['year'].unique())}")
    return df

# 2. DERIVE PARAMETERS
def derive_risk_params(df: pd.DataFrame) -> dict:
    params = {}

    for country, grp in df.groupby("COUNTRY"):
        grp = grp.sort_values("year")

        # ── Core margin statistics
        target_margin_ratio = float(grp["margin_ratio_pct"].mean())
        margin_std          = float(grp["margin_ratio_pct"].std()) \
                              if len(grp) > 1 else 0.0
        worst_margin_ton    = float(grp["margin_ton"].min())
        best_margin_ton     = float(grp["margin_ton"].max())
        mean_margin_ton     = float(grp["margin_ton"].mean())

        # ── Sale price
        mean_sale_price     = float(grp["sale_price_ton"].mean())
        mean_prod_cost      = float(grp["prod_cost_ton"].mean())

        # ── Risk buffer
        # Two cases depending on whether the country ever had a loss-making year:
        #
        # Case 1 — worst year was loss-making (worst_margin_ton < 0):
        #   buffer = abs(worst loss) — covers the worst historical per-tonne loss
        #   e.g. worst = -8.5 → buffer = 8.5 EUR/ton
        #
        # Case 2 — always profitable (worst_margin_ton >= 0):
        #   buffer = margin swing (best - worst) — captures how much the margin
        #   can deteriorate relative to the best observed year, even without a loss
        #   e.g. best = 18.0, worst = +1.0 → buffer = 17.0 EUR/ton
        #   This prevents near-zero buffers for stable countries like HR/SI
        #   which never had negative margins even in 2022

        if worst_margin_ton < 0:
            risk_buffer_max = abs(worst_margin_ton)
        else:
            risk_buffer_max = best_margin_ton - worst_margin_ton

        # ── Spike threshold ──────────────────────────────────────────────────
        # Cost level above which contracts become loss-making
        # = the average selling price (contracts are priced near this)
        spike_threshold = mean_sale_price

        # ── Breakeven frequency ──────────────────────────────────────────────
        # Fraction of years where margin was negative
        breakeven_freq = float((grp["margin_ton"] < 0).mean())

        params[country] = {
            "country_name":       COUNTRY_NAMES.get(country, country),
            "n_years":            int(len(grp)),
            "years_covered":      [int(y) for y in grp["year"].tolist()],

            # Margin statistics
            "target_margin_ratio":round(target_margin_ratio, 3),
            "margin_std_pct":     round(margin_std, 3),
            "worst_margin_ton":   round(worst_margin_ton, 2),
            "best_margin_ton":    round(best_margin_ton, 2),
            "mean_margin_ton":    round(mean_margin_ton, 2),

            # Pricing
            "mean_sale_price":    round(mean_sale_price, 2),
            "mean_prod_cost":     round(mean_prod_cost, 2),

            # Risk parameters (used by risk_strategy.py)
            "risk_buffer_max":    round(risk_buffer_max, 2),
            "spike_threshold":    round(spike_threshold, 2),
            "breakeven_freq":     round(breakeven_freq, 3),

            # Bid formula components
            # bid = p50_forecast × (1 + target_margin_ratio/100)
            #     + risk_buffer_max × spike_prob
            "target_margin_pct":  round(target_margin_ratio, 2),
        }

    return params

# 3. PRINT SUMMARY
def print_summary(params: dict):
    print(f"\n  ── Derived Risk Parameters per Country ──────────────────────")
    print(f"  {'Country':<8} {'Target':>8} {'StdDev':>8} "
          f"{'Worst':>8} {'Buffer':>8} {'Spike€':>8} {'Loss%':>8}")
    print(f"  {'─'*60}")
    for country, p in sorted(params.items()):
        print(f"  {country:<8} "
              f"{p['target_margin_pct']:>7.1f}%  "
              f"{p['margin_std_pct']:>7.1f}%  "
              f"{p['worst_margin_ton']:>7.2f}  "
              f"{p['risk_buffer_max']:>7.2f}  "
              f"{p['spike_threshold']:>7.2f}  "
              f"{p['breakeven_freq']*100:>7.0f}%")

    print(f"\n  Column guide:")
    print(f"    Target  = mean historical margin % → bid markup target")
    print(f"    StdDev  = year-to-year margin variability")
    print(f"    Worst   = worst annual margin €/ton (negative = loss)")
    print(f"    Buffer  = max risk buffer €/ton (covers worst historical loss)")
    print(f"    Spike€  = sale price = cost level above which contract loses money")
    print(f"    Loss%   = % of years with negative margin")

    print(f"\n  Bid price formula (derived, no arbitrary values):")
    print(f"    bid = p50_forecast × (1 + target_margin/100)")
    print(f"        + risk_buffer_max × spike_prob")
    print(f"\n  Where spike_prob ∈ [0,1] scales from TFT p10/p50/p90.")
    print(f"  All parameters derived from {list(params.values())[0]['years_covered']} data.")


# 4. PLOT
def plot_margin_profile(df: pd.DataFrame, params: dict):
    countries = sorted(df["COUNTRY"].unique())
    n  = len(countries)
    fig, axes = plt.subplots(2, (n+1)//2, figsize=(14, 8))
    fig.suptitle("Historical margin profile per country (2023–2025)\n"
                 "Basis for risk framework parameters",
                 fontsize=12, fontweight="bold")
    axes = axes.flatten()

    colors = {
        "HU":"#2563EB","SK":"#DC2626","CZ":"#D97706",
        "SI":"#059669","PL":"#7C3AED","RO":"#DB2777","HR":"#0891B2"
    }

    for i, country in enumerate(countries):
        ax  = axes[i]
        sub = df[df["COUNTRY"]==country].sort_values("year")
        p   = params[country]

        years  = sub["year"].values
        margin = sub["margin_ton"].values
        col    = colors.get(country, "#94A3B8")

        bars = ax.bar(years, margin, color=col, alpha=0.8,
                      width=0.6, edgecolor="white")
        ax.axhline(0, color="black", lw=1.2)
        ax.axhline(p["mean_margin_ton"], color=col, lw=2,
                   linestyle="--", alpha=0.7,
                   label=f"Mean {p['mean_margin_ton']:.1f} €/T")
        ax.axhline(p["worst_margin_ton"], color="#EF4444", lw=1.5,
                   linestyle=":", alpha=0.8,
                   label=f"Worst {p['worst_margin_ton']:.1f} €/T")

        for bar, val in zip(bars, margin):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + (0.3 if val >= 0 else -1.5),
                    f"{val:.1f}", ha="center", fontsize=9, fontweight="500")

        ax.set_title(f"{country} — {COUNTRY_NAMES.get(country,country)}\n"
                     f"Target: {p['target_margin_pct']:.1f}%  "
                     f"Buffer: {p['risk_buffer_max']:.1f} €/T",
                     fontsize=9)
        ax.set_xticks(years)
        ax.set_xticklabels([str(int(y)) for y in years], fontsize=8)
        ax.set_ylabel("Margin €/ton", fontsize=8)
        ax.legend(fontsize=7)
        ax.grid(axis="y", alpha=0.25, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for j in range(len(countries), len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    out = Path("model_outputs/risk/margin_profile.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {out}")


# MAIN
def run(filepath: str):
    print("\n" + "="*60)
    print("  RISK PARAMETER DERIVATION")
    print("  Source: annual margin data per country")
    print("="*60)

    df     = load_margin_data(filepath)
    params = derive_risk_params(df)
    print_summary(params)

    # Save JSON
    out_json = OUT_DIR / "risk_params.json"
    with open(out_json, "w") as f:
        json.dump(params, f, indent=2)
    print(f"\n  Saved: {out_json}")
    print(f"  risk_strategy.py will read this file automatically.")

    # Plot
    plot_margin_profile(df, params)

    print(f"\n{'='*60}")
    print(f"  DONE — risk_params.json ready for risk_strategy.py")
    print(f"{'='*60}\n")
    return params


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", default="data/margin.csv",
                        help="Path to margin dataset (CSV or Excel)")
    args = parser.parse_args()
    run(args.file)