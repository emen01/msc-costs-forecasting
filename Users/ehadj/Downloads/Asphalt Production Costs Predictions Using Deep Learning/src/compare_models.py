import json, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

warnings.filterwarnings("ignore")

OUT_DIR = Path("model_outputs/comparison")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CONFIGS = ["A", "B", "C"]
CONFIG_LABELS = {
    "A": "Config A\n(internal only)",
    "B": "Config B\n(+ energy prices)",
    "C": "Config C\n(+ weather)",
}

MODEL_COLORS = {
    "XGBoost":  "#F59E0B",
    "LightGBM": "#10B981",
    "LSTM":     "#8B5CF6",
    "TFT":      "#2563EB",
}

COMPLEXITY = {
    "XGBoost":  1,
    "LightGBM": 2,
    "LSTM":     3,
    "TFT":      4,
}

# Metric file paths per config per model
def get_metric_paths(config: str) -> dict:
    return {
        "XGBoost":  Path(f"model_outputs/ml/config_{config}/xgb_metrics.json"),
        "LightGBM": Path(f"model_outputs/ml/config_{config}/lgbm_metrics.json"),
        "LSTM":     Path(f"model_outputs/lstm/config_{config}/metrics.json"),
        "TFT":      Path(f"model_outputs/tft/config_{config}/metrics_summary.json"),
    }

# LOAD ALL METRICS
def load_all_metrics() -> pd.DataFrame:
    rows = []
    for config in CONFIGS:
        paths = get_metric_paths(config)
        for model, path in paths.items():
            if not path.exists():
                print(f"  ⚠️  Missing: {path} — skipping")
                continue
            with open(path) as f:
                m = json.load(f)
            rows.append({
                "Config":     config,
                "Model":      model,
                "Complexity": COMPLEXITY[model],
                "MAE":        round(float(m.get("MAE",  m.get("mae",  np.nan))), 3),
                "RMSE":       round(float(m.get("RMSE", m.get("rmse", np.nan))), 3),
                "MAPE":       round(float(m.get("MAPE", m.get("mape", np.nan))), 3),
                "R2":         round(float(m.get("R2",   m.get("r2",   np.nan))), 3),
            })
    return pd.DataFrame(rows)


# PRINT FULL TABLE
def print_full_table(df: pd.DataFrame):
    print("\n" + "="*75)
    print("  FULL MODEL COMPARISON  (h=3 months ahead, real test plants)")
    print("="*75)
    for config in CONFIGS:
        sub = df[df["Config"] == config].sort_values("Complexity")
        if sub.empty:
            continue
        print(f"\n  ── Config {config} ──────────────────────────────────────────")
        print(f"  {'Model':<12} {'MAE':>7} {'RMSE':>7} {'MAPE':>7} {'R²':>7}  Complexity")
        print(f"  {'─'*58}")
        best_r2 = sub["R2"].max()
        for _, row in sub.iterrows():
            marker = " ◄ best" if row["R2"] == best_r2 else ""
            stars  = "★" * int(row["Complexity"])
            print(f"  {row['Model']:<12} "
                  f"{row['MAE']:>7.3f} "
                  f"{row['RMSE']:>7.3f} "
                  f"{row['MAPE']:>6.1f}% "
                  f"{row['R2']:>7.3f}  "
                  f"{stars}{marker}")
    print(f"\n  Complexity: ★=XGBoost ★★=LightGBM ★★★=LSTM ★★★★=TFT")


# PLOT 1 — BAR CHART PER CONFIG
def plot_by_config(df: pd.DataFrame):
    available = [c for c in CONFIGS if c in df["Config"].values]
    if not available:
        return
    n_configs = len(available)
    fig, axes = plt.subplots(n_configs, 4,
                              figsize=(18, 4 * n_configs), squeeze=False)
    fig.suptitle("Model comparison by config — h=3 months ahead",
                 fontsize=13, fontweight="bold", y=1.01)

    metrics  = ["MAE", "RMSE", "MAPE", "R2"]
    titles   = ["MAE (lower = better)", "RMSE (lower = better)",
                "MAPE % (lower = better)", "R² (higher = better)"]

    for row_i, config in enumerate(available):
        sub = df[df["Config"] == config].sort_values("Complexity")
        for col_i, (metric, title) in enumerate(zip(metrics, titles)):
            ax     = axes[row_i][col_i]
            vals   = sub[metric].values
            models = sub["Model"].values
            colors = [MODEL_COLORS[m] for m in models]

            bars = ax.bar(models, vals, color=colors,
                          alpha=0.85, width=0.55,
                          edgecolor="white", linewidth=1.5)

            for bar, val in zip(bars, vals):
                if not np.isfinite(val): continue
                ax.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() + max(np.nanmax(vals), 0.01) * 0.02,
                        f"{val:.1f}{'%' if metric=='MAPE' else ''}",
                        ha="center", va="bottom", fontsize=9)

            best_i = int(np.nanargmax(vals)) if metric=="R2" else int(np.nanargmin(vals))
            bars[best_i].set_edgecolor("#1E293B")
            bars[best_i].set_linewidth(2.5)

            if col_i == 0:
                ax.set_ylabel(f"Config {config}", fontsize=10, fontweight="bold")
            ax.set_title(title if row_i == 0 else "", fontsize=9)
            ax.tick_params(axis="x", labelsize=8, rotation=15)
            ax.grid(axis="y", alpha=0.25, linestyle="--")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            if metric == "R2":
                ax.set_ylim(min(0, np.nanmin(vals) - 0.1),
                            min(1.0, np.nanmax(vals) * 1.25))
            else:
                ax.set_ylim(0, np.nanmax(vals) * 1.2)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "comparison_by_config.png", dpi=150,
                bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  💾 comparison_by_config.png")

# PLOT 2 — TRADEOFF: COMPLEXITY VS MAPE, ONE LINE PER CONFIG
def plot_tradeoff(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Complexity vs performance — all configs",
                 fontsize=12, fontweight="bold")

    config_styles = {"A": "-", "B": "--", "C": ":"}
    config_colors = {"A": "#1E293B", "B": "#2563EB", "C": "#DC2626"}

    for ax, metric, ylabel, invert in [
        (axes[0], "MAPE", "MAPE % (lower = better)", True),
        (axes[1], "R2",   "R²  (higher = better)",   False),
    ]:
        for config in CONFIGS:
            sub = df[(df["Config"] == config)].dropna(
                subset=[metric]).sort_values("Complexity")
            if sub.empty: continue
            ax.plot(sub["Complexity"], sub[metric],
                    linestyle=config_styles[config],
                    color=config_colors[config],
                    lw=2, marker="o", ms=7,
                    label=f"Config {config}")
            for _, row in sub.iterrows():
                ax.annotate(
                    row["Model"],
                    (row["Complexity"], row[metric]),
                    textcoords="offset points",
                    xytext=(6, 4), fontsize=8,
                    color=config_colors[config])

        ax.set_xlabel("Model complexity  (★ → ★★★★)", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_xticks([1, 2, 3, 4])
        ax.set_xticklabels(["XGBoost", "LightGBM", "LSTM", "TFT"], fontsize=9)
        ax.legend(fontsize=9)
        ax.grid(alpha=0.2, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "tradeoff_all_configs.png", dpi=150,
                bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  💾 tradeoff_all_configs.png")

# PLOT 3 — CONFIG IMPROVEMENT PER MODEL (A→B→C)
def plot_config_improvement(df: pd.DataFrame):
    models   = ["XGBoost", "LightGBM", "LSTM", "TFT"]
    n_models = len(models)
    fig, axes = plt.subplots(1, n_models, figsize=(14, 4), squeeze=False)
    fig.suptitle("MAPE improvement across configs — per model",
                 fontsize=12, fontweight="bold")

    for col_i, model in enumerate(models):
        ax  = axes[0][col_i]
        sub = df[df["Model"] == model].sort_values("Config")
        if sub.empty:
            ax.set_title(f"{model}\n(no data)")
            continue
        configs = sub["Config"].values
        mapes   = sub["MAPE"].values
        colors  = [MODEL_COLORS[model]] * len(configs)

        bars = ax.bar(configs, mapes, color=colors, alpha=0.8,
                      width=0.5, edgecolor="white", linewidth=1.5)

        for bar, val in zip(bars, mapes):
            if not np.isfinite(val): continue
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.1,
                    f"{val:.1f}%", ha="center", va="bottom", fontsize=9)

        ax.set_title(f"{model}", fontsize=10, fontweight="bold")
        ax.set_xlabel("Config")
        if col_i == 0:
            ax.set_ylabel("MAPE %")
        ax.set_ylim(0, max(np.nanmax(mapes) * 1.3, 5))
        ax.grid(axis="y", alpha=0.25, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "config_improvement.png", dpi=150,
                bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  💾 config_improvement.png")

# MAIN
def run():
    print("\n" + "="*55)
    print("  FULL MODEL COMPARISON  (Configs A / B / C)")
    print("="*55)

    df = load_all_metrics()

    if df.empty:
        print("  No metrics found. Train models first.")
        print("  Expected paths like:")
        print("    model_outputs/ml/config_A/xgb_metrics.json")
        print("    model_outputs/lstm/config_A/metrics.json")
        print("    model_outputs/tft/config_A/metrics_summary.json")
        return

    print_full_table(df)

    df.to_csv(OUT_DIR / "full_comparison_table.csv", index=False)
    print(f"\n  💾 full_comparison_table.csv")

    plot_by_config(df)
    plot_tradeoff(df)
    plot_config_improvement(df)

    print(f"\n{'='*55}")
    print(f"  DONE — outputs → {OUT_DIR}/")
    configs_done = sorted(df["Config"].unique())
    print(f"  Configs loaded : {configs_done}")
    for config in configs_done:
        sub  = df[df["Config"] == config]
        best = sub.loc[sub["R2"].idxmax()]
        print(f"  Config {config} best  : {best['Model']} "
              f"(MAPE={best['MAPE']}%, R²={best['R2']})")
    print(f"{'='*55}\n")
    return df


if __name__ == "__main__":
    run()