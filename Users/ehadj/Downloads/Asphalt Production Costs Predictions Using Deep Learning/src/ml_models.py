# ASPHALT COST FORECASTING — XGBoost & LightGBM MODELS

import json, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

DATA_DIR = Path("data/ml")

# LOAD DATA
def load_data():
    train = pd.read_parquet(DATA_DIR / "train.parquet")
    val   = pd.read_parquet(DATA_DIR / "val.parquet")
    test  = pd.read_parquet(DATA_DIR / "test.parquet")
    with open(DATA_DIR / "config.json") as f:
        cfg = json.load(f)
    config = cfg.get("config", "A")
    out_dir = Path(f"model_outputs/ml/config_{config}")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"✅ Data loaded | Config {config} | train={len(train):,} val={len(val):,} test={len(test):,}")
    print(f"   Output dir : {out_dir}")
    return train, val, test, cfg, out_dir

# METRICS
def compute_metrics(y_true, y_pred, name: str) -> dict:
    mask  = np.isfinite(y_true) & (y_true != 0)
    yt, yp = y_true[mask], y_pred[mask]
    mae   = float(mean_absolute_error(yt, yp))
    rmse  = float(np.sqrt(mean_squared_error(yt, yp)))
    mape  = float(np.mean(np.abs((yt - yp) / yt)) * 100)
    r2    = float(r2_score(yt, yp))
    print(f"\n  {name} TEST METRICS")
    print(f"  {'─'*36}")
    print(f"  MAE  : {mae:.3f}")
    print(f"  RMSE : {rmse:.3f}")
    print(f"  MAPE : {mape:.1f}%")
    print(f"  R2   : {r2:.3f}")
    return {"model": name, "MAE": round(mae,4), "RMSE": round(rmse,4),
            "MAPE": round(mape,4), "R2": round(r2,4)}


# XGBOOST
def train_xgboost(train, val, test, cfg, OUT_DIR):
    print("\n" + "="*55)
    print("  XGBOOST")
    print("="*55)
    try:
        import xgboost as xgb
    except ImportError:
        print("  xgboost not installed — run: pip install xgboost")
        return None, None

    feats  = cfg["feature_cols"]
    target = cfg["target"]
    config = cfg.get("config", "A")

    dtrain = xgb.DMatrix(train[feats], label=train[target])
    dval   = xgb.DMatrix(val[feats],   label=val[target])
    dtest  = xgb.DMatrix(test[feats],  label=test[target])

    # Stronger regularisation for Config B/C — more features need more control
    params = {
        "objective":        "reg:squarederror",
        "eval_metric":      "rmse",
        "learning_rate":    0.03 if config in ("B","C") else 0.05,
        "max_depth":        4,
        "min_child_weight": 15 if config in ("B","C") else 10,
        "subsample":        0.7 if config in ("B","C") else 0.8,
        "colsample_bytree": 0.7 if config in ("B","C") else 0.8,
        "reg_alpha":        0.5 if config in ("B","C") else 0.1,
        "reg_lambda":       2.0 if config in ("B","C") else 1.0,
        "seed":             42,
    }
    print(f"  XGBoost Config {config} | "
          f"lr={params['learning_rate']} reg_alpha={params['reg_alpha']}")

    model = xgb.train(
        params, dtrain,
        num_boost_round   = 1000,
        evals             = [(dtrain,"train"), (dval,"val")],
        early_stopping_rounds = 50,
        verbose_eval      = 100,
    )

    y_pred = model.predict(dtest)
    y_true = test[target].values
    metrics = compute_metrics(y_true, y_pred, "XGBoost")

    # Save predictions
    preds = test[["id","date","target_h3"]].copy()
    preds["predicted"] = y_pred
    preds.to_csv(OUT_DIR / "xgb_predictions.csv", index=False)

    with open(OUT_DIR / "xgb_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Feature importance
    fi = pd.Series(model.get_score(importance_type="gain")).sort_values(
        ascending=False).head(20)

    return model, metrics, fi


# LIGHTGBM
def train_lightgbm(train, val, test, cfg, OUT_DIR):
    print("\n" + "="*55)
    print("  LIGHTGBM")
    print("="*55)
    try:
        import lightgbm as lgb
    except ImportError:
        print("  lightgbm not installed — run: pip install lightgbm")
        return None, None

    feats  = cfg["feature_cols"]
    target = cfg["target"]
    config = cfg.get("config", "A")

    dtrain = lgb.Dataset(train[feats], label=train[target])
    dval   = lgb.Dataset(val[feats],   label=val[target],
                          reference=dtrain)

    # Stronger regularisation for Config B/C — more features, same dataset size
    params = {
        "objective":         "regression",
        "metric":            "rmse",
        "learning_rate":     0.03 if config in ("B","C") else 0.05,
        "num_leaves":        25 if config in ("B","C") else 31,
        "max_depth":         4  if config in ("B","C") else 5,
        "min_child_samples": 25 if config in ("B","C") else 20,
        "subsample":         0.7 if config in ("B","C") else 0.8,
        "colsample_bytree":  0.7 if config in ("B","C") else 0.8,
        "reg_alpha":         0.5 if config in ("B","C") else 0.1,
        "reg_lambda":        2.0 if config in ("B","C") else 1.0,
        "verbose":           -1,
        "seed":              42,
    }
    print(f"  LightGBM Config {config} | "
          f"lr={params['learning_rate']} leaves={params['num_leaves']}")

    callbacks = [lgb.early_stopping(50, verbose=False),
                 lgb.log_evaluation(100)]

    model = lgb.train(
        params, dtrain,
        num_boost_round   = 1000,
        valid_sets        = [dtrain, dval],
        valid_names       = ["train", "val"],
        callbacks         = callbacks,
    )

    y_pred = model.predict(test[feats])
    y_true = test[target].values
    metrics = compute_metrics(y_true, y_pred, "LightGBM")

    preds = test[["id","date","target_h3"]].copy()
    preds["predicted"] = y_pred
    preds.to_csv(OUT_DIR / "lgbm_predictions.csv", index=False)

    with open(OUT_DIR / "lgbm_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    fi = pd.Series(
        dict(zip(model.feature_name(),
                 model.feature_importance(importance_type="gain")))
    ).sort_values(ascending=False).head(20)

    return model, metrics, fi


# PLOTS
def plot_feature_importance(fi_xgb, fi_lgbm, OUT_DIR):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, fi, name, color in [
        (axes[0], fi_xgb,  "XGBoost",  "#2563EB"),
        (axes[1], fi_lgbm, "LightGBM", "#059669"),
    ]:
        if fi is None: continue
        fi.plot(kind="barh", ax=ax, color=color, alpha=0.8)
        ax.set_title(f"{name} — feature importance (gain)", fontsize=11)
        ax.set_xlabel("Gain"); ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  💾 {OUT_DIR}/feature_importance.png")


def plot_predictions(cfg, OUT_DIR):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, fname, name, color in [
        (axes[0], "xgb_predictions.csv",  "XGBoost",  "#2563EB"),
        (axes[1], "lgbm_predictions.csv", "LightGBM", "#059669"),
    ]:
        fpath = OUT_DIR / fname
        if not fpath.exists(): continue
        df = pd.read_csv(fpath)
        ax.scatter(df["target_h3"], df["predicted"],
                   alpha=0.4, s=15, color=color)
        lo = min(df["target_h3"].min(), df["predicted"].min())
        hi = max(df["target_h3"].max(), df["predicted"].max())
        ax.plot([lo, hi], [lo, hi], "k--", lw=1, alpha=0.5)
        ax.set_xlabel("Actual cost/ton"); ax.set_ylabel("Predicted cost/ton")
        ax.set_title(f"{name} — actual vs predicted (test)", fontsize=11)
        ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "predictions_scatter.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  💾 {OUT_DIR}/predictions_scatter.png")


# MAIN
def run():
    print("\n" + "="*55)
    print("  ML MODELS  (XGBoost + LightGBM)")
    print("="*55)
    train, val, test, cfg, OUT_DIR = load_data()

    xgb_model, xgb_metrics, fi_xgb   = train_xgboost(train, val, test, cfg, OUT_DIR)
    lgbm_model, lgbm_metrics, fi_lgbm = train_lightgbm(train, val, test, cfg, OUT_DIR)

    plot_feature_importance(fi_xgb, fi_lgbm, OUT_DIR)
    plot_predictions(cfg, OUT_DIR)

    # Save combined summary
    summary = []
    if xgb_metrics:  summary.append(xgb_metrics)
    if lgbm_metrics: summary.append(lgbm_metrics)
    with open(OUT_DIR / "ml_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*55}")
    print(f"  DONE — outputs → {OUT_DIR}/")
    print(f"{'='*55}\n")
    return xgb_model, lgbm_model, xgb_metrics, lgbm_metrics


if __name__ == "__main__":
    run()