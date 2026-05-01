import pickle, json, gc, shutil, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

import torch
import lightning.pytorch as pl
from lightning.pytorch.callbacks import (
    EarlyStopping, LearningRateMonitor, ModelCheckpoint)
from lightning.pytorch.loggers import CSVLogger
from pytorch_forecasting import TemporalFusionTransformer
from pytorch_forecasting.metrics import QuantileLoss
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")
torch.set_float32_matmul_precision("high")

# CONFIG
DATA_DIR = Path("data/tft")
OUT_DIR = Path("model_outputs/tft/config_A")
LOG_DIR = Path("model_outputs/tft/config_A/logs")

HIDDEN_SIZE        = 32
ATTENTION_HEADS    = 2
DROPOUT            = 0.5
HIDDEN_CONT_SIZE   = 16
LEARNING_RATE      = 5e-4
MAX_EPOCHS         = 100
BATCH_SIZE         = 64
GRADIENT_CLIP_VAL  = 0.1
PATIENCE           = 15
QUANTILES          = [0.1, 0.5, 0.9]
SEED               = 42
pl.seed_everything(SEED)

# 1. LOAD
def load_datasets():
    print("\n" + "="*55)
    print("  TFT MODEL  (h=3, year-fix)")
    print("="*55)
    with open(DATA_DIR / "tft_training_dataset.pkl",   "rb") as f: training   = pickle.load(f)
    with open(DATA_DIR / "tft_validation_dataset.pkl", "rb") as f: validation = pickle.load(f)
    with open(DATA_DIR / "tft_test_dataset.pkl",       "rb") as f: testing    = pickle.load(f)
    with open(DATA_DIR / "tft_config.json") as f: config = json.load(f)
    # Set output dirs based on config letter
    cfg_label = config.get("config", "A")
    global OUT_DIR, LOG_DIR, PATIENCE, LEARNING_RATE
    OUT_DIR = Path(f"model_outputs/tft/config_{cfg_label}")
    LOG_DIR = Path(f"model_outputs/tft/config_{cfg_label}/logs")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Config B/C: more features but keep hidden=32 — larger models overfit
    # with only 102 val samples. Increase patience and reduce LR to give
    # VSN more time to learn feature gating at the same model capacity.
    if cfg_label in ("B", "C"):
        PATIENCE      = 25
        LEARNING_RATE = 3e-4
        print(f"  Config {cfg_label} adjustments: patience=25, LR=3e-4, hidden=32 (unchanged)")
    else:
        PATIENCE      = 15
        LEARNING_RATE = 5e-4
    print(f"  Training   : {len(training):,} samples")
    print(f"  Validation : {len(validation):,} samples")
    print(f"  Test       : {len(testing):,} samples")
    print(f"  Plants     : {config['n_plants']} | Countries: {config['n_countries']}")
    print(f"  Horizon    : {config['prediction_length']} months ahead")
    print(f"  Config     : {cfg_label}  |  Output: {OUT_DIR}")
    return training, validation, testing, config


# 2. DATALOADERS
def build_dataloaders(training, validation, testing):
    train_loader = training.to_dataloader(
        train=True, batch_size=BATCH_SIZE,
        num_workers=0, shuffle=True, persistent_workers=False)
    val_loader = validation.to_dataloader(
        train=False, batch_size=BATCH_SIZE*4,
        num_workers=0, persistent_workers=False)
    test_loader = testing.to_dataloader(
        train=False, batch_size=BATCH_SIZE*4,
        num_workers=0, persistent_workers=False)
    print(f"\n  DataLoaders ready | batch={BATCH_SIZE}")
    return train_loader, val_loader, test_loader



# 3. MODEL
def build_model(training):
    model = TemporalFusionTransformer.from_dataset(
        training,
        learning_rate              = LEARNING_RATE,
        hidden_size                = HIDDEN_SIZE,
        attention_head_size        = ATTENTION_HEADS,
        dropout                    = DROPOUT,
        hidden_continuous_size     = HIDDEN_CONT_SIZE,
        loss                       = QuantileLoss(quantiles=QUANTILES),
        log_interval               = 10,
        log_val_interval           = 1,
        log_gradient_flow          = False,
        reduce_on_plateau_patience = 5,
    )
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n  TFT | hidden={HIDDEN_SIZE} | cont={HIDDEN_CONT_SIZE} | "
          f"heads={ATTENTION_HEADS} | dropout={DROPOUT}")
    print(f"  Params: {n:,} | ratio: {n/len(training):.2f} per sample")
    return model

# 4. TRAINER
def build_trainer():
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=PATIENCE,
                      mode="min", verbose=True),
        ModelCheckpoint(monitor="val_loss", dirpath=str(OUT_DIR),
                        filename="best_model", save_top_k=1,
                        mode="min", save_last=True),
        LearningRateMonitor(logging_interval="epoch"),
    ]
    trainer = pl.Trainer(
        max_epochs          = MAX_EPOCHS,
        accelerator         = "cpu",
        devices             = 1,
        gradient_clip_val   = GRADIENT_CLIP_VAL,
        callbacks           = callbacks,
        logger              = CSVLogger(save_dir=str(LOG_DIR), name="tft"),
        enable_progress_bar = True,
        enable_model_summary= True,
        log_every_n_steps   = 10,
    )
    print(f"  Trainer | max_epochs={MAX_EPOCHS} | "
          f"patience={PATIENCE} | clip={GRADIENT_CLIP_VAL}")
    return trainer

# 5. TRAIN
def train(trainer, model, train_loader, val_loader):
    import time
    print(f"\n  Training — early stopping after {PATIENCE} stale epochs\n")
    t0 = time.time()
    trainer.fit(model, train_dataloaders=train_loader,
                val_dataloaders=val_loader)
    gc.collect()
    elapsed = time.time() - t0
    mins, secs = divmod(int(elapsed), 60)
    hours, mins = divmod(mins, 60)
    bv = trainer.callback_metrics.get("val_loss", float("nan"))
    bv = bv.item() if torch.is_tensor(bv) else float(bv)
    print(f"\n  Training complete | best val loss: {bv:.4f}")
    print(f"  Training time    : {hours:02d}h {mins:02d}m {secs:02d}s "
          f"({elapsed:.1f} seconds total)")
    return elapsed

# 6. LOAD BEST
def load_best():
    ckpt = OUT_DIR / "best_model.ckpt"
    if not ckpt.exists(): ckpt = OUT_DIR / "last.ckpt"
    m = TemporalFusionTransformer.load_from_checkpoint(
        str(ckpt), map_location="cpu")
    m.eval()
    print(f"  Loaded: {ckpt.name}")
    return m

# 7. LEARNING CURVES
def plot_learning_curves():
    files = sorted(LOG_DIR.rglob("metrics.csv"))
    if not files: return
    df = pd.read_csv(files[-1])
    fig, ax = plt.subplots(figsize=(10, 4))
    if "train_loss_epoch" in df.columns:
        tr = df.dropna(subset=["train_loss_epoch"])
        # raw train as faint line + smoothed as bold
        ax.plot(tr["epoch"], tr["train_loss_epoch"],
                color="#2563EB", lw=1, alpha=0.25)
        smoothed_tr = tr["train_loss_epoch"].rolling(3, min_periods=1).mean()
        ax.plot(tr["epoch"], smoothed_tr,
                color="#2563EB", lw=2.5, label="Train (smoothed)")

    if "val_loss" in df.columns:
        vl = df.dropna(subset=["val_loss"])
        # raw val as faint dashed line
        ax.plot(vl["epoch"], vl["val_loss"],
                color="#DC2626", lw=1, linestyle="--", alpha=0.25)
        # smoothed val as bold dashed line
        smoothed_vl = vl["val_loss"].rolling(3, min_periods=1).mean()
        ax.plot(vl["epoch"], smoothed_vl,
                color="#DC2626", lw=2.5, linestyle="--", label="Val (smoothed)")
        # mark the best checkpoint epoch
        best_epoch = vl.loc[vl["val_loss"].idxmin(), "epoch"]
        best_loss  = vl["val_loss"].min()
        ax.axvline(best_epoch, color="#059669", lw=1.5,
                   linestyle=":", alpha=0.8)
        ax.scatter([best_epoch], [best_loss], color="#059669",
                   s=80, zorder=5, label=f"Best checkpoint (ep.{int(best_epoch)})")
    ax.set_xlabel("Epoch"); ax.set_ylabel("QuantileLoss")
    ax.set_title("TFT Learning curves (h=3)"); ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "learning_curve.png", dpi=150); plt.close()
    df.to_csv(OUT_DIR / "metrics_history.csv", index=False)
    if "train_loss_epoch" in df.columns and "val_loss" in df.columns:
        ft = df.dropna(subset=["train_loss_epoch"])["train_loss_epoch"].iloc[-1]
        fv = df.dropna(subset=["val_loss"])["val_loss"].iloc[-1]
        ratio = fv / (ft + 1e-9)
        status = "OVERFIT" if ratio > 1.8 else ("UNDERFIT" if fv > 8 else "OK")
        print(f"  Curves | train={ft:.4f} | val={fv:.4f} | "
              f"ratio={ratio:.2f} | {status}")
    print(f"  Saved: learning_curve.png")

# 8. PREDICTION HELPERS
def _get_actuals(dataset, batch_size=256):
    dl = dataset.to_dataloader(train=False, batch_size=batch_size, num_workers=0)
    with torch.no_grad():
        actuals = torch.cat([b[1][0] for b in dl])
    return dl, actuals.numpy()

def _predict_median(model, dataset):
    dl, y_true = _get_actuals(dataset)
    with torch.no_grad():
        y_pred = model.predict(dl, mode="prediction",
                               trainer_kwargs={"accelerator": "cpu"}).numpy()
    return y_pred, y_true

def _predict_quantiles(model, dataset):
    dl, y_true = _get_actuals(dataset)
    with torch.no_grad():
        q = model.predict(dl, mode="quantiles",
                          trainer_kwargs={"accelerator": "cpu"}).numpy()
    return q, y_true

# 9. EVALUATE
def evaluate(model, testing):
    import time
    print(f"\n  Evaluating on test set...")
    t0 = time.time()
    y_pred, y_true = _predict_median(model, testing)
    inference_time = time.time() - t0
    yp = y_pred.flatten(); yt = y_true.flatten()
    mask = np.isfinite(yt) & (yt != 0)
    yp, yt = yp[mask], yt[mask]
    mae  = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    mape = float(np.mean(np.abs((yt-yp)/np.where(yt==0,np.nan,yt)))*100)
    r2   = float(r2_score(yt, yp))
    print(f"\n  TEST METRICS  (h=3 months ahead)")
    print(f"  {'─'*36}")
    print(f"  MAE  : {mae:.3f}")
    print(f"  RMSE : {rmse:.3f}")
    print(f"  MAPE : {mape:.1f}%")
    print(f"  R2   : {r2:.3f}")
    print(f"  {'─'*36}")
    print(f"  Inference time : {inference_time:.2f} seconds "
          f"({len(testing):,} test samples · "
          f"{inference_time/max(len(testing),1)*1000:.1f} ms per sample)")
    result = {"MAE": round(mae,4), "RMSE": round(rmse,4),
              "MAPE": round(mape,4), "R2": round(r2,4), "horizon": 3,
              "inference_seconds": round(inference_time, 2),
              "n_test_samples": len(testing)}
    with open(OUT_DIR / "metrics_summary.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"  Saved: metrics_summary.json")
    return result

# 10. FORECAST PLOTS
def plot_forecasts(model, testing, training, mode="best"):
    """
    mode = "best"  : 12 plants with lowest MAPE  (default)
    mode = "worst" : 12 plants with highest MAPE
    mode = "mixed" : 6 best + 6 worst
    mode = "first" : first 12 in index order
    """
    from scipy.interpolate import make_interp_spline

    print(f"\n  Generating forecast plots (mode={mode})...")
    q, y_true = _predict_quantiles(model, testing)
    h = q.shape[1]
    id_enc = training.categorical_encoders["id"]
    try: gids = testing.index["groups"].numpy()
    except: gids = np.arange(q.shape[0])

    # Compute per-sample MAPE for ranking
    mapes = []
    for i in range(q.shape[0]):
        median = q[i,:,1]
        actual = y_true[i] if i < len(y_true) else np.zeros(h)
        mask   = np.isfinite(actual) & (actual != 0)
        m = float(np.mean(np.abs((actual[mask]-median[mask])/actual[mask]))*100) \
            if mask.sum() > 0 else float("inf")
        mapes.append(m)
    mapes = np.array(mapes)

    # Select indices
    if mode == "best":
        indices = np.argsort(mapes)[:12]
        suffix  = "12 best-performing plants"
    elif mode == "worst":
        indices = np.argsort(mapes)[-12:][::-1]
        suffix  = "12 worst-performing plants"
    elif mode == "mixed":
        indices = list(np.argsort(mapes)[:6]) + list(np.argsort(mapes)[-6:][::-1])
        suffix  = "6 best + 6 worst"
    else:
        indices = np.arange(min(12, q.shape[0]))
        suffix  = "first 12 plants"

    n = len(indices)
    ncols = 3; nrows = int(np.ceil(n / ncols))

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(nrows, ncols,
                              figsize=(ncols * 5.5, nrows * 4), squeeze=False)
    flat = axes.flatten()

    for plot_i, i in enumerate(indices):
        ax     = flat[plot_i]
        steps  = np.arange(1, h + 1)
        actual = y_true[i] if i < len(y_true) else np.zeros(h)
        median = q[i,:,1]; lo = q[i,:,0]; hi = q[i,:,2]

        # Smooth interpolation for visual continuity between forecast points
        steps_d = np.linspace(1, h, 80)
        try:
            k = min(2, h - 1)
            med_s = make_interp_spline(steps, median, k=k)(steps_d)
            lo_s  = make_interp_spline(steps, lo,     k=k)(steps_d)
            hi_s  = make_interp_spline(steps, hi,     k=k)(steps_d)
            act_s = make_interp_spline(steps, actual,  k=k)(steps_d)
            smooth = True
        except Exception:
            smooth = False

        all_vals  = np.concatenate([actual, median, lo, hi])
        val_range = max(all_vals.max() - all_vals.min(), 1.0)
        pad = max(val_range * 0.7, 5.0)
        ax.set_ylim(all_vals.min() - pad, all_vals.max() + pad)
        ax.set_xlim(0.7, h + 0.3)

        if smooth:
            ax.fill_between(steps_d, lo_s, hi_s,
                            alpha=0.12, color="#2563EB", linewidth=0)
        else:
            ax.fill_between(steps, lo, hi,
                            alpha=0.12, color="#2563EB", linewidth=0)

        if smooth:
            ax.plot(steps_d, med_s, color="#2563EB", lw=2.5, zorder=3)
        ax.plot(steps, median, "o", color="#2563EB", ms=8, zorder=5,
                label="Forecast (p50)")


        if smooth:
            ax.plot(steps_d, act_s, color="#DC2626", lw=2.5, zorder=3)
        ax.plot(steps, actual, "D", color="#DC2626", ms=7, zorder=5,
                label="Actual")

        for s in range(h):
            pct_err = abs(actual[s] - median[s]) / (abs(actual[s]) + 1e-9) * 100
            col = "#059669" if pct_err < 5 else \
                  "#D97706" if pct_err < 10 else "#DC2626"
            ax.vlines(steps[s], min(actual[s], median[s]),
                      max(actual[s], median[s]),
                      color=col, lw=2, alpha=0.7, zorder=2)

        # Axis labels and ticks
        ax.set_xticks(steps)
        ax.set_xticklabels([f"M+{s}" for s in steps], fontsize=9)
        ax.set_ylabel("Cost / ton", fontsize=9)
        ax.tick_params(axis="y", labelsize=9)
        ax.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda v, _: f"{v:.0f}"))
        ax.grid(axis="y", alpha=0.2, linestyle="--", color="#94A3B8")

        # Title and MAPE badge
        try: pid = id_enc.inverse_transform([int(gids[i])])[0]
        except: pid = f"#{i}"

        mape_color = "#059669" if mapes[i] < 5 else \
                     "#D97706" if mapes[i] < 10 else "#DC2626"
        ax.set_title(f"Plant {pid}", fontsize=10, fontweight="bold", pad=6)
        ax.text(0.98, 0.96, f"MAPE  {mapes[i]:.1f}%",
                transform=ax.transAxes, ha="right", va="top",
                fontsize=9, color=mape_color, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", fc="white",
                          ec=mape_color, alpha=0.8, lw=1))
        ax.legend(fontsize=8, loc="lower left",
                  framealpha=0.6, edgecolor="none")

    for j in range(n, len(flat)):
        flat[j].set_visible(False)

    fig.suptitle(
        f"TFT  ·  Forecast vs Actual  ·  h=3 months  ·  {suffix}",
        fontsize=13, fontweight="bold", y=1.01, color="#1E293B")
    plt.tight_layout(h_pad=3.5, w_pad=2.5)
    fname = OUT_DIR / f"forecast_vs_actual_{mode}.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close()
    print(f"  Saved: {fname.name}")


# 11. ATTENTION
def plot_attention(model, testing):
    print("\n  Variable importance...")
    try:
        dl = testing.to_dataloader(train=False, batch_size=256, num_workers=0)
        with torch.no_grad():
            raw = model.predict(dl, mode="raw", return_x=True,
                                trainer_kwargs={"accelerator": "cpu"})
        interp = model.interpret_output(raw.output, reduction="sum")
        result = model.plot_interpretation(interp)
        if isinstance(result, dict):
            for name, fig in result.items():
                fname = OUT_DIR / f"attention_{name}.png"
                fig.savefig(fname, dpi=150, bbox_inches="tight")
                plt.close(fig)
                print(f"  Saved: {fname.name}")
        else:
            result.savefig(OUT_DIR/"attention_weights.png",
                           dpi=150, bbox_inches="tight")
            plt.close(result)
            print(f"  Saved: attention_weights.png")
    except Exception as e:
        print(f"  Attention skipped: {e}")

# 12. PER-PLANT METRICS
def per_plant_metrics(model, testing, training):
    print("\n  Per-plant metrics...")
    q, y_true = _predict_quantiles(model, testing)
    id_enc = training.categorical_encoders["id"]
    try: gids = testing.index["groups"].numpy()
    except: gids = np.arange(q.shape[0])
    rows = []
    for i in range(q.shape[0]):
        median = q[i,:,1]
        actual = y_true[i] if i < len(y_true) else np.zeros(q.shape[1])
        mask   = np.isfinite(actual) & (actual != 0)
        if mask.sum() < 1: continue
        yp, yt = median[mask], actual[mask]
        try: pid = id_enc.inverse_transform([int(gids[i])])[0]
        except: pid = f"#{i}"
        rows.append({
            "plant_id": pid,
            "MAE":  round(float(mean_absolute_error(yt, yp)), 3),
            "RMSE": round(float(np.sqrt(mean_squared_error(yt, yp))), 3),
            "MAPE": round(float(np.mean(
                np.abs((yt-yp)/np.where(yt==0,np.nan,yt)))*100), 2),
            "R2":   round(float(r2_score(yt, yp)) if len(yt)>1
                          else float("nan"), 3),
            "n": int(mask.sum()),
        })
    df = pd.DataFrame(rows).sort_values("MAPE", ascending=False)
    df.to_csv(OUT_DIR/"per_plant_metrics.csv", index=False)
    print(f"  Saved: per_plant_metrics.csv")
    print(f"  Mean MAPE  : {df['MAPE'].mean():.1f}%")
    print(f"  Median MAPE: {df['MAPE'].median():.1f}%")
    print(f"  MAPE < 10% : {(df['MAPE']<10).sum()}/{len(df)} plants")
    return df

# MAIN
def run():
    shutil.rmtree(LOG_DIR, ignore_errors=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    training, validation, testing, config = load_datasets()
    train_loader, val_loader, _ = build_dataloaders(training, validation, testing)
    model   = build_model(training)
    trainer = build_trainer()
    train(trainer, model, train_loader, val_loader)
    best     = load_best()
    plot_learning_curves()
    metrics  = evaluate(best, testing)
    plot_forecasts(best, testing, training, mode="best")
    plot_forecasts(best, testing, training, mode="worst")
    plot_forecasts(best, testing, training, mode="mixed")
    plot_attention(best, testing)
    pp_df    = per_plant_metrics(best, testing, training)

    # Save label encoder so plant '#N' IDs can be decoded back to real IDs
    import pickle
    id_enc = training.categorical_encoders["id"]
    enc_path = OUT_DIR / "id_encoder.pkl"
    with open(enc_path, "wb") as f:
        pickle.dump(id_enc, f)
    print(f"  Saved id_encoder → {enc_path.name} "
          f"({len(id_enc.classes_)} plants)")

    print(f"\n{'='*55}")
    print(f"  DONE  (h=3 months ahead)")
    print(f"  MAE={metrics['MAE']}  RMSE={metrics['RMSE']}  "
          f"MAPE={metrics['MAPE']}%  R2={metrics['R2']}")
    print(f"  Inference time : {metrics.get('inference_seconds','N/A')}s")
    print(f"  Outputs → {OUT_DIR}/")
    print(f"{'='*55}\n")
    return best, training, metrics, pp_df

if __name__ == "__main__":
    run()