import json, pickle, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")
torch.manual_seed(42)

DATA_DIR = Path("data/lstm")

# CONFIG
HIDDEN_SIZE   = 64
NUM_LAYERS    = 2
DROPOUT       = 0.3
LEARNING_RATE = 1e-3
BATCH_SIZE    = 64
MAX_EPOCHS    = 100
PATIENCE      = 15

# MODEL DEFINITION
class LSTMForecaster(nn.Module):
    def __init__(self, n_features: int, hidden: int,
                 n_layers: int, horizon: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size    = n_features,
            hidden_size   = hidden,
            num_layers    = n_layers,
            dropout       = dropout if n_layers > 1 else 0.0,
            batch_first   = True,
            bidirectional = False,   # unidirectional — appropriate for causal forecasting
        )
        self.dropout = nn.Dropout(dropout)
        self.head    = nn.Sequential(
            nn.Linear(hidden, hidden),   # hidden (not hidden*2 — unidirectional)
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, horizon),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        last   = out[:, -1, :]   # take last timestep hidden state
        return self.head(self.dropout(last))

# LOAD DATA
def load_data():
    X_train = torch.FloatTensor(np.load(DATA_DIR / "X_train.npy"))
    y_train = torch.FloatTensor(np.load(DATA_DIR / "y_train.npy"))
    X_val   = torch.FloatTensor(np.load(DATA_DIR / "X_val.npy"))
    y_val   = torch.FloatTensor(np.load(DATA_DIR / "y_val.npy"))
    X_test  = torch.FloatTensor(np.load(DATA_DIR / "X_test.npy"))
    y_test  = torch.FloatTensor(np.load(DATA_DIR / "y_test.npy"))
    with open(DATA_DIR / "config.json") as f:
        cfg = json.load(f)
    config  = cfg.get("config", "A")
    out_dir = Path(f"model_outputs/lstm/config_{config}")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"✅ Data loaded | Config {config}")
    print(f"   X_train: {X_train.shape} | X_val: {X_val.shape} | X_test: {X_test.shape}")
    print(f"   Output dir : {out_dir}")
    return X_train, y_train, X_val, y_val, X_test, y_test, cfg, out_dir

# TRAIN
def train_lstm(X_train, y_train, X_val, y_val, cfg, OUT_DIR):
    print("\n" + "="*55)
    print("  LSTM TRAINING")
    print("="*55)

    n_feat   = cfg["n_features"]
    horizon  = cfg["horizon"]
    model    = LSTMForecaster(n_feat, HIDDEN_SIZE, NUM_LAYERS,
                               horizon, DROPOUT)
    n_params = sum(p.numel() for p in model.parameters())
    ratio    = n_params / len(X_train)
    print(f"  LSTM (unidirectional) | hidden={HIDDEN_SIZE} | layers={NUM_LAYERS} | "
          f"dropout={DROPOUT} | params={n_params:,} | ratio={ratio:.1f}/sample")

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5, factor=0.5)
    criterion = nn.MSELoss()

    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=BATCH_SIZE, shuffle=True)

    best_val_loss = float("inf")
    patience_cnt  = 0
    history       = {"train": [], "val": []}

    for epoch in range(MAX_EPOCHS):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(loss.item())

        # Validation
        model.eval()
        with torch.no_grad():
            val_pred = model(X_val)
            val_loss = criterion(val_pred, y_val).item()

        train_loss = np.mean(train_losses)
        history["train"].append(train_loss)
        history["val"].append(val_loss)
        scheduler.step(val_loss)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d} | train={train_loss:.4f} | "
                  f"val={val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_cnt  = 0
            torch.save(model.state_dict(), OUT_DIR / "best_model.pt")
        else:
            patience_cnt += 1
            if patience_cnt >= PATIENCE:
                print(f"  Early stopping at epoch {epoch+1} | "
                      f"best val: {best_val_loss:.4f}")
                break

    return model, history, best_val_loss

# EVALUATE
def evaluate(model, X_test, y_test, cfg, OUT_DIR):
    print(f"\n  Evaluating on test set...")

    # Load best checkpoint
    model.load_state_dict(torch.load(OUT_DIR / "best_model.pt",
                                      map_location="cpu"))
    model.eval()

    with torch.no_grad():
        y_pred = model(X_test).numpy()

    y_true = y_test.numpy()
    yp = y_pred.flatten()
    yt = y_true.flatten()
    mask = np.isfinite(yt) & (yt != 0)
    yp, yt = yp[mask], yt[mask]

    mae  = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    mape = float(np.mean(np.abs((yt - yp) / yt)) * 100)
    r2   = float(r2_score(yt, yp))

    print(f"\n  LSTM TEST METRICS  (h=3)")
    print(f"  {'─'*36}")
    print(f"  MAE  : {mae:.3f}")
    print(f"  RMSE : {rmse:.3f}")
    print(f"  MAPE : {mape:.1f}%")
    print(f"  R2   : {r2:.3f}")

    result = {"model": "LSTM", "MAE": round(mae,4), "RMSE": round(rmse,4),
              "MAPE": round(mape,4), "R2": round(r2,4)}
    with open(OUT_DIR / "metrics.json", "w") as f:
        json.dump(result, f, indent=2)

    # Save predictions
    preds_df = pd.DataFrame({
        "actual":    y_test.numpy().flatten()[:len(yp)],
        "predicted": y_pred.flatten()[:len(yp)],
    })
    preds_df.to_csv(OUT_DIR / "predictions.csv", index=False)
    return result, y_pred

# PLOTS
def plot_learning_curve(history, OUT_DIR):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(history["train"], color="#2563EB", lw=2, label="Train")
    ax.plot(history["val"],   color="#DC2626", lw=2, linestyle="--", label="Val")
    ax.set_xlabel("Epoch"); ax.set_ylabel("MSE Loss")
    ax.set_title("LSTM Learning curves (h=3)")
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "learning_curve.png", dpi=150)
    plt.close()
    print(f"  💾 {OUT_DIR}/learning_curve.png")

    ft = history["train"][-1]
    fv = history["val"][-1]
    ratio = fv / (ft + 1e-9)
    status = "OVERFIT" if ratio > 1.8 else "OK"
    print(f"  Curves | train={ft:.4f} | val={fv:.4f} | ratio={ratio:.2f} | {status}")

# MAIN
def run():
    X_train, y_train, X_val, y_val, X_test, y_test, cfg, OUT_DIR = load_data()
    model, history, best_val = train_lstm(X_train, y_train, X_val, y_val, cfg, OUT_DIR)
    plot_learning_curve(history, OUT_DIR)
    metrics, y_pred = evaluate(model, X_test, y_test, cfg, OUT_DIR)
    print(f"\n{'='*55}")
    print(f"  DONE | MAE={metrics['MAE']} RMSE={metrics['RMSE']} "
          f"MAPE={metrics['MAPE']}% R2={metrics['R2']}")
    print(f"  Outputs → {OUT_DIR}/")
    print(f"{'='*55}\n")
    return model, metrics


if __name__ == "__main__":
    run()