"""
=============================================================================
ASPHALT COST FORECASTING — TFT-ANCHORED BID PRICING
=============================================================================
Computes a recommended bid price per plant using TFT probabilistic
forecasts (p10 / p50 / p90).

Formula:
  bid_price = p50 x (1 + target_margin) + risk_buffer_max x spike_prob

  where:
    spike_prob = clip((p90 - threshold) / (p90 - p10), 0, 1)
    threshold  = country breakeven price from data/risk_params.json

Output: model_outputs/risk/
  bid_prices.csv     per-plant bid price with formula components
  bid_prices.txt     human-readable report showing formula per plant
=============================================================================
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json, pickle, warnings
import numpy as np
import pandas as pd
from pathlib import Path
import torch

warnings.filterwarnings("ignore")

TFT_DIR     = Path("model_outputs/tft/config_C")
DATA_DIR    = Path("data/tft")
OUT_DIR     = Path("model_outputs/risk")
PARAMS_FILE = Path("data/risk_params.json")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_TARGET_MARGIN   = 0.12
DEFAULT_RISK_BUFFER_MAX = 10.0


def load_risk_params():
    if not PARAMS_FILE.exists():
        print(f"  WARNING: {PARAMS_FILE} not found — using defaults")
        return {}
    with open(PARAMS_FILE) as f:
        params = json.load(f)
    print(f"  Risk params: {sorted(params.keys())}")
    return params


def get_country_params(country, risk_params):
    if country in risk_params:
        p = risk_params[country]
        return {
            "target_margin":   p["target_margin_pct"] / 100,
            "risk_buffer_max": p["risk_buffer_max"],
            "spike_threshold": p["spike_threshold"],
        }
    return {
        "target_margin":   DEFAULT_TARGET_MARGIN,
        "risk_buffer_max": DEFAULT_RISK_BUFFER_MAX,
        "spike_threshold": None,
    }


def load_tft_predictions():
    print("\n" + "="*60)
    print("  TFT-ANCHORED BID PRICING")
    print("="*60)
    from pytorch_forecasting import TemporalFusionTransformer
    ckpt = TFT_DIR / "best_model.ckpt"
    if not ckpt.exists():
        fallback = Path("model_outputs/tft/config_A/best_model.ckpt")
        if fallback.exists():
            print(f"  Config B not found — using Config A")
            ckpt = fallback
        else:
            raise FileNotFoundError("No checkpoint found. Run tft_model.py first.")
    model = TemporalFusionTransformer.load_from_checkpoint(str(ckpt), map_location="cpu")
    model.eval()
    with open(DATA_DIR / "tft_test_dataset.pkl",     "rb") as f: testing  = pickle.load(f)
    with open(DATA_DIR / "tft_training_dataset.pkl", "rb") as f: training = pickle.load(f)
    test_loader = testing.to_dataloader(train=False, batch_size=256, num_workers=0)
    print(f"  Running inference...")
    with torch.no_grad():
        q      = model.predict(test_loader, mode="quantiles",
                               trainer_kwargs={"accelerator": "cpu"}).numpy()
        y_true = torch.cat([b[1][0] for b in test_loader]).numpy()
    id_enc = training.categorical_encoders["id"]
    try:
        gids      = testing.index["groups"].numpy()
        plant_ids = [id_enc.inverse_transform([int(g)])[0] for g in gids]
    except Exception:
        plant_ids = [f"plant_{i}" for i in range(q.shape[0])]
    print(f"  {q.shape[0]} samples | horizon={q.shape[1]}")
    return q, y_true, plant_ids, training


def load_plant_metadata():
    """
    Returns (plant_country, real_ids) mappings.
    Uses saved id_encoder.pkl for exact #N -> real_id decoding.
    """
    try:
        raw  = pd.read_parquet(DATA_DIR / "asphalt_tft_clean.parquet")
        real = raw[~raw["id"].astype(str).str.contains("_v", na=False)]
        real_map = {str(k): str(v)
                    for k, v in real.groupby("id")["COUNTRY"].first().items()}

        encoded_country = {}
        real_ids        = {}

        # Try saved encoder first
        enc_path = TFT_DIR / "id_encoder.pkl"
        if enc_path.exists():
            import pickle
            with open(enc_path, "rb") as f:
                enc = pickle.load(f)
            classes = None
            for attr in ["classes_", "categories_"]:
                if hasattr(enc, attr) and getattr(enc, attr) is not None:
                    classes = list(getattr(enc, attr))
                    break
            if classes:
                for i, cls in enumerate(classes):
                    cls_str = str(cls)
                    rid     = cls_str.split("_v")[0]
                    country = real_map.get(rid, "Unknown")
                    encoded_country[f"#{i}"]      = country
                    encoded_country[f"plant_{i}"] = country
                    real_ids[f"#{i}"]             = cls_str
                    real_ids[f"plant_{i}"]        = cls_str
                print(f"  Encoder: {len(classes)} classes loaded from pkl")
            else:
                raise ValueError("encoder has no classes attribute")
        else:
            # Fallback: sort all IDs lexicographically
            all_ids = sorted(raw["id"].astype(str).unique())
            for i, aid in enumerate(all_ids):
                rid     = aid.split("_v")[0]
                country = real_map.get(rid, "Unknown")
                encoded_country[f"#{i}"]      = country
                encoded_country[f"plant_{i}"] = country
                real_ids[f"#{i}"]             = aid
                real_ids[f"plant_{i}"]        = aid
            print(f"  Encoder fallback: {len(all_ids)} sorted IDs")

        combined = {**real_map, **encoded_country}
        return combined, real_ids

    except Exception as e:
        print(f"  WARNING: metadata load failed — {e}")
        return {}, {}


def compute_bid_prices(q, plant_ids, plant_country, real_ids, risk_params):
    rows = []
    for i, pid in enumerate(plant_ids):
        # Decode encoded ID (#N or plant_N) to real plant ID first
        real_pid = real_ids.get(str(pid), str(pid))
        # Skip augmented copies — only keep real plants
        if "_v" in str(real_pid):
            continue
        pid     = real_pid
        p10 = float(q[i, :, 0].mean())
        p50 = float(q[i, :, 1].mean())
        p90 = float(q[i, :, 2].mean())
        country = str(plant_country.get(str(pid), "Unknown"))
        cp      = get_country_params(country, risk_params)
        target_margin   = cp["target_margin"]
        risk_buffer_max = cp["risk_buffer_max"]
        threshold = cp["spike_threshold"] if cp["spike_threshold"] else p50 * 1.08
        interval   = max(p90 - p10, 0.01)
        spike_prob = float(np.clip((p90 - threshold) / interval, 0, 1))
        risk_buffer = risk_buffer_max * spike_prob
        bid_price   = p50 * (1 + target_margin) + risk_buffer
        rows.append({
            "plant_id":          pid,
            "country":           country,
            "p10":               round(p10, 2),
            "p50":               round(p50, 2),
            "p90":               round(p90, 2),
            "threshold":         round(threshold, 2),
            "target_margin_pct": round(target_margin * 100, 1),
            "risk_buffer_max":   round(risk_buffer_max, 2),
            "spike_prob":        round(spike_prob, 3),
            "risk_buffer":       round(risk_buffer, 2),
            "bid_price":         round(bid_price, 2),
        })
    return pd.DataFrame(rows)


def write_report(df):
    lines = [
        "TFT-ANCHORED BID PRICING REPORT",
        "=" * 60,
        "",
        "Formula:",
        "  bid_price = p50 x (1 + target_margin) + risk_buffer_max x spike_prob",
        "",
        "  spike_prob = clip((p90 - threshold) / (p90 - p10), 0, 1)",
        "",
        "  spike_prob is a heuristic normalised distance measure.",
        "  It quantifies how far p90 exceeds the breakeven threshold",
        "  relative to the width of the forecast interval (p90 - p10).",
        "",
        "=" * 60,
        "",
    ]
    for _, row in df.iterrows():
        margin_val  = row['p50'] * (1 + row['target_margin_pct']/100)
        buffer_val  = row['risk_buffer']
        lines += [
            f"Plant {row['plant_id']}  [{row['country']}]",
            f"  Forecast   : p10 = {row['p10']:.1f}  "
            f"p50 = {row['p50']:.1f}  p90 = {row['p90']:.1f}  EUR/T",
            f"  Threshold  : {row['threshold']:.1f} EUR/T  (country breakeven)",
            f"  Spike prob : ({row['p90']:.1f} - {row['threshold']:.1f}) / "
            f"({row['p90']:.1f} - {row['p10']:.1f}) = {row['spike_prob']:.2f}",
            f"  Bid price  : {row['p50']:.1f} x (1 + {row['target_margin_pct']/100:.3f}) "
            f"+ {row['risk_buffer_max']:.1f} x {row['spike_prob']:.2f} "
            f"= {row['bid_price']:.1f} EUR/T",
            "",
        ]
    lines += [
        "=" * 60,
        f"Plants : {len(df)}",
        f"Mean bid price : {df['bid_price'].mean():.1f} EUR/T",
        f"Mean p50       : {df['p50'].mean():.1f} EUR/T",
        f"Mean spike prob: {df['spike_prob'].mean():.2f}",
    ]
    with open(OUT_DIR / "bid_prices.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"\n  {'Plant':<12} {'Country':<8} {'p50':>6} {'p90':>6} "
          f"{'Spike':>7} {'Bid':>8}")
    print(f"  {'─'*50}")
    for _, row in df.iterrows():
        print(f"  {str(row['plant_id']):<12} {row['country']:<8} "
              f"{row['p50']:>6.1f} {row['p90']:>6.1f} "
              f"{row['spike_prob']:>6.2f}  {row['bid_price']:>7.1f}")
    print(f"  {'─'*50}")
    print(f"  Mean bid price: {df['bid_price'].mean():.1f} EUR/T")
    print(f"\n  Saved: bid_prices.txt")


def run():
    risk_params   = load_risk_params()
    q, y_true, plant_ids, training = load_tft_predictions()
    plant_country, real_ids = load_plant_metadata()
    df = compute_bid_prices(q, plant_ids, plant_country, real_ids, risk_params)
    df.to_csv(OUT_DIR / "bid_prices.csv", index=False)
    print(f"  Saved: bid_prices.csv ({len(df)} plants)")
    write_report(df)
    print(f"\n{'='*60}")
    print(f"  DONE — {OUT_DIR}/")
    print(f"{'='*60}\n")
    return df


if __name__ == "__main__":
    run()
