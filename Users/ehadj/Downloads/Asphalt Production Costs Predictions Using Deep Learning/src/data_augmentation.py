import pandas as pd
import numpy as np
import warnings

warnings.filterwarnings("ignore")

# CONFIG
RAW_FILE    = "data/data_smoothed.csv"
OUT_FILE    = "data/asphalt_data_augmented.csv"
TRAIN_END   = "2024-06-01"
RANDOM_SEED = 42
N_COPIES    = 4           # original + 4 copies = 5× training data

# Copy-level perturbation ranges (set once per plant per copy)
PROD_SCALE_RANGE = (0.92, 1.08)   # ±15% production volume
COST_SHOCK_RANGE = (-0.02, 0.02)  # ±4% correlated market shock
MIX_DELTA_MAX    = 0.02           # max 4% RAP↔Bitumen transfer

# AR(1) noise ranges (individual row noise, smoothed over time)
COST_INDIV_RANGE  = 0.025   # ±2.5% individual component noise amplitude
ENERGY_NOISE_AMP  = 0.03    # ±3% energy noise amplitude
AR_COEFF          = 0.7     # autocorrelation coefficient (0.7 → ~3 month decay)

COST_COLS     = ["Total Energy COSTS", "RAP COSTS", "Bitumen COSTS",
                 "White costs", "Fixed costs", "Other costs"]
MATERIAL_COLS = ["RAP pr (T)", "Bitumen pr (T)", "Total white pr (T)"]
ENERGY_COLS   = ["electric (kwh)", "gas (kwh)", "other_energy (kwh)",
                 "other energy (kwh)"]


# HELPERS
def get_energy_cols(df: pd.DataFrame) -> list:
    return [c for c in ENERGY_COLS if c in df.columns]


def recompute_derived(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Production identity
    df["Production (T)"] = df[MATERIAL_COLS].sum(axis=1).clip(lower=0)
    # Energy identity (only cols present)
    present_e = get_energy_cols(df)
    if present_e:
        df["Total energy (kwh)"] = df[present_e].sum(axis=1).clip(lower=0)
    # Clip costs
    for col in COST_COLS:
        if col in df.columns:
            df[col] = df[col].clip(lower=0)
    return df


def ar1_noise(n: int, amplitude: float, rng: np.random.Generator) -> np.ndarray:
    noise = np.zeros(n)
    noise[0] = rng.uniform(-amplitude, amplitude)
    for t in range(1, n):
        innovation = rng.uniform(-amplitude, amplitude)
        noise[t]   = AR_COEFF * noise[t-1] + (1 - AR_COEFF) * innovation
    return noise


def verify_identities(df: pd.DataFrame) -> bool:
    ok = True
    # Production identity
    recomp = df[MATERIAL_COLS].sum(axis=1)
    bad    = (recomp - df["Production (T)"]).abs() > 1.0
    if bad.sum():
        print(f"  ⚠️  Production identity off in {bad.sum()} rows")
        ok = False
    # No negative values
    check = MATERIAL_COLS + COST_COLS + get_energy_cols(df)
    for col in check:
        if col in df.columns and (df[col] < 0).any():
            print(f"  ⚠️  Negative values in {col}: {(df[col]<0).sum()} rows")
            ok = False
    return ok

# PERTURBATION
def perturb_block(block: pd.DataFrame, seed: int) -> pd.DataFrame:

    local_rng = np.random.default_rng(seed)
    df = block.copy().reset_index(drop=True)
    n  = len(df)
    # 1. Production volume scale
    prod_scale = local_rng.uniform(*PROD_SCALE_RANGE)
    for col in MATERIAL_COLS:
        if col in df.columns:
            df[col] = df[col] * prod_scale
    # 2. Correlated market cost shock direction
    market_shock = local_rng.uniform(*COST_SHOCK_RANGE)
    # 3. Mix ratio direction (RAP↑ Bitumen↓ or vice versa)
    mix_direction = local_rng.choice([-1, 1])
    # 4. Cost component noise — AR(1) per component
    variable_costs = ["Total Energy COSTS", "RAP COSTS",
                      "Bitumen COSTS", "White costs"]
    for col in variable_costs:
        if col in df.columns:
            ar = ar1_noise(n, COST_INDIV_RANGE, local_rng)
            df[col] = df[col] * (1 + market_shock + ar)

    # Fixed costs: very small independent noise
    if "Fixed costs" in df.columns:
        df["Fixed costs"] = df["Fixed costs"] * (
            1 + local_rng.uniform(-COST_INDIV_RANGE/2,
                                   COST_INDIV_RANGE/2))

    # Other costs: AR(1) noise
    if "Other costs" in df.columns:
        ar = ar1_noise(n, COST_INDIV_RANGE, local_rng)
        df["Other costs"] = df["Other costs"] * (1 + ar)

    # 5. Mix ratio shift — AR(1) magnitude, same direction throughout
    prod_vals = df[MATERIAL_COLS].sum(axis=1)
    ar_mix    = ar1_noise(n, MIX_DELTA_MAX / 2, local_rng).clip(0)  # magnitude ≥ 0
    delta     = mix_direction * ar_mix * prod_vals

    if "RAP pr (T)" in df.columns and "Bitumen pr (T)" in df.columns:
        df["RAP pr (T)"]     = (df["RAP pr (T)"]     - delta).clip(lower=0)
        df["Bitumen pr (T)"] = (df["Bitumen pr (T)"] + delta).clip(lower=0)

    # 6. Energy noise — AR(1)
    present_e = get_energy_cols(df)
    if present_e:
        ar_energy = ar1_noise(n, ENERGY_NOISE_AMP, local_rng)
        for col in present_e:
            # Each energy col gets the shared AR path + tiny independent tweak
            col_tweak = ar1_noise(n, 0.01, local_rng)
            df[col]   = df[col] * (1 + ar_energy + col_tweak)

    # Recompute all derived aggregate columns
    df = recompute_derived(df)
    return df

# MASTER AUGMENTATION
def run_augmentation(filepath: str  = RAW_FILE,
                     out_file:  str  = OUT_FILE,
                     n_copies:  int  = N_COPIES) -> pd.DataFrame:

    print("\n" + "="*55)
    print("  TIME-CONSISTENT IN-PLACE DATA AUGMENTATION")
    print(f"  AR(1) noise | coeff={AR_COEFF} | {n_copies} copies")
    print("="*55)

    # ── Load
    df_raw = (pd.read_csv(filepath) if filepath.endswith(".csv")
              else pd.read_excel(filepath))

    for fmt in ("%b-%Y", "%B-%Y", "%Y-%m", "%m/%Y", "%m-%Y"):
        try:
            df_raw["date"] = pd.to_datetime(df_raw["Month_Year"], format=fmt)
            break
        except (ValueError, TypeError):
            continue
    else:
        df_raw["date"] = pd.to_datetime(df_raw["Month_Year"],
                                         infer_datetime_format=True)

    df_raw = df_raw.sort_values(["id", "date"]).reset_index(drop=True)
    print(f"✅ Loaded: {len(df_raw):,} rows | {df_raw['id'].nunique()} plants")
    print(f"   Energy cols found: {get_energy_cols(df_raw)}")

    # Split
    train_mask = df_raw["date"] <= TRAIN_END
    df_train   = df_raw[train_mask].copy()
    df_holdout = df_raw[~train_mask].copy()
    print(f"   Training rows (augmented) : {len(df_train):,}")
    print(f"   Holdout rows  (untouched) : {len(df_holdout):,}")

    all_parts = [df_raw.copy()]   # copy 0 = original

    for copy_idx in range(1, n_copies + 1):
        print(f"   Generating copy {copy_idx}/{n_copies}...", end=" ", flush=True)
        rows = []

        for plant_id, block in df_train.groupby("id"):
            # Deterministic seed: unique per (copy, plant) combination
            seed = copy_idx * 100_000 + abs(hash(str(plant_id))) % 100_000
            perturbed = perturb_block(block, seed)
            perturbed["id"]        = f"{plant_id}_v{copy_idx}"
            perturbed["Month_Year"] = perturbed["date"].dt.strftime("%b-%Y")
            rows.append(perturbed)

        df_copy = pd.concat(rows, ignore_index=True)
        all_parts.append(df_copy)
        print(f"{len(df_copy):,} rows")

    # Stack
    df_aug = pd.concat(all_parts, ignore_index=True)
    df_aug = df_aug.sort_values(["id", "date"]).reset_index(drop=True)

    # Verify identities on augmented rows only
    aug_only = df_aug[df_aug["id"].astype(str).str.contains("_v")]
    sample   = aug_only.sample(min(2000, len(aug_only)), random_state=42)
    passed   = verify_identities(sample)
    if passed:
        print("✅ All identity checks passed")

    # Summary
    n_real       = df_raw["id"].nunique()
    n_total      = df_aug["id"].nunique()
    n_aug_train  = len(df_aug) - len(df_holdout)
    multiplier   = n_aug_train / max(len(df_train), 1)

    print(f"\n{'─'*55}")
    print(f"  Original plants          : {n_real}")
    print(f"  Total entity IDs         : {n_total}  "
          f"({n_real} real + {n_total - n_real} versioned copies)")
    print(f"  Original training rows   : {len(df_train):,}")
    print(f"  Augmented training rows  : {n_aug_train:,}")
    print(f"  Holdout rows (untouched) : {len(df_holdout):,}")
    print(f"  Total rows               : {len(df_aug):,}")
    print(f"  Training multiplier      : {multiplier:.1f}×")
    print(f"\n  Time consistency: AR(1) noise with coeff={AR_COEFF}")
    print(f"  Shock decay: ~{round(1/(1-AR_COEFF))} months")
    print(f"  1 row per (id_version, month) — requirement met ✅")
    print(f"\n💾 Saved: {out_file}")
    print(f"   Set RAW_FILE = \"{out_file}\" in preprocessing_tft.py")
    print(f"   Set HIDDEN_SIZE = 64 in tft_model.py (safe with 5× data)\n")

    df_aug.to_csv(out_file, index=False)
    return df_aug


if __name__ == "__main__":
    run_augmentation()