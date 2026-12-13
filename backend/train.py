"""Download the SPH planetary collision dataset and train Orbital Impact ML models."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.metrics import accuracy_score, classification_report, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier, XGBRegressor

DATASET_URL = (
    "https://raw.githubusercontent.com/JingyaoDOU/PlanetCollisionDataset/"
    "main/dataset/datasetL.csv"
)
DATASET_FALLBACK_URL = (
    "https://raw.githubusercontent.com/JingyaoDOU/PlanetCollisionDataset/"
    "master/dataset/datasetL.csv"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATASET_PATH = DATA_DIR / "datasetL.csv"
MODELS_DIR = BASE_DIR / "models"

REQUIRED_COLUMNS = [
    "M_tar",
    "gamma",
    "b",
    "v_mutual",
    "targ_ratio_lr",
    "imp_ratio_slr",
]
FEATURE_COLUMNS = ["M_tar", "gamma", "b", "v_mutual"]
TARGET_COLUMNS = [
    "largest_remnant_mass",
    "second_remnant_mass",
    "debris_mass_fraction",
]
RANDOM_STATE = 42


def download_dataset(url: str = DATASET_URL, dest: Path = DATASET_PATH) -> Path:
    """Download the SPH collision dataset if it does not already exist locally."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"Dataset already present at {dest} ({dest.stat().st_size:,} bytes).")
        return dest

    candidate_urls = [url] if url != DATASET_URL else [url, DATASET_FALLBACK_URL]
    last_error: Exception | None = None
    for candidate in candidate_urls:
        print(f"Downloading SPH dataset from {candidate} -> {dest} ...")
        try:
            response = requests.get(candidate, timeout=60)
            response.raise_for_status()
            dest.write_bytes(response.content)
            print(f"Downloaded {dest.stat().st_size:,} bytes.")
            return dest
        except requests.HTTPError as exc:
            last_error = exc
            if exc.response is not None and exc.response.status_code == 404:
                print(f"404 at {candidate}; trying fallback branch...")
                continue
            raise

    assert last_error is not None
    raise last_error


def classify_collision_regime(row: pd.Series) -> str:
    """Derive collision regime class from post-impact remnant ratios."""
    targ_lr = float(row["targ_ratio_lr"])
    imp_slr = float(row["imp_ratio_slr"])
    gamma = float(row["gamma"])

    if targ_lr > 1.0 + 0.5 * gamma and imp_slr < 0.1:
        return "Perfect Merger"
    if imp_slr >= 0.5 and targ_lr >= 0.8:
        return "Hit-and-Run"
    if targ_lr < 0.5:
        return "Catastrophic Disruption"
    return "Partial Accretion"


def load_and_prepare_data(dataset_path: Path = DATASET_PATH) -> pd.DataFrame:
    """Load datasetL.csv, validate schema, clean nulls, and compute targets."""
    raw_df = pd.read_csv(dataset_path)
    print(f"Raw dataset shape: {raw_df.shape}")
    print("Dataset columns & dtypes:")
    for col in raw_df.columns:
        print(f"  - {col}: {raw_df[col].dtype}")

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in raw_df.columns]
    if missing_cols:
        raise ValueError(f"Dataset missing required columns: {missing_cols}")

    df = raw_df.dropna(subset=REQUIRED_COLUMNS).copy()
    for col in REQUIRED_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=REQUIRED_COLUMNS).reset_index(drop=True)

    print(f"Cleaned dataset rows (after dropping NaNs in required columns): {len(df):,}")
    print("\nRequired schema summary:")
    print(df[REQUIRED_COLUMNS].describe().round(4).to_string())

    df["collision_regime"] = df.apply(classify_collision_regime, axis=1)

    m_tar = df["M_tar"].to_numpy(dtype=np.float64)
    gamma = df["gamma"].to_numpy(dtype=np.float64)
    targ_lr = df["targ_ratio_lr"].to_numpy(dtype=np.float64)
    imp_slr = df["imp_ratio_slr"].to_numpy(dtype=np.float64)

    largest_remnant_mass = targ_lr * m_tar
    second_remnant_mass = imp_slr * (gamma * m_tar)
    total_mass = m_tar * (1.0 + gamma)
    debris_mass_fraction = np.clip(
        1.0 - ((largest_remnant_mass + second_remnant_mass) / total_mass),
        0.0,
        1.0,
    )

    df["largest_remnant_mass"] = largest_remnant_mass
    df["second_remnant_mass"] = second_remnant_mass
    df["debris_mass_fraction"] = debris_mass_fraction

    print("\nCollision regime class distribution:")
    for label, count in df["collision_regime"].value_counts().items():
        pct = (count / len(df)) * 100.0
        print(f"  - {label}: {count:,} ({pct:.2f}%)")

    return df


def train_and_save_models(df: pd.DataFrame, models_dir: Path = MODELS_DIR) -> dict:
    """Train XGBClassifier and multi-output XGBRegressor on an 80/20 split and persist artifacts."""
    models_dir.mkdir(parents=True, exist_ok=True)

    X = df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_reg = df[TARGET_COLUMNS].to_numpy(dtype=np.float32)

    label_encoder = LabelEncoder()
    y_cls = label_encoder.fit_transform(df["collision_regime"])

    X_train, X_test, y_cls_train, y_cls_test, y_reg_train, y_reg_test = train_test_split(
        X,
        y_cls,
        y_reg,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_cls,
    )

    classifier = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.06,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="multi:softprob",
        eval_metric="mlogloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    classifier.fit(X_train, y_cls_train)

    y_cls_pred = classifier.predict(X_test)
    val_accuracy = float(accuracy_score(y_cls_test, y_cls_pred))

    regressor = XGBRegressor(
        n_estimators=350,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        tree_method="hist",
        multi_strategy="one_output_per_tree",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    regressor.fit(X_train, y_reg_train)

    y_reg_pred = regressor.predict(X_test)
    per_target_r2 = {
        name: float(r2_score(y_reg_test[:, idx], y_reg_pred[:, idx]))
        for idx, name in enumerate(TARGET_COLUMNS)
    }
    overall_r2 = float(r2_score(y_reg_test, y_reg_pred, multioutput="uniform_average"))

    classifier_path = models_dir / "regime_classifier.joblib"
    regressor_path = models_dir / "remnant_regressor.joblib"
    encoder_path = models_dir / "label_encoder.joblib"
    metrics_path = models_dir / "metrics.json"

    joblib.dump(classifier, classifier_path)
    joblib.dump(regressor, regressor_path)
    joblib.dump(label_encoder, encoder_path)

    metrics = {
        "dataset_row_count": int(len(df)),
        "train_row_count": int(len(X_train)),
        "validation_row_count": int(len(X_test)),
        "features": FEATURE_COLUMNS,
        "regression_targets": TARGET_COLUMNS,
        "regime_classes": list(label_encoder.classes_),
        "validation_accuracy": round(val_accuracy, 6),
        "r2_scores": {
            "overall_mean": round(overall_r2, 6),
            **{k: round(v, 6) for k, v in per_target_r2.items()},
        },
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    print("\nValidation classification report:")
    print(
        classification_report(
            y_cls_test,
            y_cls_pred,
            target_names=label_encoder.classes_,
            digits=4,
        )
    )
    print(f"Validation Accuracy: {val_accuracy:.4f}")
    print(f"Overall Mean R2:     {overall_r2:.4f}")
    for name, score in per_target_r2.items():
        print(f"  R2 ({name}): {score:.4f}")
    print(f"\nSaved artifacts to {models_dir}")
    return metrics


def main() -> None:
    dataset_path = download_dataset()
    df = load_and_prepare_data(dataset_path)
    train_and_save_models(df)


if __name__ == "__main__":
    main()
