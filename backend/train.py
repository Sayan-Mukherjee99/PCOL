"""Download the SPH planetary collision datasets and train Orbital Impact ML models."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import joblib
import shap
import numpy as np
import pandas as pd
import requests
from sklearn.metrics import accuracy_score, classification_report, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier, XGBRegressor

DATASET_FILENAMES = ("datasetL.csv", "datasetC.csv", "datasetS.csv")
DATASET_BRANCHES = ("master", "main")
DATASET_BASE_URL = "https://raw.githubusercontent.com/JingyaoDOU/PlanetCollisionDataset"

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATASET_PATH = DATA_DIR / "datasetL.csv"
MODELS_DIR = BASE_DIR / "models"

DEFAULT_CORE_FRACTION = 0.3
DEFAULT_SPIN_RATE = 0.0
DEFAULT_ALIGNMENT_COS = 1.0

REQUIRED_COLUMNS = [
    "M_tar",
    "gamma",
    "b",
    "v_mutual",
    "targ_ratio_lr",
    "imp_ratio_slr",
]
FEATURE_COLUMNS = [
    "M_tar",
    "gamma",
    "b",
    "v_mutual",
    "target_core_fraction",
    "projectile_core_fraction",
    "target_spin_crit",
    "spin_orbit_alignment",
]
TARGET_COLUMNS = [
    "largest_remnant_mass",
    "second_remnant_mass",
    "debris_mass_fraction",
    "post_impact_core_fraction",
]
RANDOM_STATE = 42


def _candidate_urls_for_file(filename: str) -> list[str]:
    return [
        f"{DATASET_BASE_URL}/{branch}/dataset/{filename}"
        for branch in DATASET_BRANCHES
    ]


def download_dataset(url: str | None = None, dest: Path = DATASET_PATH) -> Path:
    """Download a single SPH collision dataset if it does not already exist locally."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"Dataset already present at {dest} ({dest.stat().st_size:,} bytes).")
        return dest

    candidate_urls = [url] if url else _candidate_urls_for_file(dest.name)
    last_error: Exception | None = None
    for candidate in candidate_urls:
        print(f"Downloading SPH dataset from {candidate} -> {dest} ...")
        try:
            response = requests.get(candidate, timeout=60)
            response.raise_for_status()
            dest.write_bytes(response.content)
            print(f"Downloaded {dest.stat().st_size:,} bytes.")
            return dest
        except requests.RequestException as exc:
            last_error = exc
            status_code = getattr(getattr(exc, "response", None), "status_code", None)
            if status_code == 404:
                print(f"404 at {candidate}; trying fallback branch...")
                continue
            print(f"Download failed at {candidate}: {exc}")

    assert last_error is not None
    raise last_error


def download_datasets(
    data_dir: Path = DATA_DIR,
    filenames: Sequence[str] = DATASET_FILENAMES,
) -> list[Path]:
    """Download or locate all SPH collision datasets, gracefully handling offline fallback."""
    data_dir.mkdir(parents=True, exist_ok=True)
    available_paths: list[Path] = []
    errors: list[str] = []

    for filename in filenames:
        dest = data_dir / filename
        if dest.exists() and dest.stat().st_size > 0:
            print(f"Dataset already present at {dest} ({dest.stat().st_size:,} bytes).")
            available_paths.append(dest)
            continue

        try:
            downloaded = download_dataset(dest=dest)
            available_paths.append(downloaded)
        except Exception as exc:
            errors.append(f"{filename}: {exc}")
            print(f"Warning: could not fetch {filename} ({exc}); skipping if other data exists.")

    if not available_paths:
        details = "; ".join(errors) if errors else "no CSV files found"
        raise RuntimeError(f"No SPH datasets available in {data_dir}: {details}")

    return available_paths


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


def _extract_numeric_with_default(
    df: pd.DataFrame,
    candidate_columns: Sequence[str],
    default_value: float,
) -> pd.Series:
    """Return numeric column from first matching candidate name, defaulting missing/NaN values."""
    for col in candidate_columns:
        if col in df.columns:
            series = pd.to_numeric(df[col], errors="coerce")
            return series.fillna(default_value).astype(np.float64)
    return pd.Series(default_value, index=df.index, dtype=np.float64)


def _prepare_single_dataframe(raw_df: pd.DataFrame, source_name: str) -> pd.DataFrame:
    df = raw_df.dropna(subset=REQUIRED_COLUMNS).copy()
    for col in REQUIRED_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=REQUIRED_COLUMNS).reset_index(drop=True)

    df["target_core_fraction"] = np.clip(
        _extract_numeric_with_default(df, ("target_core_fraction", "ztarg", "target_core_fraction", "projectile_core_fraction"), DEFAULT_CORE_FRACTION),
        0.05, 0.95,
    )
    df["projectile_core_fraction"] = np.clip(
        _extract_numeric_with_default(df, ("projectile_core_fraction", "zimp", "ztarg"), DEFAULT_CORE_FRACTION),
        0.05, 0.95,
    )
    df["target_spin_crit"] = np.clip(
        _extract_numeric_with_default(df, ("target_spin_crit", "spin_speed", "target_spin_crit"), DEFAULT_SPIN_RATE),
        -1.0, 1.0,
    )
    df["spin_orbit_alignment"] = np.clip(
        _extract_numeric_with_default(df, ("spin_orbit_alignment",), DEFAULT_ALIGNMENT_COS),
        -1.0, 1.0,
    )
    raw_z = pd.to_numeric(df["post_impact_core_fraction"], errors="coerce") if "post_impact_core_fraction" in df.columns else (
        pd.to_numeric(df["Z_lr"], errors="coerce") if "Z_lr" in df.columns else pd.Series(df["target_core_fraction"])
    )
    df["post_impact_core_fraction"] = np.clip(raw_z.fillna(df["target_core_fraction"]).to_numpy(dtype=np.float64), 0.0, 1.0)
    df["dataset_source"] = source_name
    return df


def load_and_prepare_data(
    dataset_paths: Path | Sequence[Path] | None = None,
) -> pd.DataFrame:
    """Load and merge SPH dataset CSVs, normalize columns, and compute ML targets."""
    if dataset_paths is None:
        paths = [
            DATA_DIR / name
            for name in DATASET_FILENAMES
            if (DATA_DIR / name).exists() and (DATA_DIR / name).stat().st_size > 0
        ]
        if not paths:
            raise FileNotFoundError(f"No dataset CSV files found in {DATA_DIR}")
    elif isinstance(dataset_paths, Path):
        paths = [dataset_paths]
    else:
        paths = list(dataset_paths)

    prepared_frames: list[pd.DataFrame] = []
    for path in paths:
        raw_df = pd.read_csv(path)
        print(f"Loaded {path.name}: raw shape {raw_df.shape}")
        prepared = _prepare_single_dataframe(raw_df, path.name)
        print(f"  Cleaned {path.name}: {len(prepared):,} rows")
        prepared_frames.append(prepared)

    df = pd.concat(prepared_frames, ignore_index=True)
    print(f"\nMerged dataset rows: {len(df):,} across {len(paths)} file(s)")
    print("\nFeature & target input summary:")
    summary_cols = REQUIRED_COLUMNS + ["target_core_fraction", "projectile_core_fraction", "target_spin_crit", "post_impact_core_fraction"]
    print(df[summary_cols].describe().round(4).to_string())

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

    # Train 10th and 90th percentile quantile regressors for 80% uncertainty bands
    def _fit_quantile(target_idx: int, alpha: float) -> XGBRegressor:
        model = XGBRegressor(
            n_estimators=220,
            max_depth=5,
            learning_rate=0.06,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="reg:quantileerror",
            quantile_alpha=alpha,
            tree_method="hist",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        model.fit(X_train, y_reg_train[:, target_idx])
        return model

    remnant_q10 = _fit_quantile(0, 0.10)
    remnant_q90 = _fit_quantile(0, 0.90)
    core_q10 = _fit_quantile(3, 0.10)
    core_q90 = _fit_quantile(3, 0.90)

    rem_low_pred = remnant_q10.predict(X_test)
    rem_high_pred = remnant_q90.predict(X_test)
    rem_coverage = float(
        np.mean((y_reg_test[:, 0] >= rem_low_pred) & (y_reg_test[:, 0] <= rem_high_pred))
    )
    core_low_pred = core_q10.predict(X_test)
    core_high_pred = core_q90.predict(X_test)
    core_coverage = float(
        np.mean((y_reg_test[:, 3] >= core_low_pred) & (y_reg_test[:, 3] <= core_high_pred))
    )

    classifier_path = models_dir / "regime_classifier.joblib"
    regressor_path = models_dir / "remnant_regressor.joblib"
    quantile_path = models_dir / "quantile_regressors.joblib"
    encoder_path = models_dir / "label_encoder.joblib"
    metrics_path = models_dir / "metrics.json"

    joblib.dump(classifier, classifier_path)
    joblib.dump(regressor, regressor_path)
    joblib.dump(
        {
            "remnant_low": remnant_q10,
            "remnant_high": remnant_q90,
            "core_low": core_q10,
            "core_high": core_q90,
        },
        quantile_path,
    )
    joblib.dump(label_encoder, encoder_path)
    joblib.dump(shap.TreeExplainer(classifier), models_dir / "explainer.joblib")

    dataset_files = (
        sorted(df["dataset_source"].astype(str).unique().tolist())
        if "dataset_source" in df.columns
        else list(DATASET_FILENAMES)
    )

    metrics = {
        "dataset_row_count": int(len(df)),
        "dataset_files": dataset_files,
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
        "quantile_80_coverage": {
            "largest_remnant_mass": round(rem_coverage, 4),
            "post_impact_core_fraction": round(core_coverage, 4),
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
    print(f"80% Quantile Coverage (Remnant): {rem_coverage:.3f}, (Core Z_lr): {core_coverage:.3f}")
    print(f"\nSaved artifacts to {models_dir}")
    return metrics


def main() -> None:
    dataset_paths = download_datasets()
    df = load_and_prepare_data(dataset_paths)
    train_and_save_models(df)


if __name__ == "__main__":
    main()
