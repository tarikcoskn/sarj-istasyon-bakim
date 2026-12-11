"""
Şarj İstasyonu Arıza ve Bakım İhtiyacı Tahmin Paneli
Adım 3: Model Eğitimi ve Değerlendirme (Random Forest + Isolation Forest)
"""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


FEATURE_COLS = [
    "charger_type",
    "location_zone",
    "connector_temp_c",
    "session_interruption_rate",
    "grid_voltage_fluctuation_pct",
    "daily_usage_count",
    "operating_hours",
]

CATEGORICAL_COLS = ["charger_type", "location_zone"]
NUMERIC_COLS = [
    "connector_temp_c",
    "session_interruption_rate",
    "grid_voltage_fluctuation_pct",
    "daily_usage_count",
    "operating_hours",
]


def train_and_evaluate(
    data_path: str | Path = "data/raw/ev_charging_stations_data.csv",
    model_dir: str | Path = "models",
    report_dir: str | Path = "reports",
) -> None:
    df = pd.read_csv(data_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["timestamp", "station_id"]).reset_index(drop=True)

    # Zamana dayalı bölme: İlk %80 gün eğitim, son %20 gün test
    unique_dates = np.sort(df["timestamp"].unique())
    split_idx = int(len(unique_dates) * 0.80)
    cutoff_date = unique_dates[split_idx]

    train_df = df[df["timestamp"] < cutoff_date].copy()
    test_df = df[df["timestamp"] >= cutoff_date].copy()

    X_train = train_df[FEATURE_COLS]
    y_train = train_df["fault_type"]
    X_test = test_df[FEATURE_COLS]
    y_test = test_df["fault_type"]

    # Ön işleme hattı (kategorik değişkenler için OneHotEncoder)
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
            ("num", StandardScaler(), NUMERIC_COLS),
        ]
    )

    # 1. Model: Çok Sınıflı Arıza Tahmini (Random Forest)
    rf_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=12,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    rf_pipeline.fit(X_train, y_train)
    y_pred = rf_pipeline.predict(X_test)
    y_proba = rf_pipeline.predict_proba(X_test)

    print("=" * 60)
    print(f"Eğitim Satırı: {len(train_df)} | Test Satırı: {len(test_df)}")
    print(f"Kesme Tarihi: {pd.Timestamp(cutoff_date).strftime('%Y-%m-%d')}")
    print("=" * 60)
    print("\n[1] RANDOM FOREST SINIFLANDIRMA RAPORU:")
    print(classification_report(y_test, y_pred, digits=4))

    labels = list(rf_pipeline.classes_)
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=[f"Gercek_{l}" for l in labels], columns=[f"Tahmin_{l}" for l in labels])
    print("Confusion Matrix:")
    print(cm_df)

    # Özellik önem düzeyleri (Feature Importance)
    ohe_features = list(
        rf_pipeline.named_steps["preprocessor"]
        .named_transformers_["cat"]
        .get_feature_names_out(CATEGORICAL_COLS)
    )
    all_feature_names = ohe_features + NUMERIC_COLS
    importances = rf_pipeline.named_steps["classifier"].feature_importances_
    feat_imp = (
        pd.DataFrame({"ozellik": all_feature_names, "onem": importances})
        .sort_values("onem", ascending=False)
        .reset_index(drop=True)
    )
    print("\nÖzellik Önem Sıralaması:")
    print(feat_imp.to_string(index=False))

    # 2. Model: Anomali Tespiti (Isolation Forest - Sayısal sensörler üzerinden)
    iso_pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "iso",
                IsolationForest(
                    n_estimators=200,
                    contamination=0.15,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    iso_pipeline.fit(train_df[NUMERIC_COLS])
    iso_raw_pred = iso_pipeline.predict(test_df[NUMERIC_COLS])  # -1: anomali, 1: normal
    iso_binary_pred = (iso_raw_pred == -1).astype(int)
    y_test_binary = test_df["fault_occurred"].values

    iso_prec = precision_score(y_test_binary, iso_binary_pred)
    iso_rec = recall_score(y_test_binary, iso_binary_pred)
    iso_f1 = f1_score(y_test_binary, iso_binary_pred)

    print("\n" + "=" * 60)
    print("[2] ISOLATION FOREST ANOMALİ TESPİTİ (İkili: Normal vs Arıza):")
    print(f"Precision: {iso_prec:.4f} | Recall: {iso_rec:.4f} | F1-Score: {iso_f1:.4f}")
    print("=" * 60)

    # Modelleri ve metrikleri kaydet
    model_path = Path(model_dir)
    model_path.mkdir(parents=True, exist_ok=True)
    joblib.dump(rf_pipeline, model_path / "rf_fault_model.joblib")
    joblib.dump(iso_pipeline, model_path / "iso_anomaly_model.joblib")

    report_path = Path(report_dir)
    report_path.mkdir(parents=True, exist_ok=True)
    metrics_summary = {
        "train_samples": int(len(train_df)),
        "test_samples": int(len(test_df)),
        "classes": labels,
        "rf_report": classification_report(y_test, y_pred, output_dict=True),
        "confusion_matrix": cm.tolist(),
        "feature_importance": feat_imp.to_dict(orient="records"),
        "isolation_forest": {
            "precision": round(float(iso_prec), 4),
            "recall": round(float(iso_rec), 4),
            "f1_score": round(float(iso_f1), 4),
        },
    }
    with open(report_path / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, ensure_ascii=False, indent=2)

    print(f"\nModeller kaydedildi: {model_path.resolve()}")
    print(f"Metrik özeti kaydedildi: {(report_path / 'metrics.json').resolve()}")


if __name__ == "__main__":
    train_and_evaluate()