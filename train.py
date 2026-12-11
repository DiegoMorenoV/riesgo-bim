"""Entrena el modelo de producción definido en analisis_riesgo_bim_ml.ipynb."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data.csv"
MODEL = ROOT / "model.joblib"
METRICS = ROOT / "metrics.json"
RANDOM_STATE = 42

NOTEBOOK_BENCHMARK = [
    {"Modelo": "LightGBM", "Accuracy": 0.9660, "Accuracy_std": 0.0128, "F1_Macro": 0.9620, "F1_Weighted": 0.9661, "ROC_AUC_OvR": 0.9949},
    {"Modelo": "XGBoost", "Accuracy": 0.9650, "Accuracy_std": 0.0122, "F1_Macro": 0.9618, "F1_Weighted": 0.9650, "ROC_AUC_OvR": 0.9958},
    {"Modelo": "HistGradientBoosting", "Accuracy": 0.9640, "Accuracy_std": 0.0116, "F1_Macro": 0.9595, "F1_Weighted": 0.9641, "ROC_AUC_OvR": 0.9963},
    {"Modelo": "LogisticRegression", "Accuracy": 0.9600, "Accuracy_std": 0.0105, "F1_Macro": 0.9513, "F1_Weighted": 0.9601, "ROC_AUC_OvR": 0.9962},
    {"Modelo": "RandomForest", "Accuracy": 0.9490, "Accuracy_std": 0.0136, "F1_Macro": 0.9424, "F1_Weighted": 0.9491, "ROC_AUC_OvR": 0.9918},
    {"Modelo": "GradientBoosting", "Accuracy": 0.9500, "Accuracy_std": 0.0100, "F1_Macro": 0.9420, "F1_Weighted": 0.9500, "ROC_AUC_OvR": 0.9924},
    {"Modelo": "MLPClassifier", "Accuracy": 0.9150, "Accuracy_std": 0.0118, "F1_Macro": 0.8974, "F1_Weighted": 0.9151, "ROC_AUC_OvR": 0.9856},
]
WITHOUT_SAFETY_SCORE = [
    {"Modelo": "LogisticRegression", "Accuracy": 0.3690, "F1_Macro": 0.3469, "ROC_AUC_OvR": 0.5754},
    {"Modelo": "XGBoost", "Accuracy": 0.4630, "F1_Macro": 0.3365, "ROC_AUC_OvR": 0.5775},
    {"Modelo": "HistGradientBoosting", "Accuracy": 0.4520, "F1_Macro": 0.3326, "ROC_AUC_OvR": 0.5580},
    {"Modelo": "RandomForest", "Accuracy": 0.4920, "F1_Macro": 0.3001, "ROC_AUC_OvR": 0.5719},
]


def parse_currency(series: pd.Series) -> pd.Series:
    value = series.astype(str).str.strip()
    negative = value.str.startswith("(") & value.str.endswith(")")
    value = value.str.replace(r"[$,()]", "", regex=True)
    return pd.to_numeric(value, errors="raise") * np.where(negative, -1, 1)


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA)
    for column in ["Planned_Cost", "Actual_Cost", "Cost_Overrun"]:
        df[column] = parse_currency(df[column])
    return df


def main() -> None:
    df = load_data()
    features = [c for c in df.columns if c not in ("Project_ID", "Risk_Level")]
    X = df[features]
    encoder = LabelEncoder()
    y = encoder.fit_transform(df["Risk_Level"])
    categorical = X.select_dtypes(include="object").columns.tolist()
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ])
    pipeline = Pipeline([
        ("prep", preprocessor),
        ("clf", LGBMClassifier(n_estimators=200, learning_rate=0.05, random_state=RANDOM_STATE, verbose=-1, n_jobs=-1)),
    ])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_validate(pipeline, X, y, cv=cv, scoring={"accuracy": "accuracy", "f1_macro": "f1_macro", "f1_weighted": "f1_weighted", "roc_auc_ovr": "roc_auc_ovr"}, n_jobs=1)
    oof = cross_val_predict(pipeline, X, y, cv=cv, n_jobs=1)
    pipeline.fit(X, y)
    importance = pipeline.named_steps["clf"].feature_importances_
    transformed = pipeline.named_steps["prep"].get_feature_names_out().tolist()
    safety_summary = df.groupby("Risk_Level")[["Safety_Risk_Score", "Anomaly_Detected"]].agg(["min", "mean", "max"]).round(3)
    safety_summary.columns = [f"{variable} · {stat}" for variable, stat in safety_summary.columns]
    eda = {
        "rows": int(len(df)), "columns": int(len(df.columns)), "missing": int(df.isna().sum().sum()), "duplicates": int(df.duplicated().sum()),
        "risk_distribution": df["Risk_Level"].value_counts().to_dict(),
        "cost_identity_max_abs_error": float((df["Actual_Cost"] - df["Planned_Cost"] - df["Cost_Overrun"]).abs().max()),
        "schedule_identity_max_abs_error": float((df["Actual_Duration"] - df["Planned_Duration"] - df["Schedule_Deviation"]).abs().max()),
        "safety_summary": json.loads(safety_summary.to_json(orient="index")),
    }
    payload = {
        "model": "LightGBMClassifier", "selection": "Mayor F1 macro en validación cruzada estratificada de 5 particiones",
        "features": features, "numeric": numeric, "categorical": categorical, "classes": encoder.classes_.tolist(), "eda": eda,
        "reproduced_cv": {key: float(value.mean()) for key, value in scores.items() if key.startswith("test_")},
        "oof_report": classification_report(y, oof, target_names=encoder.classes_, output_dict=True, zero_division=0),
        "oof_confusion": confusion_matrix(y, oof).tolist(), "notebook_benchmark": NOTEBOOK_BENCHMARK,
        "without_safety_score": WITHOUT_SAFETY_SCORE,
        "feature_importance": [{"feature": name.replace("num__", "").replace("cat__", ""), "importance": int(value)} for name, value in sorted(zip(transformed, importance), key=lambda item: item[1], reverse=True)],
    }
    joblib.dump(pipeline, MODEL)
    METRICS.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"model": payload["model"], "reproduced_cv": payload["reproduced_cv"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
