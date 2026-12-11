"""Exporta una representación JSON del pipeline LightGBM para GitHub Pages."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs"


def leaf_value(node: dict, vector: list[float]) -> float:
    while "leaf_value" not in node:
        value = vector[node["split_feature"]]
        node = node["left_child"] if value <= float(node["threshold"]) else node["right_child"]
    return float(node["leaf_value"])


def main() -> None:
    DOCS.mkdir(exist_ok=True)
    model = joblib.load(ROOT / "model.joblib")
    meta = json.loads((ROOT / "metrics.json").read_text(encoding="utf-8"))
    data = pd.read_csv(ROOT / "data.csv")
    for col in ["Planned_Cost", "Actual_Cost", "Cost_Overrun"]:
        raw = data[col].astype(str).str.strip()
        data[col] = pd.to_numeric(raw.str.replace(r"[$,()]", "", regex=True)) * np.where(raw.str.startswith("("), -1, 1)
    prep, clf = model.named_steps["prep"], model.named_steps["clf"]
    scale = prep.named_transformers_["num"]
    categories = {column: values.tolist() for column, values in zip(meta["categorical"], prep.named_transformers_["cat"].categories_)}
    dump = clf.booster_.dump_model()
    artifact = {
        "meta": meta,
        "numeric": meta["numeric"], "categorical": meta["categorical"], "categories": categories,
        "means": scale.mean_.tolist(), "scales": scale.scale_.tolist(),
        "statistics": {column: {"min": float(data[column].min()), "median": float(data[column].median()), "max": float(data[column].max())} for column in meta["numeric"]},
        "categorical_distribution": {column: pd.crosstab(data[column], data["Risk_Level"]).to_dict(orient="index") for column in meta["categorical"]},
        "correlation": data[meta["numeric"]].corr().round(3).to_dict(),
        "trees": [item["tree_structure"] for item in dump["tree_info"]],
        "num_class": int(dump["num_class"]), "num_tree_per_iteration": int(dump["num_tree_per_iteration"]),
    }
    first = data.iloc[[0]][meta["features"]]
    vector = [(float(first.iloc[0][column]) - mean) / std for column, mean, std in zip(meta["numeric"], artifact["means"], artifact["scales"])]
    vector.extend(float(first.iloc[0][column] == category) for column in meta["categorical"] for category in categories[column])
    scores = [0.0] * artifact["num_class"]
    for index, tree in enumerate(artifact["trees"]):
        scores[index % artifact["num_class"]] += leaf_value(tree, vector)
    exp = np.exp(scores - np.max(scores))
    exported = exp / exp.sum()
    expected = model.predict_proba(first)[0]
    np.testing.assert_allclose(exported, expected, rtol=1e-10, atol=1e-10)
    artifact["self_check"] = {"input": first.iloc[0].to_dict(), "probabilities": dict(zip(meta["classes"], expected.tolist()))}
    model_json = json.dumps(artifact, ensure_ascii=False, separators=(",", ":"))
    (DOCS / "model.json").write_text(model_json, encoding="utf-8")
    # Los navegadores bloquean fetch(file://); el script permite abrir index.html localmente.
    (DOCS / "model-data.js").write_text("window.BIM_LOCAL_MODEL=" + model_json + ";\n", encoding="utf-8")
    print(f"Exportado model.json ({(DOCS / 'model.json').stat().st_size:,} bytes); validación exacta completada.")


if __name__ == "__main__":
    main()
