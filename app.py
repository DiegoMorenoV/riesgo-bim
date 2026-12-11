"""Interfaz Streamlit para el modelo LightGBM de riesgo BIM."""
from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
LABELS = {
    "Project_Type": "Tipo de proyecto", "Location": "Ubicación", "Duration": "Duración",
    "Planned_Cost": "Costo planificado", "Actual_Cost": "Costo real", "Cost_Overrun": "Sobrecosto",
    "Planned_Duration": "Duración planificada", "Actual_Duration": "Duración real", "Schedule_Deviation": "Desviación de plazo",
    "Vibration_Level": "Nivel de vibración", "Crack_Width": "Ancho de grieta", "Load_Bearing_Capacity": "Capacidad de carga",
    "Temperature": "Temperatura", "Humidity": "Humedad", "Weather_Condition": "Condición climática",
    "Air_Quality_Index": "Índice de calidad del aire", "Energy_Consumption": "Consumo de energía",
    "Material_Usage": "Uso de materiales", "Labor_Hours": "Horas de trabajo", "Equipment_Utilization": "Uso de equipos",
    "Accident_Count": "Número de accidentes", "Safety_Risk_Score": "Puntaje de riesgo de seguridad",
    "Image_Analysis_Score": "Puntaje de análisis de imagen", "Anomaly_Detected": "Anomalía detectada", "Completion_Percentage": "Avance (%)",
}

st.set_page_config(page_title="Riesgo BIM", page_icon="🏗️", layout="wide")
st.markdown("""<style>
.block-container{max-width:1240px;padding-top:2.1rem;padding-bottom:4rem}
h1,h2,h3{letter-spacing:-.035em}.eyebrow{font-size:.78rem;letter-spacing:.12em;font-weight:700;color:#147585}
div[data-testid='stMetric']{background:#f7fafb;border:1px solid #deeaec;border-radius:12px;padding:1rem}
.stButton button{border-radius:9px;font-weight:650}.disclaimer{background:#fff8e9;border:1px solid #f1dfac;padding:13px 16px;border-radius:10px;color:#67501a}
</style>""", unsafe_allow_html=True)


def parse_currency(series: pd.Series) -> pd.Series:
    text = series.astype(str).str.strip()
    negative = text.str.startswith("(") & text.str.endswith(")")
    text = text.str.replace(r"[$,()]", "", regex=True)
    return pd.to_numeric(text) * negative.map({True: -1, False: 1})


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "data.csv")
    for col in ["Planned_Cost", "Actual_Cost", "Cost_Overrun"]:
        df[col] = parse_currency(df[col])
    return df


@st.cache_data
def load_meta() -> dict:
    return json.loads((ROOT / "metrics.json").read_text(encoding="utf-8"))


@st.cache_resource
def load_model():
    return joblib.load(ROOT / "model.joblib")


def format_number(value: float) -> str:
    return f"{value:,.2f}".replace(",", " ")


def ask_groq(question: str, prediction: dict | None) -> str:
    """Consulta Groq sin exponer secretos al navegador o al repositorio."""
    api_key, model_name = os.getenv("GROQ_API_KEY"), os.getenv("GROQ_MODEL")
    if not api_key or not model_name:
        raise RuntimeError("El servidor no tiene configurados GROQ_API_KEY y GROQ_MODEL.")
    from groq import Groq
    context = {"model": meta["model"], "selection": meta["selection"], "cv": meta["reproduced_cv"], "classes": meta["classes"], "latest_prediction": prediction}
    system = """Eres el asistente en español de una herramienta analítica de riesgo BIM. Responde con claridad y brevedad usando solamente el contexto entregado. Explica que la clase y sus probabilidades son estimaciones de un modelo, no garantías ni probabilidades de accidentes. No inventes unidades, causas ni datos. Advierte que las probabilidades no han sido calibradas, que Safety_Risk_Score puede estar vinculado a la etiqueta y que se requiere revisión profesional de seguridad. No solicites ni reveles claves. Contexto: """ + json.dumps(context, ensure_ascii=False)
    response = Groq(api_key=api_key).chat.completions.create(
        model=model_name,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": question}],
        temperature=0.2,
        max_completion_tokens=900,
    )
    return response.choices[0].message.content or "No se recibió una respuesta completa."


df, meta, estimator = load_data(), load_meta(), load_model()
st.markdown("<div class='eyebrow'>BIM · INGENIERÍA CIVIL · MACHINE LEARNING</div>", unsafe_allow_html=True)
st.title("Análisis de riesgo de proyectos BIM")
st.caption("Explora el dataset suministrado y estima la categoría de riesgo de observaciones de un proyecto en curso.")

evaluate_tab, eda_tab, model_tab, assistant_tab = st.tabs(["Evaluar proyecto", "Exploración de datos", "Modelo y validación", "Asistente"])

with evaluate_tab:
    st.info("La estimación incorpora observaciones actuales del proyecto. Verifica las unidades y la calidad de las entradas antes de interpretarla.")
    with st.form("prediction_form"):
        values: dict[str, object] = {}
        for heading, features in [
            ("Proyecto y costos", ["Project_Type", "Location", "Duration", "Planned_Cost", "Actual_Cost", "Cost_Overrun", "Completion_Percentage"]),
            ("Plazo y condición técnica", ["Planned_Duration", "Actual_Duration", "Schedule_Deviation", "Vibration_Level", "Crack_Width", "Load_Bearing_Capacity", "Image_Analysis_Score"]),
            ("Entorno y operación", ["Temperature", "Humidity", "Weather_Condition", "Air_Quality_Index", "Energy_Consumption", "Material_Usage", "Labor_Hours", "Equipment_Utilization"]),
            ("Seguridad", ["Accident_Count", "Safety_Risk_Score", "Anomaly_Detected"]),
        ]:
            st.subheader(heading)
            columns = st.columns(2)
            for i, feature in enumerate(features):
                with columns[i % 2]:
                    if feature in meta["categorical"]:
                        values[feature] = st.selectbox(LABELS[feature], sorted(df[feature].dropna().unique().tolist()))
                    elif feature == "Anomaly_Detected":
                        values[feature] = st.segmented_control(LABELS[feature], options=[0, 1], format_func=lambda v: "Sí" if v else "No", default=0)
                    else:
                        values[feature] = st.number_input(LABELS[feature], value=float(df[feature].median()), step=0.01, help=f"Rango observado: {format_number(df[feature].min())} – {format_number(df[feature].max())}")
        explain = st.checkbox("Enviar las entradas, la predicción y las probabilidades a Groq para solicitar un comentario interpretativo.")
        submitted = st.form_submit_button("Calcular riesgo", type="primary")
    if submitted:
        record = pd.DataFrame([values])[meta["features"]]
        probabilities = estimator.predict_proba(record)[0]
        predicted = str(estimator.predict(record)[0])
        st.session_state.prediction = {"inputs": values, "predicted_class": predicted, "probabilities": {name: float(probability) for name, probability in zip(meta["classes"], probabilities)}}
        st.session_state.pop("groq_comment", None)
        if explain:
            try:
                with st.spinner("Generando comentario con Groq…"):
                    st.session_state.groq_comment = ask_groq("Comenta la última predicción, sus probabilidades, la diferencia entre clases y sus límites.", st.session_state.prediction)
            except Exception as error:
                st.session_state.groq_comment = f"No fue posible consultar Groq: {error}"
    if prediction := st.session_state.get("prediction"):
        st.subheader(f"Resultado: riesgo {prediction['predicted_class']}")
        for column, (name, probability) in zip(st.columns(3), prediction["probabilities"].items()):
            column.metric(name, f"{probability:.1%}")
        outside = [LABELS[column] for column in meta["numeric"] if not df[column].min() <= float(prediction["inputs"][column]) <= df[column].max()]
        if outside:
            st.warning("Entradas fuera del rango observado: " + ", ".join(outside))
        st.markdown("<div class='disclaimer'>Las probabilidades son estimaciones de clase, no garantías ni probabilidades de accidentes. No se verificó su calibración y el resultado no sustituye una evaluación técnica o de seguridad.</div>", unsafe_allow_html=True)
        if comment := st.session_state.get("groq_comment"):
            st.subheader("Comentario del asistente")
            st.write(comment)

with eda_tab:
    metrics = [meta["eda"]["rows"], meta["eda"]["columns"], meta["eda"]["missing"], meta["eda"]["duplicates"]]
    for column, label, value in zip(st.columns(4), ["Proyectos", "Columnas", "Valores faltantes", "Filas duplicadas"], metrics):
        column.metric(label, value)
    st.subheader("Distribución de Risk_Level")
    st.plotly_chart(px.bar(pd.DataFrame({"Riesgo": list(meta["eda"]["risk_distribution"].keys()), "Proyectos": list(meta["eda"]["risk_distribution"].values())}), x="Riesgo", y="Proyectos", color="Riesgo", color_discrete_map={"High": "#c2410c", "Medium": "#ca8a04", "Low": "#0f766e"}), use_container_width=True)
    left, right = st.columns(2)
    with left:
        numeric_feature = st.selectbox("Distribución numérica", meta["numeric"], format_func=LABELS.get)
        st.plotly_chart(px.histogram(df, x=numeric_feature, color="Risk_Level", barmode="overlay", marginal="box", title=LABELS[numeric_feature]), use_container_width=True)
    with right:
        category_feature = st.selectbox("Cruce categórico", meta["categorical"], format_func=LABELS.get)
        st.plotly_chart(px.histogram(df, x=category_feature, color="Risk_Level", barmode="group", title=LABELS[category_feature]), use_container_width=True)
    st.subheader("Correlaciones entre variables numéricas")
    st.plotly_chart(px.imshow(df[meta["numeric"]].corr(), color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto"), use_container_width=True)
    with st.expander("Auditoría de relaciones y resumen por riesgo"):
        st.write(f"Error máximo |Costo real − costo planificado − sobrecosto|: {meta['eda']['cost_identity_max_abs_error']:.2e}")
        st.write(f"Error máximo |Duración real − duración planificada − desviación|: {meta['eda']['schedule_identity_max_abs_error']:.2e}")
        st.dataframe(pd.DataFrame(meta["eda"]["safety_summary"]).T, use_container_width=True)
        st.caption("La correlación describe asociación, no causalidad.")
    with st.expander("Datos y estadísticas descriptivas"):
        st.dataframe(df.describe(include="all").T, use_container_width=True)
        st.dataframe(df, use_container_width=True, height=340)

with model_tab:
    st.subheader("Selección del modelo")
    st.write("LightGBM fue el mejor modelo por F1 macro en la comparación de siete algoritmos del notebook, con validación cruzada estratificada de cinco particiones.")
    st.dataframe(pd.DataFrame(meta["notebook_benchmark"]), use_container_width=True, hide_index=True)
    reproduced = meta["reproduced_cv"]
    for column, label, value in zip(st.columns(4), ["Exactitud", "F1 macro", "F1 ponderado", "ROC-AUC OvR"], [reproduced["test_accuracy"], reproduced["test_f1_macro"], reproduced["test_f1_weighted"], reproduced["test_roc_auc_ovr"]]):
        column.metric(label, f"{value:.3f}")
    left, right = st.columns(2)
    with left:
        st.subheader("Reporte out-of-fold")
        report = pd.DataFrame(meta["oof_report"]).T
        st.dataframe(report, use_container_width=True)
    with right:
        st.subheader("Matriz de confusión out-of-fold")
        st.plotly_chart(px.imshow(meta["oof_confusion"], x=meta["classes"], y=meta["classes"], text_auto=True, labels={"x": "Predicción", "y": "Valor real"}, color_continuous_scale="Blues"), use_container_width=True)
    st.subheader("Importancia de variables del LightGBM final")
    importance = pd.DataFrame(meta["feature_importance"]).head(18)
    st.plotly_chart(px.bar(importance.sort_values("importance"), x="importance", y="feature", orientation="h"), use_container_width=True)
    with st.expander("Experimento sin Safety_Risk_Score"):
        st.write("Al retirar Safety_Risk_Score el rendimiento cae de forma marcada. Esto sugiere que es una señal dominante y obliga a revisar una posible relación circular con la etiqueta.")
        st.dataframe(pd.DataFrame(meta["without_safety_score"]), use_container_width=True, hide_index=True)
    st.markdown("<div class='disclaimer'>El dataset no documenta procedencia, unidades ni cómo se asignó Risk_Level. El desempeño aleatorio sobre esta muestra no demuestra generalización a proyectos futuros o independientes.</div>", unsafe_allow_html=True)

with assistant_tab:
    st.subheader("Asistente de la aplicación")
    st.write("Pregunta sobre el EDA, el modelo o la última evaluación. La consulta se envía a Groq únicamente al confirmar el envío.")
    if not (os.getenv("GROQ_API_KEY") and os.getenv("GROQ_MODEL")):
        st.warning("El asistente requiere secretos del servidor: GROQ_API_KEY y GROQ_MODEL. El modelo de Groq se configura en el despliegue; no se fija ni se publica en el código.")
    question = st.text_area("Tu pregunta", placeholder="¿Cómo debo interpretar una probabilidad alta para la clase High?")
    include_prediction = st.checkbox("Incluir las entradas y probabilidades de mi última evaluación", disabled="prediction" not in st.session_state)
    if st.button("Consultar a Groq", type="primary", disabled=not question.strip()):
        try:
            with st.spinner("Consultando…"):
                context = st.session_state.get("prediction") if include_prediction else None
                st.session_state.groq_answer = ask_groq(question, context)
        except Exception as error:
            st.error(f"No fue posible consultar Groq: {error}")
    if answer := st.session_state.get("groq_answer"):
        st.write(answer)
