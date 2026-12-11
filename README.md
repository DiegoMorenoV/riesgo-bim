# Riesgo BIM · LightGBM

Aplicación para explorar el dataset BIM suministrado y clasificar `Risk_Level` (`High`, `Low`, `Medium`). El modelo de producción es `LightGBMClassifier`, ganador del notebook `analisis_riesgo_bim_ml.ipynb`: F1-macro **0.9620**, exactitud **0.9660** y ROC-AUC OvR **0.9949** en validación cruzada estratificada de cinco particiones.

## Dos superficies de despliegue

- **`docs/` · GitHub Pages:** cliente estático, publicado mediante `.github/workflows/deploy-pages.yml`. Contiene EDA, métricas y una exportación verificable del LightGBM que predice localmente en el navegador. No incluye secretos.
- **`app.py` · Streamlit:** experiencia completa y segura para Groq. Requiere un proceso Python; puede desplegarse por Docker en Render u otro servicio de contenedores. No usa Streamlit Community Cloud.

GitHub Pages no ejecuta Python ni ofrece secretos de servidor. Por ello no puede alojar directamente Streamlit ni guardar `GROQ_API_KEY`. La pestaña de Groq de Pages acepta una clave de sesión introducida por el visitante y no la persiste; la app Streamlit usa secretos en el servidor.

## Ejecutar localmente

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python train.py
.venv/bin/streamlit run app.py
```

En Windows, reemplace `.venv/bin` por `.venv\Scripts`.

Para reconstruir el cliente Pages después de reentrenar:

```bash
python export_pages.py
```

El exportador comprueba una predicción de referencia contra `model.joblib` con tolerancia `1e-10` antes de escribir `docs/model.json`.

## Groq

Configure estos secretos exclusivamente en el servidor que ejecute Streamlit:

```text
GROQ_API_KEY=<clave de Groq>
GROQ_MODEL=<identificador del modelo configurado en su cuenta>
```

La API de Groq exige recibir un identificador de modelo por solicitud; no existe un "modelo por defecto de cuenta" accesible para esta app sin configurarlo. El asistente recibe la pregunta y, con consentimiento, las entradas, clase y probabilidades de la última evaluación. No se envían claves al repositorio.

## Límites analíticos

El dataset no documenta unidades, procedencia ni el método para asignar `Risk_Level`. `Safety_Risk_Score` es dominante y podría estar relacionado con la etiqueta. Las probabilidades no fueron calibradas y no representan la probabilidad de accidentes. La herramienta no sustituye una evaluación profesional de ingeniería o seguridad.
