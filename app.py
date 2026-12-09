import json, gzip, asyncio
from pathlib import Path
import streamlit as st
import pandas as pd
from inferencia import predict

st.set_page_config(page_title="Riesgo BIM", layout="wide")
st.markdown("""<style>.block-container{max-width:1100px;padding-top:3rem}
h1,h2,h3{letter-spacing:-.035em}div[data-testid=stMetric]{border:1px solid #dfe8ee;border-radius:14px;padding:14px}
div[data-testid=stMetricValue]{font-size:1.7rem}</style>""",unsafe_allow_html=True)
st.caption("BIM    /    INGENIERÍA CIVIL")
st.title("Riesgo de proyectos")
st.write("Estima el nivel de riesgo de una obra en curso y compara el resultado con los proyectos analizados.")
@st.cache_resource
def read_model(raw):
    return json.loads(gzip.decompress(raw))

if Path('modelo.bin').exists():
    d=read_model(Path('modelo.bin').read_bytes())
else:
    st.info("Abre el archivo modelo.bin del proyecto BIM. El cálculo se realiza en este navegador.")
    upload=st.file_uploader("Modelo de riesgo BIM",type=['bin'])
    if not upload: st.stop()
    try:
        d=read_model(upload.getvalue())
        assert len(d['trees'])==300 and 'meta' in d
    except Exception:
        st.error("El archivo no corresponde al modelo BIM. Selecciona el modelo exportado.")
        st.stop()

m=d['meta']
classes={'Low':'Bajo','Medium':'Medio','High':'Alto'}
names=dict(zip(m['features'],['Tipo de proyecto','Ciudad','Duración','Duración planificada','Nivel de vibración','Ancho de grieta','Capacidad de carga','Temperatura','Humedad','Clima','Índice de calidad del aire','Consumo de energía','Uso de materiales','Horas de trabajo','Uso de equipos','Accidentes','Puntaje de riesgo de seguridad','Puntaje de análisis de imagen','Anomalía detectada','Avance (%)']))
names.update(Planned_Cost='Costo planificado',Actual_Cost='Costo real',Cost_Overrun='Sobrecosto',Actual_Duration='Duración real',Schedule_Deviation='Desviación del plazo')
translate=dict(Bridge='Puente',Building='Edificio',Dam='Presa',Road='Carretera',Tunnel='Túnel',Sunny='Soleado',Stormy='Tormenta',Cloudy='Nublado',Rainy='Lluvia',Snowy='Nieve')
llm='openai/gpt-oss-120b'
ss=st.session_state
with st.sidebar:
    st.header("Asistente de Groq")
    st.caption(llm)
    key=st.text_input("Clave personal de Groq",type="password",autocomplete="off",key="groq")
    st.caption("La clave se usa en esta pestaña para consultar a Groq. Recarga la página para cerrar la sesión. Puedes evaluar proyectos sin clave.")
    st.link_button("Administrar claves","https://console.groq.com/keys")

async def ask(question,case):
    from pyodide.http import pyfetch
    context=dict(modelo=m,clases=d['counts'],campos=names,caso=case)
    rules="""Responde brevemente en español sobre esta app BIM. Evaluar usa 20 campos y devuelve la clase de mayor probabilidad. Datos muestra distribuciones y correlaciones. Modelo muestra validación cruzada de cinco particiones en 800 proyectos y prueba en 200. Para cifras usa únicamente el contexto. Explica las probabilidades y la diferencia con la segunda clase, sin atribuir causas ni asumir unidades. No se verificó calibración. Safety_Risk_Score podría intervenir en la etiqueta. No certifiques seguridad. No pidas claves."""
    payload=dict(model=llm,messages=[dict(role='system',content=rules+json.dumps(context,ensure_ascii=False)),dict(role='user',content=question)],max_completion_tokens=1500)
    try:
        r=await asyncio.wait_for(pyfetch('https://api.groq.com/openai/v1/chat/completions',method='POST',headers={'Content-Type':'application/json','Authorization':'Bearer '+key.strip()},body=json.dumps(payload)),timeout=45)
        if r.status==401: return "Groq rechazó la clave. Comprueba que siga activa."
        if r.status==429: return "Se alcanzó el límite de Groq. Vuelve a intentarlo más tarde."
        if not r.ok: return f"Groq no completó la solicitud (HTTP {r.status})."
        return (await r.json())['choices'][0]['message']['content'] or "No se recibió una respuesta completa."
    except Exception:
        return "No se pudo conectar con Groq. Revisa la conexión y los permisos del navegador."

evaluate,eda,score,chat=st.tabs(['Evaluar proyecto','Datos','Modelo','Asistente'])
with evaluate:
    st.caption("Los valores iniciales son medianas y categorías de ejemplo. Usa la escala del CSV original.")
    with st.form('case'):
        row={}
        for title,ids in [('Proyecto y avance',[0,1,2,3,19]),('Seguridad e inspección',[16,15,18,17,4,5,6]),('Entorno y recursos',[9,7,8,10,11,12,13,14])]:
            st.subheader(title)
            cols=st.columns(2)
            for j,i in enumerate(ids):
                k=m['features'][i]
                with cols[j%2]:
                    if k in d['cats']:
                        row[k]=st.selectbox(names[k],d['cats'][k],format_func=lambda v:translate.get(v,v))
                    elif i==18:
                        row[k]=st.radio(names[k],[0,1],format_func=lambda v:['No','Sí'][v],horizontal=True)
                    else:
                        s=d['stats'][k]
                        cast=int if i in [2,3,10,13,15] else float
                        row[k]=st.number_input(names[k],value=cast(s['50%']),step=cast(1 if cast==int else .01),help=f"Rango observado de {s['min']:.3f} a {s['max']:.3f}")
        auto=st.checkbox('Enviar a Groq las entradas y probabilidades para explicar el resultado',disabled=not key)
        run=st.form_submit_button('Calcular riesgo',type='primary')
    if run:
        ss.pop('case_result',None)
        ss.pop('note',None)
        ss.pop('answer',None)
        if any(row[k]<0 for k in d['num'] if k!='Temperature') or any(row[k]>100 for k in ['Completion_Percentage','Humidity','Equipment_Utilization']):
            st.error("Revisa los valores negativos y los porcentajes superiores a 100.")
        else:
            probs=dict(zip(m['classes'],predict(d,row)))
            ss.case_result=dict(entradas=row,probabilidades=probs,clase=max(probs,key=probs.get))
            if auto and key:
                with st.spinner("Consultando a Groq…"):
                    ss.note=await ask("Explica la clasificación de este proyecto y sus límites.",ss.case_result)
    if 'case_result' in ss:
        case=ss.case_result
        st.subheader("Última evaluación · Riesgo "+classes[case['clase']].lower())
        for col,k in zip(st.columns(3),classes):
            col.metric(classes[k],f"{case['probabilidades'][k]:.2%}")
        outside=[names[k] for k in d['num'] if not d['stats'][k]['min']<=case['entradas'][k]<=d['stats'][k]['max']]
        if outside: st.warning("Fuera del rango observado en "+", ".join(outside))
        st.caption("Estas probabilidades estiman la categoría registrada. Su calibración no está verificada y no representan la probabilidad de un accidente.")
        if 'note' in ss: st.text(ss.note)
        with st.expander("Revisar entradas evaluadas"): st.json(case['entradas'])
with eda:
    for col,label,value in zip(st.columns(3),['Proyectos','Valores faltantes','Filas duplicadas'],[sum(d['counts'].values()),d['missing'],d['duplicates']]):
        col.metric(label,value)
    st.subheader("Proyectos por nivel de riesgo")
    st.bar_chart(pd.Series({v:d['counts'][k] for k,v in classes.items()},name='Proyectos'),color='#00776e')
    group=st.selectbox("Comparar por",list(d['groups']),format_func=names.get)
    st.bar_chart(pd.DataFrame(d['groups'][group]).T.rename(columns=classes,index=translate),stack=False)
    var=st.selectbox("Distribución por variable",list(d['stats']),format_func=names.get)
    hist=d['hist'][var]
    st.bar_chart(pd.DataFrame({v:hist[k] for k,v in classes.items()},index=hist['edges'][:-1]),x_label="Inicio de cada intervalo")
    st.caption("Los intervalos tienen el mismo ancho. Los costos se convirtieron a números conservando los signos.")
    with st.expander("Estadísticas descriptivas"):
        st.dataframe(pd.DataFrame(d['stats']).T.rename(index=names,columns={'mean':'Media','std':'Desv. típica','count':'N'}))
    with st.expander("Correlaciones de Pearson"):
        st.dataframe(pd.DataFrame(d['corr']).rename(index=names,columns=names))
        st.caption("Una correlación no demuestra causalidad.")
with score:
    st.subheader(m['model'])
    st.write("Se compararon dos modelos en 800 proyectos, con cinco particiones estratificadas. El F1 macro da el mismo peso a cada categoría.")
    st.dataframe(pd.DataFrame(m['comparison']).T.rename(columns={'cv_f1_macro':'F1 macro','cv_std':'Desviación'}))
    st.subheader("Prueba independiente · 200 proyectos")
    for col,title,val in zip(st.columns(3),['Exactitud','F1 macro','Pérdida logarítmica'],[m['report']['accuracy'],m['report']['macro avg']['f1-score'],m['log_loss']]):
        col.metric(title,f'{val:.3f}')
    st.dataframe(pd.DataFrame({v:m['report'][k] for k,v in classes.items()}).T.rename(columns={'precision':'Precisión','recall':'Sensibilidad','support':'Casos'}))
    st.write("Matriz de confusión · las filas muestran el nivel real y las columnas el estimado.")
    axes=[classes[k] for k in m['classes']]
    st.table(pd.DataFrame(m['confusion'],index=axes,columns=axes))
    st.warning("El CSV no documenta cómo se asignó el riesgo. El puntaje de seguridad podría formar parte de la etiqueta. La prueba aleatoria no mide el rendimiento en obras futuras.")
with chat:
    st.subheader("Consulta al asistente")
    if not key: st.info("Abre el panel lateral e introduce tu clave de Groq para consultar al asistente.")
    q=st.text_area("Pregunta sobre el modelo o la última evaluación",max_chars=1800,placeholder="¿Qué significa el F1 macro para una clase poco frecuente?")
    share=st.checkbox("Incluir las entradas y probabilidades de la última evaluación",disabled='case_result' not in ss)
    if st.button("Enviar pregunta a Groq",disabled=not (key and q.strip())):
        with st.spinner("Consultando…"):
            ss.answer=await ask(q,ss.get('case_result') if share else None)
    if 'answer' in ss: st.text(ss.answer)

