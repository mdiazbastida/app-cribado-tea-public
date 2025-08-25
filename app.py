import streamlit as st
import pandas as pd
import joblib
from neo4j import GraphDatabase
import os
from langchain_google_genai import ChatGoogleGenerativeAI
import matplotlib.pyplot as plt ### NUEVA FUNCIONALIDAD ###
import numpy as np ### NUEVA FUNCIONALIDAD ###

### CONFIGURACIÓN DE LA PÁGINA (AQUÍ VA EL CAMBIO) ###
# Esta debe ser la primera llamada a una función de Streamlit.
st.set_page_config(
    page_title="Sistema de Apoyo al Cribado de TEA", # Este es el título que aparecerá en la pestaña del navegador
    page_icon="🧠",  # Puedes usar un emoji como ícono
    layout="centered", # 'centered' o 'wide'
    initial_sidebar_state="expanded" # 'auto', 'expanded', 'collapsed'
)

### LOGIN ###
# --- PASO 0.1: FUNCIÓN DE AUTENTICACIÓN ---
def check_password():
    """Devuelve `True` si el usuario ha iniciado sesión, `False` en caso contrario."""
    if st.session_state.get("autenticado", False):
        return True
    with st.form("login"):
        st.header("Inicio de Sesión")
        usuario = st.text_input("Usuario")
        password = st.text_input("Contraseña", type="password")
        submitted = st.form_submit_button("Iniciar Sesión")
        if submitted:
            if usuario in st.secrets["usuarios"] and password == st.secrets["usuarios"][usuario]:
                st.session_state["autenticado"] = True
                st.session_state["usuario"] = usuario
                st.rerun()
            else:
                st.error("Usuario o contraseña incorrectos.")
    
    # --- PIE DE PÁGINA Y CRÉDITOS ---
    st.markdown("---")
    with st.expander("©️ Créditos y autoría"):
        st.markdown(
            """
            Esta aplicación fue desarrollada por **Marcos Díaz Bastida**.
            
            **Contacto:**
            - **Email:** [mdiazbastida@gmail.com](mailto:mdiazbastida@gmail.com)
            - **LinkedIn:** [Visita mi perfil de LinkedIn](https://www.linkedin.com/in/marcos-diaz-bastida/)
            
            El objetivo de esta herramienta es servir como un sistema de apoyo al profesional sanitario en el cribado de TEA.
            """
        )
    
    return False

if not check_password():
    st.stop()

# --- PASO 0.2: CONFIGURACIÓN INICIAL Y CACHING ---
@st.cache_resource
def cargar_modelos_y_conexion():
    """
    Carga todos los modelos de IA y establece la conexión con Neo4j.
    Los resultados se cachean para no repetir la operación en cada recarga.
    """
    print("Cargando modelos y conectando a la base de datos...")
    try:
        modelo_predictivo = joblib.load('autismo_ninos_random_forest_model.pkl')
        escalador = joblib.load('autismo_ninos_scaler.pkl')
        modelo_explicativo = joblib.load('tree_model_ES.pkl')
    except FileNotFoundError as e:
        st.error(f"Error crítico: No se pudo encontrar un archivo de modelo: {e}")
        st.info("Asegúrate de que los archivos .pkl estén en el mismo directorio que la app.")
        st.stop()
    try:
        URI = st.secrets["neo4j"]["uri"]
        AUTH = (st.secrets["neo4j"]["user"], st.secrets["neo4j"]["password"])
        driver = GraphDatabase.driver(URI, auth=AUTH)
        driver.verify_connectivity()
        print("Conexión con Neo4j establecida.")
    except Exception as e:
        st.error(f"Error al conectar con Neo4j: {e}")
        st.info("Verifica que la DB esté activa y las credenciales en secrets.toml sean correctas.")
        st.stop()
    try:
        os.environ['GOOGLE_API_KEY'] = st.secrets["google_api_key"]
        llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash-latest", temperature=0.5)
        print("Modelo LLM de Google inicializado.")
    except Exception as e:
        st.error(f"Error al inicializar el modelo de lenguaje de Google: {e}")
        st.info("Asegúrate de que tu GOOGLE_API_KEY esté configurada en el archivo secrets.toml.")
        st.stop()
    return modelo_predictivo, escalador, modelo_explicativo, driver, llm

# --- Definición de columnas y mapeos (Sin cambios) ---
column_names = [
    'Atencion_Detalles', 'Dificultad_Multitarea', 'Imaginacion_Personajes', 'Habilidad_Conversacion',
    'Interes_Numeros_Secuencias', 'Lectura_Expresiones_Faciales', 'Comprension_No_Literal',
    'Preferencia_Actividad_Individual', 'Gusto_Actividades_Sociales', 'Comprension_Reglas_Sociales',
    'Edad', 'Genero', 'Etnia', 'Ictericia_Nacimiento', 'Antecedentes_Familiares_TEA',
    'Pais_De_Residencia', 'Uso_App_Previa', 'Puntuacion_Total_AQ10', 'Relacion_Informante'
]
preguntas_aq10 = {
    'Atencion_Detalles': "(P1) ¿Se fija en pequeños detalles que otros no notan?", 'Dificultad_Multitarea': "(P2) ¿Tiene dificultades para hacer más de una tarea a la vez?",
    'Imaginacion_Personajes': "(P3) ¿Le cuesta imaginar cómo son los personajes de un cuento?", 'Habilidad_Conversacion': "(P4) ¿No se le da bien conversar?",
    'Interes_Numeros_Secuencias': "(P5) ¿Le fascinan los números o las secuencias?", 'Lectura_Expresiones_Faciales': "(P6) ¿Le cuesta entender lo que otros sienten mirando sus caras?",
    'Comprension_No_Literal': '(P7) ¿No se le da bien "leer entre líneas"?', 'Preferencia_Actividad_Individual': "(P8) ¿Prefiere hacer las cosas solo?",
    'Gusto_Actividades_Sociales': "(P9) ¿No le gustan las actividades sociales?", 'Comprension_Reglas_Sociales': "(P10) ¿Le cuesta entender las reglas sociales no escritas?"
}
map_genero = {'Masculino': 1, 'Femenino': 0}
map_si_no = {'Sí': 1, 'No': 0}
map_etnia = {'Otros': 6, 'Oriente Medio': 0, 'Caucásico/Blanco': 9, 'Sur de Asia': 1, 'Asiático': 2, 'Negro': 3, 'Hispano': 4, 'Latino': 5, 'Turco': 8, 'Isleño del Pacífico': 7}
map_relacion = {'Padre/Madre': 1, 'Familiar': 2, 'Cuidador Profesional': 3, 'Profesional Sanitario': 0, 'Auto-reportado': 4}
map_pais = {'United States': 9, 'United Kingdom': 8, 'India': 27, 'Canada': 20, 'Egypt': 22, 'Jordan': 32, 'New Zealand': 2, 'Australia': 13, 'Brazil': 18, 'United Arab Emirates': 7}

# --- INTERFAZ DE USUARIO (SIDEBAR) ---
st.sidebar.header("Entrada de Datos del Paciente")
st.sidebar.success(f"Sesión iniciada como: **{st.session_state['usuario']}**")
if st.sidebar.button("Cerrar Sesión"):
    st.session_state["autenticado"] = False
    st.rerun()

def get_user_input():
    datos_paciente = {}
    puntuacion_aq10 = 0
    st.sidebar.subheader("Cuestionario AQ-10")
    for key, pregunta in preguntas_aq10.items():
        respuesta = st.sidebar.radio(pregunta, ['Sí', 'No'], key=key)
        valor_numerico = map_si_no[respuesta]
        datos_paciente[key] = valor_numerico
        puntuacion_aq10 += valor_numerico
    datos_paciente['Puntuacion_Total_AQ10'] = puntuacion_aq10
    st.sidebar.subheader("Datos Demográficos y Clínicos")
    datos_paciente['Edad'] = st.sidebar.slider("Edad del niño", 4, 11, 7)
    genero_texto = st.sidebar.selectbox("Género", list(map_genero.keys()))
    datos_paciente['Genero'] = map_genero[genero_texto]
    etnia_texto = st.sidebar.selectbox("Etnia", list(map_etnia.keys()))
    datos_paciente['Etnia'] = map_etnia[etnia_texto]
    ictericia_texto = st.sidebar.selectbox("¿Tuvo ictericia al nacer?", ['Sí', 'No'])
    datos_paciente['Ictericia_Nacimiento'] = map_si_no[ictericia_texto]
    antecedentes_texto = st.sidebar.selectbox("¿Antecedentes familiares de TEA?", ['Sí', 'No'])
    datos_paciente['Antecedentes_Familiares_TEA'] = map_si_no[antecedentes_texto]
    pais_texto = st.sidebar.selectbox("País de Residencia", list(map_pais.keys()))
    datos_paciente['Pais_De_Residencia'] = map_pais[pais_texto]
    app_previa_texto = st.sidebar.selectbox("¿Usó una app de cribado antes?", ['Sí', 'No'])
    datos_paciente['Uso_App_Previa'] = map_si_no[app_previa_texto]
    relacion_texto = st.sidebar.selectbox("Relación del Informante", list(map_relacion.keys()))
    datos_paciente['Relacion_Informante'] = map_relacion[relacion_texto]
    features = pd.DataFrame([datos_paciente], columns=column_names)
    return features

# --- PÁGINA PRINCIPAL ---
st.title("Sistema Inteligente de Apoyo al Cribado de TEA")

### NUEVA FUNCIONALIDAD: DESCARGO DE RESPONSABILIDAD MÁS VISIBLE ###
st.warning("⚠️ **Aviso Importante:** Esta es una herramienta de apoyo al cribado y **no reemplaza la evaluación clínica de un profesional**. Los resultados deben ser interpretados por un profesional de la salud cualificado. No sustituye el juicio clínico.", icon="❗")

st.write("""
Esta aplicación utiliza un sistema de IA híbrida para analizar los datos de un cuestionario
y proporcionar una predicción de cribado para el Trastorno del Espectro Autista (TEA).
Además, genera una explicación en lenguaje natural para contextualizar el resultado.
""")

st.info("""
#### 📋 Pasos para Realizar un Análisis:
1.  **Utilice la barra lateral** (a la izquierda) para introducir los datos del paciente.
2.  **Complete las dos secciones:** el Cuestionario AQ-10 y los Datos Demográficos y Clínicos.
3.  Una vez rellenados todos los campos, pulse el botón **"Analizar y Generar Explicación"** al final de la barra lateral.

Los resultados se mostrarán en esta página.
""", icon="📋")

# Cargar modelos y conexión
modelo_predictivo, escalador, modelo_explicativo, driver, llm = cargar_modelos_y_conexion()

# Obtener datos del usuario
input_df = get_user_input()

with st.expander("🔍 Revisar los datos introducidos del paciente "):
    st.dataframe(input_df)

### NUEVA FUNCIONALIDAD: EXPLICACIÓN DE LOS FACTORES DE RIESGO ###
with st.expander("ℹ️ ¿Por qué son importantes estos datos?"):
    st.markdown("""
    *   **Puntuación AQ-10:** Es un cuestionario de cribado validado para identificar rasgos autistas. Puntuaciones altas sugieren la necesidad de una evaluación más profunda.
    *   **Ictericia al Nacer:** Algunos estudios han mostrado una correlación entre la ictericia neonatal y un mayor riesgo de desarrollar TEA.
    *   **Antecedentes Familiares:** Existe un fuerte componente genético en el TEA. La presencia de familiares con TEA es uno de los factores de riesgo más significativos.
    *   **Edad y Género:** El TEA se presenta de manera diferente según la edad y el género, afectando a la interpretación de los síntomas.
    """)

with st.expander("🔬 Sobre el Modelo y los Datos de Entrenamiento"):
    st.markdown("""
    Esta IA fue entrenada y validada utilizando el conjunto de datos "Autistic Spectrum Disorder Screening Data for Children" del repositorio de la UCI.

    *   **Alcance del Modelo:** El modelo está diseñado específicamente para **niños de 4 a 11 años**, que es el rango de edad presente en los datos de entrenamiento. Su rendimiento no está garantizado fuera de este rango.
    *   **Fuente de Datos:** El dataset original contiene 292 registros. Puedes encontrar más detalles [en la fuente original (UCI Machine Learning Repository)](https://archive.ics.uci.edu/dataset/419/autistic+spectrum+disorder+screening+data+for+children).
    *   **Contexto Geográfico y Étnico:** El modelo fue entrenado con datos de individuos de diversas etnias y países, incluyendo una notable representación de Oriente Medio, Europa, Asia y América. Sin embargo, como con cualquier modelo de IA, puede presentar sesgos si se utiliza en poblaciones muy diferentes a las de su entrenamiento.
    *   **Modelo Predictivo:** Se utiliza un algoritmo Random Forest, conocido por su robustez y buen rendimiento en problemas de clasificación.
    """)

# Botón para ejecutar el análisis
if st.sidebar.button("Analizar y Generar Explicación"):
    with st.spinner('Procesando... El modelo de lenguaje puede tardar unos segundos.'):

        # PASOS 1, 2, 3 Y 4 (Iguales que el código original)
        paciente_escalado = escalador.transform(input_df)
        prediccion_numerica = modelo_predictivo.predict(paciente_escalado)[0]
        probabilidades = modelo_predictivo.predict_proba(paciente_escalado)
        prediccion_texto = "Positivo para Trastorno del Espectro Autista" if prediccion_numerica == 1 else "Negativo para Trastorno del Espectro Autista"
        
        if prediccion_numerica == 1:
            confianza_correcta = probabilidades[0][1]
        else:
            confianza_correcta = probabilidades[0][0]

        id_hoja_regla = modelo_explicativo.apply(input_df)[0]
        uri_regla_buscada = f"http://www.semanticweb.org/marcosd/ontologies/2025/6/ontology-child-autism-es#ReglaExplicativa_{id_hoja_regla}"
        contexto_del_grafo = "No se encontró una regla explicativa en el grafo para este caso."
        try:
            with driver.session(database="neo4j") as session:
                resultado_query = session.run("MATCH (r:ns0__ReglaExplicativa) WHERE r.uri = $uri RETURN r.rdfs__label AS descripcion_regla", uri=uri_regla_buscada).single()
                if resultado_query and resultado_query['descripcion_regla']:
                    contexto_del_grafo = resultado_query['descripcion_regla']
        except Exception as e:
            st.warning(f"No se pudo consultar la regla en Neo4j: {e}")

        datos_paciente_dict = input_df.to_dict('records')[0]
        prompt_final_para_llm = f"""
        Eres un asistente médico experto en explicar diagnósticos de trastornos del espectro autista (TEA).
        Tu tarea es generar una explicación clara y profesional para un médico o psicólogo, basándote en la siguiente información.
        **--- ANÁLISIS DEL SISTEMA DE IA ---**
        1. **Predicción del Modelo Principal:**
           - Resultado: {prediccion_texto}.
           - Confianza en este Resultado: {confianza_correcta:.2%}.
        2. **Justificación Simbólica (Regla Lógica):**
           - Regla Activada: "{contexto_del_grafo}".
        3. **Datos Clave del Paciente:**
           - Edad: {datos_paciente_dict['Edad']} años.
           - Puntuación AQ-10: {datos_paciente_dict['Puntuacion_Total_AQ10']} puntos.
           - Ictericia al nacer: {'Sí' if datos_paciente_dict['Ictericia_Nacimiento'] == 1 else 'No'}.
           - Antecedente Familiar de TEA: {'Sí' if datos_paciente_dict['Antecedentes_Familiares_TEA'] == 1 else 'No'}.
        **--- TU INSTRUCCIÓN ---**
        Sintetiza la información anterior en un párrafo explicativo coherente y conciso. Conecta la predicción numérica con los factores específicos identificados por la regla, proporcionando una explicación lógica para un profesional de la salud. Asegúrate de que tu explicación refleje con precisión la confianza del modelo en su resultado.
        """
        respuesta_llm = llm.invoke(prompt_final_para_llm)

        # PASO 5: MOSTRAR RESULTADOS
        st.subheader("Resultados del Análisis de IA")
        
        ### NUEVA FUNCIONALIDAD: PESTAÑAS MEJORADAS (4 PESTAÑAS) ###
        tab1, tab2, tab3, tab4 = st.tabs(["📊 Resumen", "🤖 Explicación IA", "⚙️ Detalles Técnicos", "📚 Recursos"])

        with tab1:
            st.markdown("#### Resultado Principal")
            color_resultado = "red" if prediccion_numerica == 1 else "green"
            icono = "⚠️" if prediccion_numerica == 1 else "✅"
            st.markdown(f"<h2 style='color: {color_resultado};'>{icono} {prediccion_texto}</h2>", unsafe_allow_html=True)
            col1, col2 = st.columns(2)
            with col1:
                st.metric(label="Confianza del Modelo", value=f"{confianza_correcta:.2%}")
            with col2:
                st.metric(label="Puntuación AQ-10", value=f"{datos_paciente_dict['Puntuacion_Total_AQ10']} / 10")                
                st.caption(f"La confianza del {confianza_correcta:.0%} representa la probabilidad que el modelo asigna al resultado predicho. No es una medida de certeza clínica.")
            st.info("Esta es una herramienta de apoyo al cribado. El resultado debe ser interpretado por un profesional cualificado.", icon="ℹ️")

        with tab2:
            st.markdown("#### Síntesis para Profesionales")
            st.success(respuesta_llm.content)
            st.markdown("---")
            st.warning("""
            **Nota:** Esta explicación es generada por un modelo de lenguaje (IA) y sintetiza los hallazgos del sistema. No reemplaza el juicio clínico.
            """, icon="🤖")

        with tab3:
            st.markdown("#### Justificación Simbólica (Regla del Grafo de Conocimiento)")
            st.info("Esta es la regla lógica, en lenguaje natural, que el modelo simbólico (árbol de decisión) ha activado para este caso específico. Proporciona una justificación simple y humanamente comprensible.", icon="🧠")
            st.code(contexto_del_grafo, language='text')
            
            ### NUEVA FUNCIONALIDAD: GRÁFICO DE IMPORTANCIA DE CARACTERÍSTICAS ###
            st.markdown("---")
            st.markdown("#### Contribución de las Variables a la Predicción (Machine Learning)")
            st.info("Este gráfico muestra la 'importancia' que el modelo predictivo principal (Random Forest) le da a cada variable en general. Las barras más altas representan los factores que más influyen en su lógica interna para todas las predicciones, no solo para este caso.", icon="📊")
            
            try:
                importancias = modelo_predictivo.feature_importances_
                indices_ordenados = np.argsort(importancias)[::-1]
                
                # Crear el gráfico
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.bar(range(input_df.shape[1]), importancias[indices_ordenados])
                ax.set_xticks(range(input_df.shape[1]))
                ax.set_xticklabels(np.array(column_names)[indices_ordenados], rotation=90)
                ax.set_title("Importancia de cada factor en la decisión del modelo")
                ax.set_ylabel("Importancia (Gini)")
                fig.tight_layout() # Ajusta el layout para que no se corten las etiquetas
                st.pyplot(fig)

                # st.info("Este gráfico muestra qué respuestas y datos del paciente influyeron más en el resultado del modelo predictivo.")
            except Exception as e:
                st.warning(f"No se pudo generar el gráfico de importancia de características: {e}")            
        
        ### NUEVA FUNCIONALIDAD: PESTAÑA DE RECURSOS Y PRÓXIMOS PASOS ###
        with tab4:
            st.markdown("#### Pasos Recomendados tras el Cribado")
            st.info("""
            Un resultado **positivo** en este cribado no es un diagnóstico. Se recomienda encarecidamente derivar al paciente para una evaluación diagnóstica completa con un especialista.
            Un resultado **negativo** con preocupaciones parentales persistentes también puede justificar una vigilancia continua o una segunda opinión.
            """)
            st.markdown("---")
            st.markdown("#### Herramientas de Diagnóstico Formal (Usadas por especialistas)")
            st.markdown("""
            *   **ADOS-2 (Autism Diagnostic Observation Schedule):** Es una evaluación estandarizada basada en la observación directa de la comunicación y la interacción social.
            *   **ADI-R (Autism Diagnostic Interview-Revised):** Una entrevista clínica estructurada que se realiza a los padres o cuidadores.
            """)
            st.markdown("---")
            st.markdown("#### Enlaces de Interés")
            st.markdown("""
            *   **Guías de Práctica Clínica:** [Guía del Ministerio de Sanidad de España](https://portal.guiasalud.es/gpc/guia-de-practica-clinica-para-el-manejo-de-pacientes-con-trastornos-del-espectro-autista-tea-en-atencion-primaria/)
            *   **Asociaciones:** [Autismo España](https://autismo.org.es/)
            *   **Información para familias:** [CDC - Información sobre TEA](https://www.cdc.gov/autism/es/about/sobre-los-trastornos-del-espectro-autista.html)
            """)

# --- PIE DE PÁGINA Y CRÉDITOS ---
st.markdown("---")
with st.expander("©️ Créditos y autoría"):
    st.markdown(
        """
        Esta aplicación fue desarrollada por **Marcos Díaz Bastida**.
        
        **Contacto:**
        - **Email:** [mdiazbastida@gmail.com](mailto:mdiazbastida@gmail.com)
        - **LinkedIn:** [Visita mi perfil de LinkedIn](https://www.linkedin.com/in/marcos-diaz-bastida/)
        
        El objetivo de esta herramienta es servir como un sistema de apoyo al profesional sanitario en el cribado de TEA.
        """
    )

# Para cerrar la conexión al detener la app (buena práctica)
# Esto no es estrictamente necesario en Streamlit, pero es correcto
# import atexit
# atexit.register(driver.close) 
