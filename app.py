import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Configurar la página
st.set_page_config(page_title="Predicción de Aprobación de Curso", page_icon="🎓", layout="centered")

st.title("🎓 Asistente de Predicción de Aprobación de Curso")
st.write("Esta aplicación predice si un estudiante aprobará el curso con base en su nota del examen de admisión y su estilo de aprendizaje de Felder.")

# 1. Cargar preprocesadores y modelo con manejo de caché
@st.cache_resource
def load_assets():
    scaler = joblib.load('scaler.joblib')
    encoder = joblib.load('encoder.joblib')
    # Usaremos el modelo de Regresión Logística guardado previamente
    model = joblib.load('log_regression_model.joblib')
    return scaler, encoder, model

try:
    scaler, encoder, model = load_assets()
    st.success("¡Modelos y preprocesadores cargados correctamente!")
except Exception as e:
    st.error(f"Error al cargar los archivos .joblib. Asegúrate de haberlos guardado previamente. Detalle: {e}")
    st.stop()

# 2. Formulario para la entrada de datos del usuario
st.header("Datos de Entrada del Estudiante")

with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    
    with col1:
        examen_admision = st.number_input(
            "Nota del Examen de Admisión:", 
            min_value=0.0, 
            max_value=5.0, 
            value=3.8, 
            step=0.1
        )
    
    with col2:
        # Opciones basadas en los estilos de aprendizaje en tu dataset
        estilo_felder = st.selectbox(
            "Estilo de Aprendizaje (Felder):",
            options=['sensorial', 'activo', 'visual', 'equilibrio', 'verbal', 'reflexivo', 'intuitivo', 'secuencial']
        )
        
    submit_button = st.form_submit_button(label="Realizar Predicción")

# 3. Procesamiento y Predicción al hacer clic en el botón
if submit_button:
    # Crear un DataFrame con las entradas del usuario
    input_data = pd.DataFrame({
        'Felder': [estilo_felder],
        'Examen_admisión': [examen_admision]
    })
    
    # Aplicar la misma transformación One-Hot Encoder
    try:
        felder_encoded_arr = encoder.transform(input_data[['Felder']])
        feature_names = encoder.get_feature_names_out(['Felder'])
        felder_encoded_df = pd.DataFrame(felder_encoded_arr, columns=feature_names, index=input_data.index)
        
        # Escalar la nota de admisión
        input_data_scaled = input_data.copy()
        input_data_scaled[['Examen_admisión']] = scaler.transform(input_data_scaled[['Examen_admisión']])
        
        # Concatenar y asegurar el orden estricto de columnas
        X_input = pd.concat([input_data_scaled.drop(columns=['Felder']), felder_encoded_df], axis=1)
        
        column_order = [
            'Examen_admisión', 'Felder_equilibrio', 'Felder_intuitivo', 
            'Felder_reflexivo', 'Felder_secuencial', 'Felder_sensorial', 
            'Felder_verbal', 'Felder_visual'
        ]
        X_input = X_input[column_order]
        
        # Realizar predicción de probabilidad y clase
        probabilidad = model.predict_proba(X_input)[0][1]
        prediccion_clase = model.predict(X_input)[0]
        
        # Mostrar resultados de manera visualmente atractiva
        st.markdown("---")
        st.subheader("🎯 Resultado del Análisis")
        
        col_res1, col_res2 = st.columns(2)
        
        with col_res1:
            if prediccion_clase == 1:
                st.success("**Resultado sugerido: Aprobado (Sí)**")
            else:
                st.warning("**Resultado sugerido: No Aprobado (No)**")
                
        with col_res2:
            st.metric(label="Probabilidad estimada de aprobación", value=f"{probabilidad * 100:.2f}%")
            
        # Barra visual de progreso de probabilidad
        st.progress(float(probabilidad))
        
    except Exception as e:
        st.error(f"Ocurrió un error al procesar los datos para la predicción: {e}")
