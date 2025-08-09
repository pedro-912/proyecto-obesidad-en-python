import streamlit as st
import pandas as pd
import joblib

st.title("📊 Predicción de Obesidad")

# Variables de entrada
genero = st.selectbox("Género:", ["Hombre", "Mujer"])

def convertir_a_float(valor_str, nombre):
    try:
        return float(valor_str.replace(',', '.'))
    except ValueError:
        st.error(f"Por favor, ingresa un número válido en {nombre} usando punto decimal.")
        return None

edad_str = st.text_input("Edad:", "0")
altura_str = st.text_input("Altura (m):", "0.00")
peso_str = st.text_input("Peso:", "0.00")

unidad = st.selectbox("Unidad de peso:", ["Kg", "Libras"])
actividad = st.selectbox("Actividad Física:", ["Ninguna", "Ligera", "Moderada", "Intensa"])

edad = convertir_a_float(edad_str, "Edad")
altura = convertir_a_float(altura_str, "Altura")
peso = convertir_a_float(peso_str, "Peso")

if st.button("Predecir"):
    if None in (edad, altura, peso):
        st.warning("Corrige los errores antes de continuar.")
    else:
        try:
            # Conversión de libras a kilos
            if unidad == "Libras":
                peso = peso * 0.453592

            # Cargar modelo
            modelo = joblib.load("modelo_obesidad.pkl")

            # Crear DataFrame original
            datos = {
                "Genero": [genero],
                "Actividad_Fisica:": [actividad],
                "Edad": [edad],
                "Altura": [altura],
                "Peso": [peso]
            }
            nuevo = pd.DataFrame(datos)

            # Codificar variables como en el entrenamiento
            nuevo = pd.get_dummies(nuevo)

            # Cargar columnas esperadas
            columnas_modelo = joblib.load("columnas_entrenamiento.pkl")

            # Agregar columnas faltantes
            for col in columnas_modelo:
                if col not in nuevo.columns:
                    nuevo[col] = 0

            # Reordenar columnas
            nuevo = nuevo[columnas_modelo]

            # Hacer predicción
            resultado = modelo.predict(nuevo)[0]
            st.success(f"Nivel de obesidad: {resultado}")

            # Guardar predicción en CSV
            datos["Obesidad_Predicha"] = [resultado]
            try:
                df_existente = pd.read_csv("datos_obesidad.csv")
                df_nuevo = pd.concat([df_existente, pd.DataFrame(datos)], ignore_index=True)
            except FileNotFoundError:
                df_nuevo = pd.DataFrame(datos)

            df_nuevo.to_csv("datos_obesidad.csv", index=False)
            st.info("✅ Datos guardados en datos_obesidad.csv")

        except Exception as e:
            st.error(f"Ocurrió un error: {e}")
