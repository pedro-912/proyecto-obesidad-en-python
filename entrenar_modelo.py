import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import joblib

# Leer datos
df = pd.read_csv("datos_obesidad.csv")

# Eliminar filas que contengan valores NaN en cualquier columna relevante
df = df.dropna(subset=["Genero", "Actividad_Fisica:", "Edad", "Altura", "Peso", "Obesidad"])

# Variables independientes y objetivo
X = df[["Edad", "Altura", "Peso"]]
X = pd.get_dummies(df[["Genero", "Actividad_Fisica:"]]).join(X)
y = df["Obesidad"]

# Crear pipeline
modelo = Pipeline([
    ('escalador', StandardScaler()),
    ('clasificador', LogisticRegression(max_iter=1000))
])

# Entrenar
modelo.fit(X, y)

# Guardar modelo
joblib.dump(modelo, "modelo_obesidad.pkl")
# Guardar columnas usadas para entrenamiento
joblib.dump(X.columns.tolist(), "columnas_entrenamiento.pkl")
