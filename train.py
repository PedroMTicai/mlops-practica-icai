import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib
import mlflow
import mlflow.sklearn
import matplotlib
matplotlib.use("Agg")  # dibuja sin pantalla (necesario en GitHub Actions)
import matplotlib.pyplot as plt
import seaborn as sns

# El servidor MLflow se lee de una variable de entorno (Dagshub o local)
tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
mlflow.set_tracking_uri(tracking_uri)

# Cargar el dataset versionado con DVC
try:
    iris = pd.read_csv('data/iris_dataset.csv')
except FileNotFoundError:
    print("Error: El archivo 'data/iris_dataset.csv' no fue encontrado.")

X = iris.drop('target', axis=1)
y = iris['target']

with mlflow.start_run():
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    joblib.dump(model, 'model.pkl')
    mlflow.sklearn.log_model(model, name="random-forest-model", skops_trusted_types=["sklearn.tree._tree.Tree"])
    mlflow.log_param("n_estimators", 100)
    mlflow.log_metric("accuracy", accuracy)

    print(f"Modelo entrenado y precisión: {accuracy:.4f}")
    print("Experimento registrado con MLflow.")

    # --- Sección de Reporte para CML ---
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Matriz de Confusión')
    plt.xlabel('Predicciones')
    plt.ylabel('Valores Reales')
    plt.savefig('confusion_matrix.png')
    print("Matriz de confusión guardada como 'confusion_matrix.png'")

    # Subir la imagen a MLflow como artifact
    mlflow.log_artifact("confusion_matrix.png")
