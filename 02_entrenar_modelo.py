import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Cargar el dataset generado
df = pd.read_csv('dataset_transporte_supervisado.csv')

num_cols = [
    'location_type', 'es_portal', 'stop_lat', 'stop_lon',
    'distancia_centro_km', 'hora', 'dia_semana',
    'es_fin_semana', 'es_hora_pico', 'lluvia'
]
cat_cols = ['zona_operativa']

X = df[num_cols + cat_cols]
y = df['nivel_congestion']

# 2. Dividir en entrenamiento (80%) y prueba (20%) manteniendo proporción de clases
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 3. Construir el pipeline de preprocesamiento + modelo supervisado
preprocesador = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)
    ]
)

modelo = Pipeline(steps=[
    ('preprocesador', preprocesador),
    ('clasificador', RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        random_state=42,
        class_weight='balanced'
    ))
])

# 4. Entrenar y evaluar el modelo
modelo.fit(X_train, y_train)
y_pred = modelo.predict(X_test)

print(f"Exactitud (Accuracy) en prueba: {accuracy_score(y_test, y_pred):.4f}\n")
print("Reporte de clasificación:")
print(classification_report(y_test, y_pred))

# 5. Gráfica 1: Matriz de confusión
clases = ['Baja', 'Media', 'Alta']
cm = confusion_matrix(y_test, y_pred, labels=clases)

plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=clases, yticklabels=clases)
plt.title('Matriz de Confusión - Predicción de Congestión SITP')
plt.xlabel('Predicción')
plt.ylabel('Valor Real')
plt.tight_layout()
plt.savefig('matriz_confusion.png', dpi=150)
plt.show()

# 6. Gráfica 2: Importancia de variables
ohe_cols = modelo.named_steps['preprocesador'].named_transformers_['cat'].get_feature_names_out(cat_cols)
nombres_features = num_cols + list(ohe_cols)
importancias = pd.Series(
    modelo.named_steps['clasificador'].feature_importances_,
    index=nombres_features
).sort_values(ascending=False).head(8)

plt.figure(figsize=(8, 4))
importancias.sort_values().plot(kind='barh', color='#1f77b4')
plt.title('Top 8 Variables Más Influyentes en la Congestión')
plt.xlabel('Importancia relativa')
plt.tight_layout()
plt.savefig('importancia_variables.png', dpi=150)
plt.show()

# 7. Prueba de predicción en un escenario puntual (Portal Américas, martes 7:00 AM con lluvia)
nuevo_escenario = pd.DataFrame([{
    'location_type': 1,
    'es_portal': 1,
    'stop_lat': 4.629569,
    'stop_lon': -74.173221,
    'distancia_centro_km': 10.85,
    'hora': 7,
    'dia_semana': 1,
    'es_fin_semana': 0,
    'es_hora_pico': 1,
    'lluvia': 1,
    'zona_operativa': 'TRONCAL'
}])

prediccion = modelo.predict(nuevo_escenario)[0]
probabilidades = dict(zip(modelo.classes_, modelo.predict_proba(nuevo_escenario)[0].round(3)))
print(f"\nPredicción para Portal Américas (Martes 7:00 AM, lluvia): {prediccion}")
print("Probabilidades por clase:", probabilidades)