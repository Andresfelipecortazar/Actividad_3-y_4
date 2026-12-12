import pandas as pd
import numpy as np

# 1. Cargar y limpiar el archivo adjunto stops_2.txt
df_stops = pd.read_csv('stops_2.txt', on_bad_lines='skip')

# Convertir coordenadas y tipo de ubicación, descartando filas truncadas o incompletas
df_stops['stop_lat'] = pd.to_numeric(df_stops['stop_lat'], errors='coerce')
df_stops['stop_lon'] = pd.to_numeric(df_stops['stop_lon'], errors='coerce')
df_stops['location_type'] = pd.to_numeric(df_stops['location_type'], errors='coerce')
df_stops = df_stops.dropna(subset=['stop_lat', 'stop_lon', 'location_type', 'stop_name']).copy()
df_stops['location_type'] = df_stops['location_type'].astype(int)

# 2. Ingeniería de características a partir de los datos reales GTFS
def haversine_km(lat1, lon1, lat2=4.602965, lon2=-74.079034):
    """Calcula la distancia en km desde cada parada hasta Av. Jiménez (centro)."""
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2)**2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2)**2
    return 2 * R * np.arcsin(np.sqrt(a))

def extraer_zona(row):
    if row['location_type'] == 1:
        return 'TRONCAL'
    code = str(row['stop_code'])
    if '_TM' in code and len(code) >= 5:
        return 'ZONA_' + code.split('_TM')[0][-2:]
    return 'ZONA_OTRA'

df_stops['es_portal'] = df_stops['stop_name'].str.contains('Portal', case=False, na=False).astype(int)
df_stops['distancia_centro_km'] = haversine_km(df_stops['stop_lat'], df_stops['stop_lon']).round(2)
df_stops['zona_operativa'] = df_stops.apply(extraer_zona, axis=1)

# 3. Generar muestra operacional etiquetada (3,000 registros)
np.random.seed(42)
n_muestras = 3000
df_dataset = df_stops.sample(n=n_muestras, replace=True, random_state=42).reset_index(drop=True)

df_dataset['hora'] = np.random.randint(5, 23, size=n_muestras)        # Operación de 5:00 a 22:00
df_dataset['dia_semana'] = np.random.randint(0, 7, size=n_muestras)   # 0=Lun ... 6=Dom
df_dataset['es_fin_semana'] = (df_dataset['dia_semana'] >= 5).astype(int)
df_dataset['es_hora_pico'] = (
    (df_dataset['es_fin_semana'] == 0) &
    (((df_dataset['hora'] >= 6) & (df_dataset['hora'] <= 9)) |
     ((df_dataset['hora'] >= 17) & (df_dataset['hora'] <= 20)))
).astype(int)
df_dataset['lluvia'] = np.random.choice([0, 1], size=n_muestras, p=[0.70, 0.30])

# Simular nivel de ocupación (%) y asignar etiqueta supervisada
indice_carga = (
    22
    + df_dataset['location_type'] * 18
    + df_dataset['es_portal'] * 14
    + df_dataset['es_hora_pico'] * 34
    - df_dataset['es_fin_semana'] * 15
    + df_dataset['lluvia'] * 12
    + np.clip(10 - df_dataset['distancia_centro_km'] * 0.6, 0, 10)
    + np.random.normal(0, 6, size=n_muestras)
)
ocupacion_pct = np.clip(indice_carga, 5, 100)

df_dataset['nivel_congestion'] = pd.cut(
    ocupacion_pct,
    bins=[0, 45, 75, 101],
    labels=['Baja', 'Media', 'Alta']
)

# Seleccionar columnas finales y exportar CSV
cols_finales = [
    'stop_id', 'stop_name', 'location_type', 'es_portal', 'stop_lat', 'stop_lon',
    'distancia_centro_km', 'zona_operativa', 'hora', 'dia_semana',
    'es_fin_semana', 'es_hora_pico', 'lluvia', 'nivel_congestion'
]
df_dataset = df_dataset[cols_finales]
df_dataset.to_csv('dataset_transporte_supervisado.csv', index=False)

print("Dataset creado con éxito. Dimensiones:", df_dataset.shape)
print("\nDistribución de la variable objetivo:")
print(df_dataset['nivel_congestion'].value_counts())