import re
import unicodedata
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ------------------------------------------------------------------
# 1. FUNCIONES DE LIMPIEZA Y NORMALIZACIÓN DE TEXTO
# ------------------------------------------------------------------
def normalizar_texto(texto):
    """Elimina tildes y unifica abreviaturas reales de routes_3.txt y stops_2.txt."""
    s = str(texto).lower().strip()
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))

    # Corregir abreviaturas y errores tipográficos presentes en routes_3.txt
    reemplazos = [
        (r"\bp\.?\s*eldorado\b|\bpeldorado\b|\bportal\s+el\s+dorado\b", "portal eldorado"),
        (r"\bp\.?\s*suba\b", "portal suba"),
        (r"\bp\.?\s*norte\b", "portal norte"),
        (r"\bp\.?\s*sur\b|\bporta\s+sur\b", "portal sur"),
        (r"\bp\.?\s*usme\b", "portal usme"),
        (r"\bp\.?\s*tunal\b", "portal tunal"),
        (r"\bp\.?\s*80\b|\bportal\s+calle\s+80\b", "portal 80"),
        (r"\bp\.?\s*20\s+de\s+julio\b", "portal 20 de julio"),
        (r"\bp\.?\s*ameri?ci?as\b|\bportal\s+amercias\b", "portal americas"),
        (r"\best\.?\s+", "estacion "),
    ]
    for patron, reemplazo in reemplazos:
        s = re.sub(patron, reemplazo, s)

    return re.sub(r"\s+", " ", s).strip()


def haversine_km(lat1, lon1, lat2, lon2):
    """Distancia geográfica en kilómetros entre dos coordenadas."""
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2
    )
    return 2 * R * np.arcsin(np.sqrt(a))


# ------------------------------------------------------------------
# 2. CARGAR Y PROCESAR stops_2.txt Y routes_3.txt
# ------------------------------------------------------------------
df_stops = pd.read_csv("stops_2.txt", on_bad_lines="skip")
df_stops["stop_lat"] = pd.to_numeric(df_stops["stop_lat"], errors="coerce")
df_stops["stop_lon"] = pd.to_numeric(df_stops["stop_lon"], errors="coerce")
df_stops = df_stops.dropna(subset=["stop_lat", "stop_lon", "stop_name"]).copy()
df_stops["stop_norm"] = df_stops["stop_name"].apply(normalizar_texto)

df_routes = pd.read_csv(
    "routes_3.txt",
    dtype={"route_id": str, "route_short_name": str, "route_long_name": str},
)

mapa_componente = {
    1: "Troncal",
    2: "Alimentador",
    3: "Zonal",
    4: "Zonal",
    5: "Zonal",
    6: "Dual",
    7: "Cable",
}

df_routes["componente"] = df_routes["agency_id"].map(mapa_componente).fillna("Zonal")
df_routes["es_ciclovia"] = (
    df_routes["route_long_name"].str.contains("ciclov", case=False, na=False).astype(int)
)
df_routes["es_festivo"] = (
    df_routes["route_long_name"].str.contains("festivo", case=False, na=False).astype(int)
)
# En Troncal, las rutas 1-8 son "Ruta Fácil" (paran en todas); las alfanuméricas son expresas
df_routes["es_expreso"] = (
    (df_routes["componente"] == "Troncal")
    & (~df_routes["route_short_name"].str.fullmatch(r"\d{1,2}", na=False))
).astype(int)
df_routes["nombre_norm"] = df_routes["route_long_name"].apply(normalizar_texto)

# Eliminar variantes duplicadas con mismo código, destino y condición
df_routes_unicas = df_routes.drop_duplicates(
    subset=["route_short_name", "nombre_norm", "componente", "es_ciclovia"]
).reset_index(drop=True)

print(f"Paradas cargadas: {len(df_stops)} | Rutas únicas procesadas: {len(df_routes_unicas)}")


# ------------------------------------------------------------------
# 3. CONSTRUIR DATASET SUPERVISADO DE RUTAS (CONGESTIÓN + TIEMPO)
# ------------------------------------------------------------------
np.random.seed(42)
n_muestras = 5000
df_train = df_routes_unicas.sample(n=n_muestras, replace=True, random_state=42).reset_index(drop=True)

df_train["distancia_km"] = np.round(np.random.uniform(2.0, 20.0, size=n_muestras), 2)
df_train["hora"] = np.random.randint(5, 23, size=n_muestras)
df_train["dia_semana"] = np.random.randint(0, 7, size=n_muestras)  # 0=Lun ... 6=Dom
df_train["es_fin_semana"] = (df_train["dia_semana"] >= 5).astype(int)
df_train["es_hora_pico"] = (
    (df_train["es_fin_semana"] == 0)
    & (
        ((df_train["hora"] >= 6) & (df_train["hora"] <= 9))
        | ((df_train["hora"] >= 17) & (df_train["hora"] <= 20))
    )
).astype(int)
df_train["lluvia"] = np.random.choice([0, 1], size=n_muestras, p=[0.70, 0.30])

# Velocidad base (km/h) y tiempo de espera (min) por tipo de servicio
vel_base = df_train["componente"].map(
    {"Troncal": 22.0, "Dual": 19.0, "Cable": 18.0, "Alimentador": 15.0, "Zonal": 14.0}
) + df_train["es_expreso"] * 6.0

espera_base = df_train["componente"].map(
    {"Troncal": 4.0, "Dual": 6.0, "Cable": 3.0, "Alimentador": 8.0, "Zonal": 11.0}
)

# El tráfico mixto (Zonal/Alimentador) sufre más en hora pico y lluvia que Troncal/Cable
en_trafico_mixto = df_train["componente"].isin(["Zonal", "Alimentador"]).astype(int)
es_dual = (df_train["componente"] == "Dual").astype(int)

penalizacion_vel = (
    df_train["es_hora_pico"] * (2.5 + 4.5 * en_trafico_mixto + 2.5 * es_dual)
    + df_train["lluvia"] * (1.0 + 3.0 * en_trafico_mixto + 1.5 * es_dual)
    - df_train["es_fin_semana"] * 2.5
)
velocidad_efectiva = np.clip(vel_base - penalizacion_vel, 6.0, 38.0)

df_train["tiempo_viaje_min"] = np.round(
    np.clip(
        espera_base
        + (df_train["distancia_km"] / velocidad_efectiva) * 60.0
        + df_train["lluvia"] * 2.5
        + np.random.normal(0, 3.0, size=n_muestras),
        5.0,
        150.0,
    ),
    1,
)

# Nivel de congestión (Troncal suele llenarse más en hora pico)
carga = (
    25
    + (df_train["componente"] == "Troncal").astype(int) * 16
    + (df_train["componente"] == "Dual").astype(int) * 10
    + (df_train["componente"] == "Alimentador").astype(int) * 8
    + df_train["es_hora_pico"] * 35
    + df_train["lluvia"] * 10
    - df_train["es_fin_semana"] * 14
    + np.random.normal(0, 6.0, size=n_muestras)
)
df_train["nivel_congestion"] = pd.cut(
    np.clip(carga, 5, 100), bins=[0, 45, 75, 101], labels=["Baja", "Media", "Alta"]
)


# ------------------------------------------------------------------
# 4. ENTRENAR LOS DOS MODELOS SUPERVISADOS
# ------------------------------------------------------------------
num_cols = [
    "distancia_km",
    "hora",
    "dia_semana",
    "es_fin_semana",
    "es_hora_pico",
    "lluvia",
    "es_expreso",
    "es_ciclovia",
]
cat_cols = ["componente"]

X = df_train[num_cols + cat_cols]
y_congestion = df_train["nivel_congestion"]
y_tiempo = df_train["tiempo_viaje_min"]

X_tr, X_te, y_c_tr, y_c_te, y_t_tr, y_t_te = train_test_split(
    X, y_congestion, y_tiempo, test_size=0.20, random_state=42, stratify=y_congestion
)


def crear_preprocesador():
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )


modelo_congestion = Pipeline(
    steps=[
        ("prep", crear_preprocesador()),
        ("clf", RandomForestClassifier(n_estimators=150, max_depth=12, random_state=42)),
    ]
)

modelo_tiempo = Pipeline(
    steps=[
        ("prep", crear_preprocesador()),
        ("reg", RandomForestRegressor(n_estimators=150, max_depth=12, random_state=42)),
    ]
)

modelo_congestion.fit(X_tr, y_c_tr)
modelo_tiempo.fit(X_tr, y_t_tr)

print(
    f"Exactitud modelo congestión: {accuracy_score(y_c_te, modelo_congestion.predict(X_te)):.3f}"
)
print(
    f"Error medio absoluto (MAE) tiempo de viaje: "
    f"{mean_absolute_error(y_t_te, modelo_tiempo.predict(X_te)):.2f} min\n"
)


# ------------------------------------------------------------------
# 5. MOTOR DE EVALUACIÓN Y RECOMENDACIÓN DE RUTAS
# ------------------------------------------------------------------
def obtener_coordenadas(nombre_punto):
    """Busca las coordenadas aproximadas de un punto en stops_2.txt."""
    clave = normalizar_texto(nombre_punto)
    coincidencias = df_stops[df_stops["stop_norm"].str.contains(clave, na=False)]
    if coincidencias.empty:
        return None
    # Priorizar estaciones troncales (location_type == 1) si existen
    troncales = coincidencias[coincidencias["location_type"] == 1]
    fila = troncales.iloc[0] if not troncales.empty else coincidencias.iloc[0]
    return fila["stop_lat"], fila["stop_lon"], fila["stop_name"]


def recomendar_ruta(
    destino,
    origen="Avenida Jimenez",
    hora=7,
    dia_semana=1,
    lluvia=1,
    prioridad="equilibrada",
    top_n=8,
):
    """
    Evalúa todas las rutas de routes_3.txt que llegan a `destino` y recomienda las mejores.
    prioridad: 'rapida' (minimiza tiempo) o 'equilibrada' (balancea tiempo y congestión).
    """
    dest_norm = normalizar_texto(destino)
    candidatas = df_routes_unicas[
        df_routes_unicas["nombre_norm"].str.contains(dest_norm, na=False)
    ].copy()

    # Filtrar variantes de Ciclovía (solo operan los domingos: dia_semana == 6)
    if dia_semana != 6:
        candidatas = candidatas[candidatas["es_ciclovia"] == 0].copy()

    if candidatas.empty:
        print(f"No se encontraron rutas hacia '{destino}' en routes_3.txt.")
        return pd.DataFrame()

    # Calcular distancia real usando stops_2.txt (si ambos puntos existen en el archivo)
    coord_ori = obtener_coordenadas(origen)
    coord_dest = obtener_coordenadas(destino)
    if coord_ori and coord_dest:
        dist_km = round(haversine_km(coord_ori[0], coord_ori[1], coord_dest[0], coord_dest[1]), 2)
        dist_km = max(dist_km, 2.0)  # Mínimo operativo de 2 km
        info_dist = f"{dist_km} km (desde {coord_ori[2]} hasta {coord_dest[2]})"
    else:
        dist_km = 10.0
        info_dist = f"{dist_km} km (distancia estimada por defecto)"

    es_fin_semana = int(dia_semana >= 5)
    es_hora_pico = int((es_fin_semana == 0) and ((6 <= hora <= 9) or (17 <= hora <= 20)))

    candidatas["distancia_km"] = dist_km
    candidatas["hora"] = hora
    candidatas["dia_semana"] = dia_semana
    candidatas["es_fin_semana"] = es_fin_semana
    candidatas["es_hora_pico"] = es_hora_pico
    candidatas["lluvia"] = lluvia

    X_eval = candidatas[num_cols + cat_cols]

    # Predicciones del modelo
    candidatas["congestion_pred"] = modelo_congestion.predict(X_eval)
    idx_alta = list(modelo_congestion.classes_).index("Alta")
    candidatas["prob_alta_pct"] = (
        modelo_congestion.predict_proba(X_eval)[:, idx_alta] * 100
    ).round(1)
    candidatas["tiempo_est_min"] = modelo_tiempo.predict(X_eval).round(1)

    # Índice de decisión (menor puntaje = mejor opción)
    peso_congestion = 0.05 if prioridad == "rapida" else 0.25
    candidatas["indice_costo"] = (
        candidatas["tiempo_est_min"] + candidatas["prob_alta_pct"] * peso_congestion
    ).round(2)

    ranking = candidatas.sort_values(
        by=["indice_costo", "tiempo_est_min"]
    ).head(top_n)

    print(f"=== RECOMENDACIÓN DE RUTAS HACIA: {destino.upper()} ===")
    print(f"Distancia: {info_dist} | Hora: {hora}:00 | Lluvia: {'Sí' if lluvia else 'No'} | Modo: {prioridad}\n")

    cols_mostrar = [
        "route_short_name",
        "componente",
        "route_long_name",
        "tiempo_est_min",
        "congestion_pred",
        "prob_alta_pct",
    ]
    print(ranking[cols_mostrar].to_string(index=False))
    print()
    return ranking


# ------------------------------------------------------------------
# 6. PRUEBAS DE CONSULTA
# ------------------------------------------------------------------
# Ejemplo 1: Hora pico martes 7:00 AM con lluvia hacia Portal Eldorado
recomendar_ruta(
    destino="Portal Eldorado",
    origen="Avenida Jimenez",
    hora=7,
    dia_semana=1,
    lluvia=1,
    prioridad="equilibrada",
)

# Ejemplo 2: Hora valle jueves 2:00 PM sin lluvia hacia Portal Américas
recomendar_ruta(
    destino="Portal Américas",
    origen="Portal Norte",
    hora=14,
    dia_semana=3,
    lluvia=0,
    prioridad="rapida",
)