import re
import unicodedata
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ------------------------------------------------------------------
# 1. NORMALIZACIÓN DE TEXTO Y DISTANCIA GEOGRÁFICA
# ------------------------------------------------------------------
def normalizar_texto(texto):
    """Elimina tildes y estandariza abreviaturas de routes_3.txt y stops_2.txt."""
    s = str(texto).lower().strip()
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))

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
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2
    )
    return 2 * R * np.arcsin(np.sqrt(a))


# ------------------------------------------------------------------
# 2. CARGAR stops_2.txt Y routes_3.txt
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
df_routes["es_expreso"] = (
    (df_routes["componente"] == "Troncal")
    & (~df_routes["route_short_name"].str.fullmatch(r"\d{1,2}", na=False))
).astype(int)
df_routes["nombre_norm"] = df_routes["route_long_name"].apply(normalizar_texto)

df_routes_unicas = df_routes.drop_duplicates(
    subset=["route_short_name", "nombre_norm", "componente", "es_ciclovia"]
).reset_index(drop=True)


# ------------------------------------------------------------------
# 3. GENERAR PERFIL OPERATIVO NO ETIQUETADO (SOLO VARIABLES X)
# ------------------------------------------------------------------
def calcular_metricas_operativas(df, con_variabilidad=False):
    """Genera atributos operativos observables sin etiquetas de clase."""
    df = df.copy()
    n = len(df)
    ruido_vel = np.random.normal(0, 1.8, size=n) if con_variabilidad else 0.0
    ruido_esp = np.random.normal(0, 1.0, size=n) if con_variabilidad else 0.0
    ruido_ocu = np.random.normal(0, 5.0, size=n) if con_variabilidad else 0.0

    vel_base = df["componente"].map(
        {"Troncal": 22.0, "Dual": 19.0, "Cable": 18.0, "Alimentador": 15.0, "Zonal": 14.0}
    ) + df["es_expreso"] * 6.0

    esp_base = df["componente"].map(
        {"Troncal": 4.0, "Dual": 6.0, "Cable": 3.0, "Alimentador": 8.0, "Zonal": 11.0}
    )

    mixto = df["componente"].isin(["Zonal", "Alimentador"]).astype(int)
    dual = (df["componente"] == "Dual").astype(int)

    penalizacion = (
        df["es_hora_pico"] * (2.5 + 4.5 * mixto + 2.5 * dual)
        + df["lluvia"] * (1.0 + 3.0 * mixto + 1.5 * dual)
        - df["es_fin_semana"] * 2.5
    )

    df["velocidad_operativa_kmh"] = np.clip(vel_base - penalizacion + ruido_vel, 6.0, 38.0).round(1)
    df["espera_estimada_min"] = np.clip(
        esp_base + df["lluvia"] * 1.5 + df["es_hora_pico"] * 1.0 + ruido_esp, 2.0, 25.0
    ).round(1)
    df["indice_ocupacion"] = np.clip(
        25
        + (df["componente"] == "Troncal").astype(int) * 16
        + (df["componente"] == "Dual").astype(int) * 10
        + (df["componente"] == "Alimentador").astype(int) * 8
        + df["es_hora_pico"] * 35
        + df["lluvia"] * 10
        - df["es_fin_semana"] * 14
        + ruido_ocu,
        10.0,
        100.0,
    ).round(1)
    return df


np.random.seed(42)
n_muestras = 4000
df_ops = df_routes_unicas.sample(n=n_muestras, replace=True, random_state=42).reset_index(drop=True)
df_ops["distancia_km"] = np.round(np.random.uniform(2.0, 20.0, size=n_muestras), 2)
df_ops["hora"] = np.random.randint(5, 23, size=n_muestras)
df_ops["dia_semana"] = np.random.randint(0, 7, size=n_muestras)
df_ops["es_fin_semana"] = (df_ops["dia_semana"] >= 5).astype(int)
df_ops["es_hora_pico"] = (
    (df_ops["es_fin_semana"] == 0)
    & (
        ((df_ops["hora"] >= 6) & (df_ops["hora"] <= 9))
        | ((df_ops["hora"] >= 17) & (df_ops["hora"] <= 20))
    )
).astype(int)
df_ops["lluvia"] = np.random.choice([0, 1], size=n_muestras, p=[0.70, 0.30])
df_ops = calcular_metricas_operativas(df_ops, con_variabilidad=True)


# ------------------------------------------------------------------
# 4. ENTRENAR MODELOS NO SUPERVISADOS (K-MEANS, PCA, ISOLATION FOREST)
# ------------------------------------------------------------------
num_cols = [
    "distancia_km",
    "es_hora_pico",
    "lluvia",
    "es_expreso",
    "velocidad_operativa_kmh",
    "espera_estimada_min",
    "indice_ocupacion",
]
cat_cols = ["componente"]

preprocesador = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ]
)

X_ops = preprocesador.fit_transform(df_ops[num_cols + cat_cols])

# K-Means para descubrir 4 perfiles operativos naturales
kmeans_rutas = KMeans(n_clusters=4, random_state=42, n_init=10)
df_ops["cluster_id"] = kmeans_rutas.fit_predict(X_ops)
silueta_rutas = silhouette_score(X_ops, df_ops["cluster_id"])

# Nombrar automáticamente cada clúster según su eficiencia promedio (velocidad vs ocupación)
resumen_clusters = (
    df_ops.groupby("cluster_id")[["velocidad_operativa_kmh", "espera_estimada_min", "indice_ocupacion"]]
    .mean()
    .round(1)
)
resumen_clusters["score_eficiencia"] = (
    resumen_clusters["velocidad_operativa_kmh"] * 2.0
    - resumen_clusters["espera_estimada_min"] * 1.5
    - resumen_clusters["indice_ocupacion"] * 0.4
)
orden_clusters = resumen_clusters.sort_values("score_eficiencia", ascending=False).index.tolist()
nombres_perfiles = [
    "Perfil 1: Fluida / Alta Eficiencia",
    "Perfil 2: Operación Equilibrada",
    "Perfil 3: Alta Carga / Velocidad Media",
    "Perfil 4: Lenta / Alta Fricción",
]
mapa_perfiles = dict(zip(orden_clusters, nombres_perfiles))
df_ops["perfil_operativo"] = df_ops["cluster_id"].map(mapa_perfiles)

# Isolation Forest para detectar escenarios operativos atípicos
iso_rutas = IsolationForest(contamination=0.06, random_state=42)
df_ops["anomalia"] = np.where(iso_rutas.fit_predict(X_ops) == -1, "Atípica", "Normal")

# PCA para visualización 2D de los perfiles de rutas
pca_rutas = PCA(n_components=2, random_state=42)
coords_pca = pca_rutas.fit_transform(X_ops)
var_exp = pca_rutas.explained_variance_ratio_.sum() * 100

plt.figure(figsize=(8, 5))
sns.scatterplot(
    x=coords_pca[:, 0],
    y=coords_pca[:, 1],
    hue=df_ops["perfil_operativo"],
    palette="tab10",
    alpha=0.6,
    s=25,
)
plt.title(f"Perfiles Operativos de Rutas Descubiertos por K-Means (PCA {var_exp:.1f}% var.)")
plt.xlabel("Componente Principal 1")
plt.ylabel("Componente Principal 2")
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig("clusters_rutas_pca.png", dpi=150)
plt.close()

print(f"Rutas únicas cargadas: {len(df_routes_unicas)}")
print(f"Coeficiente de Silueta en perfiles de rutas (K=4): {silueta_rutas:.4f}")
print(f"Varianza explicada por PCA (2D): {var_exp:.2f}%")
print("\nCentroides promedio de los 4 perfiles descubiertos:")
resumen_clusters["perfil"] = resumen_clusters.index.map(mapa_perfiles)
print(
    resumen_clusters[["perfil", "velocidad_operativa_kmh", "espera_estimada_min", "indice_ocupacion"]]
    .sort_values("perfil")
    .to_string(index=False)
)
print()

# Escalador específico sobre métricas de desempeño para búsqueda con NearestNeighbors
cols_perf = ["velocidad_operativa_kmh", "espera_estimada_min", "indice_ocupacion"]
scaler_perf = StandardScaler()
scaler_perf.fit(df_ops[cols_perf].to_numpy())


# ------------------------------------------------------------------
# 5. RECOMENDADOR NO SUPERVISADO CON NEAREST NEIGHBORS
# ------------------------------------------------------------------
def obtener_coordenadas(nombre_punto):
    clave = normalizar_texto(nombre_punto)
    coincidencias = df_stops[df_stops["stop_norm"].str.contains(clave, na=False)]
    if coincidencias.empty:
        return None
    troncales = coincidencias[coincidencias["location_type"] == 1]
    fila = troncales.iloc[0] if not troncales.empty else coincidencias.iloc[0]
    return fila["stop_lat"], fila["stop_lon"], fila["stop_name"]


def recomendar_ruta_no_supervisada(
    destino,
    origen="Avenida Jimenez",
    hora=7,
    dia_semana=1,
    lluvia=1,
    prioridad="equilibrada",
    top_n=8,
):
    """
    Evalúa rutas hacia `destino` asignándolas a su clúster K-Means, verificando anomalías
    con Isolation Forest y ordenándolas por cercanía al punto ideal con NearestNeighbors.
    """
    dest_norm = normalizar_texto(destino)
    candidatas = df_routes_unicas[
        df_routes_unicas["nombre_norm"].str.contains(dest_norm, na=False)
    ].copy()

    if dia_semana != 6:
        candidatas = candidatas[candidatas["es_ciclovia"] == 0].copy()

    if candidatas.empty:
        print(f"No se encontraron rutas hacia '{destino}' en routes_3.txt.")
        return pd.DataFrame()

    coord_ori = obtener_coordenadas(origen)
    coord_dest = obtener_coordenadas(destino)
    if coord_ori and coord_dest:
        dist_km = max(round(haversine_km(coord_ori[0], coord_ori[1], coord_dest[0], coord_dest[1]), 2), 2.0)
        info_dist = f"{dist_km} km (desde {coord_ori[2]} hasta {coord_dest[2]})"
    else:
        dist_km = 10.0
        info_dist = f"{dist_km} km (estimada)"

    es_fin_semana = int(dia_semana >= 5)
    es_hora_pico = int((es_fin_semana == 0) and ((6 <= hora <= 9) or (17 <= hora <= 20)))

    candidatas["distancia_km"] = dist_km
    candidatas["hora"] = hora
    candidatas["dia_semana"] = dia_semana
    candidatas["es_fin_semana"] = es_fin_semana
    candidatas["es_hora_pico"] = es_hora_pico
    candidatas["lluvia"] = lluvia
    candidatas = calcular_metricas_operativas(candidatas, con_variabilidad=False)

    # 1) Asignar perfil K-Means y estado Isolation Forest
    X_cand = preprocesador.transform(candidatas[num_cols + cat_cols])
    candidatas["perfil_cluster"] = pd.Series(kmeans_rutas.predict(X_cand), index=candidatas.index).map(
        mapa_perfiles
    )
    candidatas["estado_anomalia"] = np.where(iso_rutas.predict(X_cand) == -1, "Atípica", "Normal")

    # 2) Ranking mediante NearestNeighbors frente al vector operativo ideal
    X_perf_cand = scaler_perf.transform(candidatas[cols_perf].to_numpy())
    if prioridad == "rapida":
        # Prioriza máxima velocidad y mínima espera, tolerando mayor ocupación
        vector_ideal = np.array([[3.2, -1.8, 0.2]])
    else:
        # Busca equilibrio entre velocidad alta, espera baja y menor ocupación
        vector_ideal = np.array([[2.2, -1.5, -1.8]])

    n_vecinos = min(top_n, len(candidatas))
    nn = NearestNeighbors(n_neighbors=n_vecinos, metric="euclidean")
    nn.fit(X_perf_cand)
    distancias, indices = nn.kneighbors(vector_ideal)

    ranking = candidatas.iloc[indices[0]].copy()
    ranking["dist_al_ideal"] = distancias[0].round(3)

    print(f"=== EVALUACIÓN NO SUPERVISADA DE RUTAS HACIA: {destino.upper()} ===")
    print(f"Distancia: {info_dist} | Hora: {hora}:00 | Lluvia: {'Sí' if lluvia else 'No'} | Modo: {prioridad}\n")

    cols_mostrar = [
        "route_short_name",
        "componente",
        "route_long_name",
        "velocidad_operativa_kmh",
        "espera_estimada_min",
        "indice_ocupacion",
        "perfil_cluster",
        "estado_anomalia",
        "dist_al_ideal",
    ]
    print(ranking[cols_mostrar].to_string(index=False))
    print()
    return ranking


# ------------------------------------------------------------------
# 6. PRUEBAS DE CONSULTA
# ------------------------------------------------------------------
recomendar_ruta_no_supervisada(
    destino="Portal Eldorado",
    origen="Avenida Jimenez",
    hora=7,
    dia_semana=1,
    lluvia=1,
    prioridad="equilibrada",
)

recomendar_ruta_no_supervisada(
    destino="Portal Américas",
    origen="Portal Norte",
    hora=14,
    dia_semana=3,
    lluvia=0,
    prioridad="rapida",
)