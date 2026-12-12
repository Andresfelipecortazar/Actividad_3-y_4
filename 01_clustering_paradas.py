import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


# 1. Cargar y limpiar stops_2.txt (sin variable objetivo)
df_stops = pd.read_csv("stops_2.txt", on_bad_lines="skip")
df_stops["stop_lat"] = pd.to_numeric(df_stops["stop_lat"], errors="coerce")
df_stops["stop_lon"] = pd.to_numeric(df_stops["stop_lon"], errors="coerce")
df_stops["location_type"] = pd.to_numeric(df_stops["location_type"], errors="coerce")
df_stops = df_stops.dropna(subset=["stop_lat", "stop_lon", "location_type", "stop_name"]).copy()
df_stops["location_type"] = df_stops["location_type"].astype(int)


# 2. Ingeniería de características geográficas y de infraestructura
def haversine_km(lat1, lon1, lat2=4.602965, lon2=-74.079034):
    """Distancia en km desde cada parada hasta Av. Jiménez (centro)."""
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2
    )
    return 2 * R * np.arcsin(np.sqrt(a))


df_stops["es_portal"] = df_stops["stop_name"].str.contains("Portal", case=False, na=False).astype(int)
df_stops["distancia_centro_km"] = haversine_km(df_stops["stop_lat"], df_stops["stop_lon"]).round(2)

features_paradas = ["stop_lat", "stop_lon", "location_type", "es_portal", "distancia_centro_km"]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_stops[features_paradas].to_numpy())


# 3. Evaluar número óptimo de clústeres (Método del Codo y Silueta)
rango_k = range(2, 9)
inercias = []
siluetas = []

for k in rango_k:
    km_temp = KMeans(n_clusters=k, random_state=42, n_init=10)
    etiquetas_temp = km_temp.fit_predict(X_scaled)
    inercias.append(km_temp.inertia_)
    siluetas.append(silhouette_score(X_scaled, etiquetas_temp))

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(list(rango_k), inercias, marker="o", color="#1f77b4")
axes[0].set_title("Método del Codo (Inercia)")
axes[0].set_xlabel("Número de clústeres (K)")
axes[0].set_ylabel("Inercia")

axes[1].plot(list(rango_k), siluetas, marker="s", color="#2ca02c")
axes[1].set_title("Coeficiente de Silueta por K")
axes[1].set_xlabel("Número de clústeres (K)")
axes[1].set_ylabel("Silhouette Score")

plt.tight_layout()
plt.savefig("metodo_codo_silueta.png", dpi=150)
plt.close()


# 4. Entrenar K-Means definitivo (K=4) e Isolation Forest
k_optimo = 4
kmeans = KMeans(n_clusters=k_optimo, random_state=42, n_init=10)
df_stops["cluster"] = kmeans.fit_predict(X_scaled)
score_silueta = silhouette_score(X_scaled, df_stops["cluster"])

iso_forest = IsolationForest(contamination=0.05, random_state=42)
df_stops["es_anomalia"] = (iso_forest.fit_predict(X_scaled) == -1).astype(int)

print(f"Paradas analizadas: {len(df_stops)}")
print(f"Coeficiente de Silueta (K={k_optimo}): {score_silueta:.4f}")
print(f"Paradas atípicas detectadas por Isolation Forest: {df_stops['es_anomalia'].sum()}\n")

print("Resumen promedio por clúster descubierto:")
print(
    df_stops.groupby("cluster")[["location_type", "es_portal", "distancia_centro_km"]]
    .mean()
    .round(2)
)
print("\nEjemplos de paradas detectadas como anomalías (infraestructura o ubicación extrema):")
print(
    df_stops[df_stops["es_anomalia"] == 1][["stop_name", "location_type", "distancia_centro_km"]]
    .head(8)
    .to_string(index=False)
)


# 5. Visualización con PCA (2 componentes principales)
pca = PCA(n_components=2, random_state=42)
coords_pca = pca.fit_transform(X_scaled)
var_exp = pca.explained_variance_ratio_.sum() * 100
print(f"\nVarianza explicada acumulada por PCA (2D): {var_exp:.2f}%")

plt.figure(figsize=(7, 5))
sns.scatterplot(
    x=coords_pca[:, 0],
    y=coords_pca[:, 1],
    hue=df_stops["cluster"],
    style=df_stops["es_anomalia"],
    palette="viridis",
    s=45,
)
plt.title(f"Clústeres de Paradas SITP en 2D (PCA - {var_exp:.1f}% varianza)")
plt.xlabel("Componente Principal 1")
plt.ylabel("Componente Principal 2")
plt.tight_layout()
plt.savefig("clusters_paradas_pca.png", dpi=150)
plt.close()


# 6. Mapa geográfico de clústeres (longitud vs latitud)
plt.figure(figsize=(7, 6))
sns.scatterplot(
    data=df_stops,
    x="stop_lon",
    y="stop_lat",
    hue="cluster",
    style="es_anomalia",
    palette="Set2",
    s=35,
)
plt.title("Distribución Geográfica de Clústeres y Anomalías (stops_2.txt)")
plt.xlabel("Longitud")
plt.ylabel("Latitud")
plt.tight_layout()
plt.savefig("mapa_clusters_paradas.png", dpi=150)
plt.close()

df_stops.to_csv("paradas_segmentadas_no_supervisado.csv", index=False)
print("Archivo exportado: paradas_segmentadas_no_supervisado.csv")