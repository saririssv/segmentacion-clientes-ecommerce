# %% 1. Bibliotecas y configuración
from pathlib import Path
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np
import pandas as pd
import matplotlib
try:
    from IPython import get_ipython
    EN_NOTEBOOK = get_ipython() is not None
except ImportError:
    EN_NOTEBOOK = False
if not EN_NOTEBOOK:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

SEMILLA = 42
rng = np.random.default_rng(SEMILLA)
BASE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DATA, FIGURAS = BASE / "data", BASE / "figuras"
DATA.mkdir(exist_ok=True, parents=True)
FIGURAS.mkdir(exist_ok=True, parents=True)
sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 180)

def guardar_tabla(tabla, nombre, indice=False):
    tabla.to_csv(DATA / (nombre + ".csv"), index=indice, encoding="utf-8-sig")

def guardar_figura(fig, nombre):
    fig.savefig(FIGURAS / (nombre + ".png"), dpi=180, bbox_inches="tight")
    if EN_NOTEBOOK:
        plt.show()
    plt.close(fig)

def titulo(texto):
    print("\n" + "=" * 65 + "\n" + texto + "\n" + "=" * 65)

# %% 2. Generación del dataset de 420 clientes
# El identificador y el arquetipo de generación NO se usan para agrupar.
VARIABLES = [
    "frecuencia_compras_mes", "ticket_promedio_usd", "dias_desde_ultima_compra",
    "num_categorias_distintas", "porcentaje_compras_con_descuento",
    "num_devoluciones_año", "horas_navegacion_semana", "num_reviews_escritos",
    "tasa_abandono_carrito"
]
CORTOS = ["Frecuencia", "Ticket (USD)", "Recencia (días)", "Categorías",
          "Descuentos", "Devoluciones", "Navegación (h)", "Reseñas", "Abandono"]
MINIMOS = np.array([.5, 5, 1, 1, 0, 0, .5, 0, 0])
MAXIMOS = np.array([20, 500, 365, 15, 1, 10, 30, 50, 1])
ENTERAS = [2, 3, 5, 7]
# Medias de cuatro arquetipos; el orden coincide con VARIABLES.
ARQUETIPOS = {
    "Premium": [5, 260, 35, 5, .20, 1, 6, 9, .22],
    "Cazador de ofertas": [4, 48, 55, 5, .78, 2, 13, 6, .48],
    "Frecuente": [13, 105, 12, 10, .35, 2, 11, 26, .18],
    "Ocasional": [1.7, 75, 205, 2.5, .35, .7, 3.5, 2, .72]
}
DESVIACIONES = np.array([2.3, 45, 33, 2, .16, 1, 3, 5.5, .14])
filas = []
for perfil, medias in ARQUETIPOS.items():
    # 102 clientes por perfil, con ruido para que los grupos se solapen.
    valores = rng.normal(medias, DESVIACIONES, size=(102, 9))
    # Más actividad: más compras, categorías y reseñas, y menor recencia.
    actividad = rng.normal(0, 1, 102)
    valores[:, 0] += actividad
    valores[:, 2] -= 12 * actividad
    valores[:, 3] += .8 * actividad
    valores[:, 6] += actividad
    valores[:, 7] += 2.5 * actividad
    valores[:, 8] -= .05 * actividad
    filas.append(valores)

# 12 clientes con hábitos poco habituales: muchas devoluciones y navegación,
# alto abandono y baja frecuencia. Se mezclan sin etiquetas de anomalía.
filas.append(rng.normal([1.4, 155, 90, 4, .50, 9, 27, 3, .91],
                       [.6, 35, 22, 1, .10, .6, 1.5, 2, .04], size=(12, 9)))
datos = np.clip(np.vstack(filas), MINIMOS, MAXIMOS)
datos = datos[rng.permutation(len(datos))]
for j in ENTERAS:
    datos[:, j] = np.rint(datos[:, j])
df_original = pd.DataFrame(datos, columns=VARIABLES).round(3)
for j in ENTERAS:
    df_original[VARIABLES[j]] = df_original[VARIABLES[j]].astype(int)
df_original.insert(0, "cliente_id", [f"C{i:04d}" for i in range(1, len(df_original) + 1)])
guardar_tabla(df_original, "dataset_clientes_original")
guardar_tabla(pd.DataFrame(ARQUETIPOS, index=VARIABLES).T, "arquetipos_diseno", indice=True)
titulo("DATASET GENERADO")
print(f"NumPy: {np.__version__} | pandas: {pd.__version__} | scikit-learn: {sklearn.__version__}")
print("Semilla:", SEMILLA, "| Dimensiones:", df_original.shape)
print("Valores faltantes:", df_original.isna().sum().sum())
print("IDs duplicados:", df_original["cliente_id"].duplicated().sum())
print("102 clientes por cada uno de los 4 arquetipos; 12 de comportamiento poco habitual.")
print(df_original.head().to_string(index=False))

# %% 3. Análisis exploratorio y tratamiento de valores extremos
df = df_original.copy()
# Cercas exteriores de Tukey: Q1 - 3*IQR y Q3 + 3*IQR.
# Solo se limitan extremos univariados, sin eliminar clientes.
registro = []
for j, variable in enumerate(VARIABLES):
    q1, q3 = df[variable].quantile([.25, .75])
    iqr = q3 - q1
    inferior = max(MINIMOS[j], q1 - 3 * iqr)
    superior = min(MAXIMOS[j], q3 + 3 * iqr)
    if j in ENTERAS:
        inferior, superior = np.ceil(inferior), np.floor(superior)
    mascara = (df[variable] < inferior) | (df[variable] > superior)
    registro.append([variable, q1, q3, iqr, inferior, superior, int(mascara.sum())])
    df[variable] = df[variable].clip(inferior, superior)
    if j in ENTERAS:
        df[variable] = df[variable].astype(int)

extremos = pd.DataFrame(registro, columns=["Variable", "Q1", "Q3", "IQR",
                         "Limite_inferior", "Limite_superior", "Extremos"])
assert df["cliente_id"].is_unique and not df.isna().any().any()
assert (df[VARIABLES].to_numpy() >= MINIMOS).all()
assert (df[VARIABLES].to_numpy() <= MAXIMOS).all()
guardar_tabla(extremos, "tratamiento_extremos")
guardar_tabla(df, "dataset_clientes_limpio")
estadisticas = df[VARIABLES].describe().T
guardar_tabla(estadisticas, "estadisticas_descriptivas", indice=True)
titulo("ANÁLISIS EXPLORATORIO")
print(extremos.round(3).to_string(index=False))
print("Clientes con algún extremo ajustado:",
      int((df[VARIABLES] != df_original[VARIABLES]).any(axis=1).sum()))
print("No se eliminaron clientes. Registros:", len(df))
print(estadisticas.round(3).to_string())
correlaciones = df[VARIABLES].corr()
guardar_tabla(correlaciones, "correlaciones", indice=True)
pares = []
for i in range(len(VARIABLES)):
    for j in range(i + 1, len(VARIABLES)):
        pares.append([VARIABLES[i], VARIABLES[j], correlaciones.iloc[i, j]])
pares = pd.DataFrame(pares, columns=["Variable_1", "Variable_2", "Correlacion"])
pares = pares.sort_values("Correlacion", key=lambda s: s.abs(), ascending=False)
print("Pares con mayor correlación absoluta (examinar también el pair plot):")
print(pares.head(8).round(4).to_string(index=False))
guardar_tabla(pares, "pares_correlacion")

# Pair plot de las 9 variables de comportamiento, sin el identificador.
g = sns.pairplot(df[VARIABLES].set_axis(CORTOS, axis=1), diag_kind="hist",
                 height=1.6, plot_kws={"s": 10, "alpha": .45, "color": "#346A91", "edgecolor": "none"},
                 diag_kws={"color": "#346A91", "bins": 15})
g.fig.suptitle("Matriz de dispersión de las 9 variables de comportamiento", y=1.01)
guardar_figura(g.fig, "01_pairplot")

# %% 4. Estandarización y elección de k: codo y Silhouette
X = df[VARIABLES].copy()
escalador = StandardScaler()
X_escalado = escalador.fit_transform(X)
titulo("ESTANDARIZACIÓN Y SELECCIÓN DE K")
print("Desviaciones estándar originales:")
print(X.std(ddof=0).round(4).to_string())
print("Desviaciones estándar después de escalar:")
print(pd.Series(X_escalado.std(axis=0), index=VARIABLES).round(4).to_string())
resultados = []
with threadpool_limits(limits=2):
    for k in range(2, 13):
        modelo = KMeans(n_clusters=k, random_state=SEMILLA, n_init=20)
        etiquetas = modelo.fit_predict(X_escalado)
        resultados.append([k, modelo.inertia_, silhouette_score(X_escalado, etiquetas)])
evaluacion_k = pd.DataFrame(resultados, columns=["k", "Inercia", "Silhouette"])
# Codo: máxima distancia vertical a la recta que une los extremos
# de la curva de inercia normalizada.
x_norm = (evaluacion_k["k"] - 2) / 10
y_norm = ((evaluacion_k["Inercia"] - evaluacion_k["Inercia"].min()) /
          (evaluacion_k["Inercia"].max() - evaluacion_k["Inercia"].min()))
evaluacion_k["Distancia_codo"] = (1 - x_norm) - y_norm
k_codo = int(evaluacion_k.loc[evaluacion_k["Distancia_codo"].idxmax(), "k"])
mejor_silueta = evaluacion_k["Silhouette"].max()
k_silueta = int(evaluacion_k.loc[evaluacion_k["Silhouette"].idxmax(), "k"])
# Entre las soluciones a <= 0.02 del mayor silhouette, elegir la más cercana al codo.
# Si hay empate, se prefiere el menor k (modelo más sencillo).
candidatos = evaluacion_k[evaluacion_k["Silhouette"] >= mejor_silueta - .02].copy()
candidatos["Distancia_a_codo"] = (candidatos["k"] - k_codo).abs()
k_optimo = int(candidatos.sort_values(["Distancia_a_codo", "k"]).iloc[0]["k"])
print(evaluacion_k.round(4).to_string(index=False))
print("K del codo:", k_codo, "| K del mayor silhouette:", k_silueta, "| K elegido:", k_optimo)
guardar_tabla(evaluacion_k, "evaluacion_kmeans")

fig, ax = plt.subplots(figsize=(8, 4.8))
ax.plot(evaluacion_k["k"], evaluacion_k["Inercia"], "o-", color="#346A91", label="Inercia")
ax.axvline(k_codo, color="#D98B38", linestyle="--", label=f"Codo: k={k_codo}")
if k_optimo != k_codo:
    ax.axvline(k_optimo, color="#3E8465", linestyle=":", label=f"Elegido: k={k_optimo}")
ax.set(title="Método del codo", xlabel="Número de clusters (k)", ylabel="Inercia")
ax.set_xticks(range(2, 13))
ax.legend()
guardar_figura(fig, "02_metodo_codo")

fig, ax = plt.subplots(figsize=(8, 4.8))
ax.plot(evaluacion_k["k"], evaluacion_k["Silhouette"], "o-", color="#3E8465")
ax.axvline(k_optimo, color="#D98B38", linestyle="--", label=f"K elegido: {k_optimo}")
ax.scatter(k_silueta, mejor_silueta, s=80, color="#346A91", zorder=4, label="Máximo")
ax.set(title="Silhouette Score para diferentes valores de k", xlabel="Número de clusters (k)", ylabel="Silhouette Score")
ax.set_xticks(range(2, 13))
ax.legend()
guardar_figura(fig, "03_silhouette")

# %% 5. Modelo K-Means final: con y sin estandarización
with threadpool_limits(limits=2):
    kmeans = KMeans(n_clusters=k_optimo, random_state=SEMILLA, n_init=20)
    df["cluster"] = kmeans.fit_predict(X_escalado)
    kmeans_sin_escalar = KMeans(n_clusters=k_optimo, random_state=SEMILLA, n_init=20)
    etiquetas_sin_escalar = kmeans_sin_escalar.fit_predict(X)

# Además de medir cada modelo en su espacio, comparar las DOS particiones
# utilizando una misma distancia (la distancia euclidiana escalada).
comparacion_escala = pd.DataFrame([
    ["K-Means sin estandarizar", silhouette_score(X, etiquetas_sin_escalar),
     silhouette_score(X_escalado, etiquetas_sin_escalar)],
    ["K-Means estandarizado", silhouette_score(X_escalado, df["cluster"]),
     silhouette_score(X_escalado, df["cluster"])]
], columns=["Modelo", "Silhouette_en_su_espacio", "Silhouette_en_espacio_escalado"])
titulo("COMPARACIÓN CON Y SIN ESTANDARIZACIÓN")
print(comparacion_escala.round(4).to_string(index=False))
print("Comparar en el mismo espacio escalado permite evaluar ambas particiones con la misma distancia.")
guardar_tabla(comparacion_escala, "comparacion_estandarizacion")

# %% 6. Centroides y caracterización de segmentos
centroides = pd.DataFrame(escalador.inverse_transform(kmeans.cluster_centers_),
                          columns=VARIABLES, index=pd.Index(range(k_optimo), name="cluster"))
guardar_tabla(centroides, "centroides_escala_original", indice=True)
# Las anotaciones están en escala original. El color se normaliza por variable
# para que las diferencias de unidades no oculten las diferencias entre clusters.
rangos = (centroides.max() - centroides.min()).replace(0, 1)
colores = ((centroides - centroides.min()) / rangos).T
fig, ax = plt.subplots(figsize=(max(8, k_optimo * 1.5), 7))
sns.heatmap(colores, annot=centroides.T.to_numpy(), fmt=".2f", cmap="YlGnBu",
            linewidths=.5, ax=ax, cbar_kws={"label": "Nivel relativo por variable"})
ax.set_yticklabels(CORTOS, rotation=0)
ax.set_xticklabels([f"Cluster {i}" for i in range(k_optimo)], rotation=0)
ax.set(title="Centroides de K-Means (valores en escala original)", xlabel="Cluster", ylabel="")
guardar_figura(fig, "04_heatmap_centroides")

medias = df.groupby("cluster")[VARIABLES].mean()
tamanos = df.groupby("cluster").size()
# Puntuaciones de negocio calculadas sobre los centroides escalados.
# Los arquetipos de generación NO se usan para etiquetar el modelo.
c = pd.DataFrame(kmeans.cluster_centers_, columns=VARIABLES)
puntuaciones = pd.DataFrame({
    "Cliente premium": c["ticket_promedio_usd"] - .6 * c["porcentaje_compras_con_descuento"],
    "Cazador de ofertas": c["porcentaje_compras_con_descuento"] - .6 * c["ticket_promedio_usd"],
    "Cliente frecuente": c["frecuencia_compras_mes"] + .5 * c["num_reviews_escritos"] - .4 * c["dias_desde_ultima_compra"],
    "Cliente ocasional": c["dias_desde_ultima_compra"] + .7 * c["tasa_abandono_carrito"] - .5 * c["frecuencia_compras_mes"],
    "Cliente con fricción": c["num_devoluciones_año"] + .7 * c["tasa_abandono_carrito"] + .3 * c["horas_navegacion_semana"]
})
estrategias = {
    "Cliente premium": "Ofrecer beneficios exclusivos y recomendaciones de productos de alto valor.",
    "Cazador de ofertas": "Enviar cupones segmentados y avisos de promociones relevantes.",
    "Cliente frecuente": "Crear un programa de fidelización con recompensas por compras repetidas.",
    "Cliente ocasional": "Enviar campañas de reactivación y recordatorios de productos de interés.",
    "Cliente con fricción": "Revisar causas de devoluciones y abandono; mejorar asistencia y experiencia de compra."
}
nombres = {}
filas_marketing = []
for cluster in medias.index:
    nombre = puntuaciones.loc[cluster].idxmax()
    nombres[cluster] = nombre
    f = medias.loc[cluster]
    if nombre == "Cliente premium":
        razon = f"Ticket de {f['ticket_promedio_usd']:.2f} USD; descuento promedio {f['porcentaje_compras_con_descuento']:.2%}."
    elif nombre == "Cazador de ofertas":
        razon = f"Descuento promedio {f['porcentaje_compras_con_descuento']:.2%}; ticket de {f['ticket_promedio_usd']:.2f} USD."
    elif nombre == "Cliente frecuente":
        razon = f"{f['frecuencia_compras_mes']:.2f} compras/mes; {f['num_reviews_escritos']:.2f} reseñas."
    elif nombre == "Cliente ocasional":
        razon = f"Recencia de {f['dias_desde_ultima_compra']:.2f} días; {f['frecuencia_compras_mes']:.2f} compras/mes."
    else:
        razon = f"{f['num_devoluciones_año']:.2f} devoluciones/año; abandono de {f['tasa_abandono_carrito']:.2%}."
    filas_marketing.append([cluster, nombre, tamanos.loc[cluster], razon, estrategias[nombre]])
marketing = pd.DataFrame(filas_marketing, columns=["cluster", "Segmento", "Clientes", "Justificacion", "Estrategia"])
caracterizacion = medias.copy()
caracterizacion.insert(0, "Clientes", tamanos)
caracterizacion.insert(0, "Segmento", pd.Series(nombres))
df["segmento"] = df["cluster"].map(nombres)
guardar_tabla(caracterizacion, "caracterizacion_segmentos", indice=True)
guardar_tabla(marketing, "estrategias_marketing")
titulo("CARACTERIZACIÓN DE LOS SEGMENTOS")
print(caracterizacion.round(3).to_string())
print(marketing.to_string(index=False))

# %% 7. PCA de dos componentes
pca = PCA(n_components=2)
coordenadas = pca.fit_transform(X_escalado)
varianza = pca.explained_variance_ratio_ * 100
print(f"\nVarianza explicada: PC1={varianza[0]:.2f}% | PC2={varianza[1]:.2f}% | Total={varianza.sum():.2f}%")
guardar_tabla(pd.DataFrame({"Componente": ["PC1", "PC2", "Total"],
                          "Varianza_explicada_pct": [*varianza, varianza.sum()]}), "varianza_pca")
fig, ax = plt.subplots(figsize=(9, 6))
for cluster in range(k_optimo):
    m = df["cluster"].to_numpy() == cluster
    ax.scatter(coordenadas[m, 0], coordenadas[m, 1], s=28, alpha=.78,
               label=f"{cluster}: {nombres[cluster]}")
centros_pca = pca.transform(kmeans.cluster_centers_)
ax.scatter(centros_pca[:, 0], centros_pca[:, 1], marker="X", s=120, c="black", label="Centroides")
ax.set(title=f"K-Means en PCA: {k_optimo} clusters",
       xlabel=f"PC1 ({varianza[0]:.2f}%)", ylabel=f"PC2 ({varianza[1]:.2f}%)")
ax.legend(fontsize=9)
guardar_figura(fig, "05_kmeans_pca")

# %% 8. DBSCAN: configuraciones y detección de ruido
titulo("DBSCAN: COMPARACIÓN DE CONFIGURACIONES")
# Se entrena en todas las features escaladas. PCA solo sirve para visualizar.
configuraciones = [(1.1, 5), (1.3, 5), (1.5, 5), (1.7, 5),
                  (1.3, 8), (1.5, 8), (1.7, 8), (1.9, 8)]
resultados_db = []
etiquetas_db = {}
for eps, min_samples in configuraciones:
    etiquetas = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X_escalado)
    etiquetas_db[(eps, min_samples)] = etiquetas
    m = etiquetas != -1
    n_grupos = len(set(etiquetas[m]))
    n_ruido = int((~m).sum())
    # Silhouette solo tiene sentido si hay dos o más grupos válidos.
    sil = silhouette_score(X_escalado[m], etiquetas[m]) if 2 <= n_grupos < int(m.sum()) else np.nan
    cobertura = float(m.mean())
    # Criterio de selección: equilibrar calidad de agrupamiento y cobertura.
    score = sil * cobertura if not np.isnan(sil) else np.nan
    resultados_db.append([eps, min_samples, n_grupos, n_ruido, cobertura, sil, score])
tabla_db = pd.DataFrame(resultados_db, columns=["eps", "min_samples", "Clusters", "Ruido",
                          "Cobertura", "Silhouette_sin_ruido", "Score_ponderado"])
print(tabla_db.round(4).to_string(index=False))
guardar_tabla(tabla_db, "configuraciones_dbscan")
validas = tabla_db[(tabla_db["Clusters"] >= 2) & (tabla_db["Ruido"] > 0) &
                   (tabla_db["Cobertura"] >= .5)].dropna(subset=["Score_ponderado"])
if validas.empty:
    validas = tabla_db[(tabla_db["Clusters"] >= 2) & (tabla_db["Ruido"] > 0)].dropna(subset=["Score_ponderado"])
if validas.empty:
    raise RuntimeError("No se encontraron configuraciones con varios grupos y ruido; amplía la búsqueda.")
mejor_db = validas.sort_values(["Score_ponderado", "Cobertura"], ascending=False).iloc[0]
eps_optimo, min_optimo = float(mejor_db["eps"]), int(mejor_db["min_samples"])
df["cluster_dbscan"] = etiquetas_db[(eps_optimo, min_optimo)]
ruido = df["cluster_dbscan"] == -1
print(f"Configuración seleccionada: eps={eps_optimo}, min_samples={min_optimo}")
print(f"Clusters: {int(mejor_db['Clusters'])} | Puntos de ruido: {int(ruido.sum())}")

fig, ax = plt.subplots(figsize=(9, 6))
for grupo in sorted(set(df["cluster_dbscan"]) - {-1}):
    m = df["cluster_dbscan"].to_numpy() == grupo
    ax.scatter(coordenadas[m, 0], coordenadas[m, 1], s=29, alpha=.78, label=f"Cluster {grupo}")
ax.scatter(coordenadas[ruido, 0], coordenadas[ruido, 1], color="#C44343",
           marker="x", s=48, label=f"Ruido (-1): {ruido.sum()}")
ax.set(title=f"DBSCAN en PCA (eps={eps_optimo}, min_samples={min_optimo})",
       xlabel=f"PC1 ({varianza[0]:.2f}%)", ylabel=f"PC2 ({varianza[1]:.2f}%)")
ax.legend()
guardar_figura(fig, "06_dbscan_anomalias")

# %% 9. Comparación de modelos y ejemplo de cliente anómalo
titulo("COMPARACIÓN FINAL Y ANOMALÍAS")
asignados = ~ruido
ari = adjusted_rand_score(df.loc[asignados, "cluster"], df.loc[asignados, "cluster_dbscan"])
cruce = pd.crosstab(df["cluster"], df["cluster_dbscan"])
print("K-Means (filas) vs DBSCAN (columnas; -1 = ruido):")
print(cruce.to_string())
guardar_tabla(cruce, "comparacion_clusters", indice=True)
print(f"ARI en clientes no ruidosos: {ari:.4f} (1 = coincidencia perfecta)")
comparacion = pd.DataFrame([
    ["K-Means", k_optimo, 0, 1.0, silhouette_score(X_escalado, df["cluster"])],
    ["DBSCAN", int(mejor_db["Clusters"]), int(ruido.sum()), mejor_db["Cobertura"], mejor_db["Silhouette_sin_ruido"]]
], columns=["Modelo", "Clusters", "Ruido", "Cobertura", "Silhouette_asignados"])
print(comparacion.round(4).to_string(index=False))
print("K-Means asigna todos los clientes. DBSCAN puede dejar puntos sin grupo.")
print("Las siluetas no son directamente comparables si DBSCAN excluye puntos de ruido.")
guardar_tabla(comparacion, "comparacion_modelos")
# Elegir el punto de ruido con mayor distancia a su vecino más cercano.
vecinos = NearestNeighbors(n_neighbors=2).fit(X_escalado)
distancias, _ = vecinos.kneighbors(X_escalado)
df["distancia_vecino_mas_cercano"] = distancias[:, 1]
anomalias = df.loc[ruido].sort_values("distancia_vecino_mas_cercano", ascending=False)
guardar_tabla(anomalias, "clientes_anomalos")
ejemplo = anomalias.iloc[0]
print("\nEjemplo de cliente marcado como ruido:")
print(ejemplo[["cliente_id"] + VARIABLES + ["cluster", "cluster_dbscan",
                                           "distancia_vecino_mas_cercano"]].to_string())
fig, ax = plt.subplots(figsize=(9, 6))
ax.scatter(coordenadas[asignados, 0], coordenadas[asignados, 1], s=23, alpha=.5, label="Agrupados")
ax.scatter(coordenadas[ruido, 0], coordenadas[ruido, 1], s=32, color="#C44343", marker="x", label="Ruido")
punto = coordenadas[int(ejemplo.name)]
ax.scatter(*punto, s=180, facecolors="none", edgecolors="black", linewidths=1.5)
ax.annotate(ejemplo["cliente_id"], xy=punto, xytext=(10, 10), textcoords="offset points",
            arrowprops={"arrowstyle": "->"})
ax.set(title="Ejemplo de cliente marcado como ruido por DBSCAN",
       xlabel=f"PC1 ({varianza[0]:.2f}%)", ylabel=f"PC2 ({varianza[1]:.2f}%)")
ax.legend()
guardar_figura(fig, "07_ejemplo_anomalia")
df["PC1"], df["PC2"] = coordenadas[:, 0], coordenadas[:, 1]
guardar_tabla(df, "dataset_clientes_segmentado")
resumen = pd.DataFrame({
    "Indicador": ["Clientes", "K_codo", "K_silhouette", "K_elegido", "Silhouette_KMeans",
                  "Varianza_PCA_pct", "DBSCAN_eps", "DBSCAN_min_samples", "DBSCAN_clusters",
                  "DBSCAN_ruido", "ARI_sin_ruido"],
    "Valor": [len(df), k_codo, k_silueta, k_optimo, comparacion.iloc[0]["Silhouette_asignados"],
              varianza.sum(), eps_optimo, min_optimo, int(mejor_db["Clusters"]), int(ruido.sum()), ari]
})
guardar_tabla(resumen, "resumen_resultados")
print("\nRESULTADOS FINALES")
print(resumen.to_string(index=False))
print("Datos simulados: los segmentos y las anomalías son hipótesis, no etiquetas verificadas.")
print("Proceso terminado. Resultados en data/ y figuras/.")
