# Segmentación de clientes de comercio electrónico

**Asignatura:** Base de Conocimiento · Aprendizaje No Supervisado  
**Autor:** Sariri Saransig Vásquez

Proyecto académico de segmentación de clientes mediante K-Means, DBSCAN y PCA. Los datos son sintéticos; no se utilizan datos personales reales.

## Archivos

- `segmentacion_clientes.py`: código completo para ejecutar en Python o VS Code.
- `segmentacion_clientes.ipynb`: el mismo procedimiento, organizado en celdas para Jupyter o Google Colab.
- `requirements.txt`: bibliotecas necesarias.
- `data/`: dataset original, dataset tratado, dataset segmentado y resultados en CSV.
- `figuras/`: seis gráficos obligatorios y una figura adicional para explicar un punto de ruido.
- `ejecucion.txt`: salida de referencia de la ejecución realizada con semilla 42.

## Cómo ejecutar

Descomprime la carpeta y ábrela desde VS Code. En la terminal, ejecuta:

```powershell
python -m pip install -r requirements.txt
python segmentacion_clientes.py
```

Si ya tienes el entorno virtual `aprendizaje_ml` en Windows, puedes usarlo sin activarlo:

```powershell
& "$env:USERPROFILE\aprendizaje_ml\Scripts\python.exe" -m pip install -r requirements.txt
& "$env:USERPROFILE\aprendizaje_ml\Scripts\python.exe" segmentacion_clientes.py
```

Para el notebook, abre el archivo `.ipynb`, elige un kernel con las bibliotecas instaladas y ejecuta todas las celdas en orden. En Colab, sube el notebook y ejecuta sus celdas; el dataset se genera automáticamente. En la ejecución de Python, los gráficos se guardan sin abrir ventanas emergentes.

## Dataset y lógica

Se generan 420 clientes (408 clientes distribuidos equitativamente en cuatro arquetipos y 12 con hábitos poco habituales). Cada registro incluye un identificador y nueve variables numéricas de comportamiento. Los arquetipos se usan únicamente para simular datos; no se entregan como etiquetas a ningún algoritmo. Se introduce variabilidad aleatoria y un factor compartido de actividad.

- **Premium:** ticket alto, descuentos reducidos y pocas devoluciones.
- **Cazador de ofertas:** alta proporción de descuentos, ticket bajo y actividad moderada.
- **Frecuente:** alta frecuencia, más categorías, más reseñas y menor recencia.
- **Ocasional:** baja frecuencia, más tiempo desde la última compra y alto abandono.

Se limitan los valores extremos univariados con cercas exteriores de Tukey (3 × IQR). Se conserva una copia original; no se eliminan registros. Los casos inusuales pueden formar grupos propios o aparecer como ruido. No se debe equiparar automáticamente el ruido de DBSCAN con un fraude ni con una anomalía confirmada.

## Resultados de referencia

La ejecución comprobada con Python y semilla 42 obtuvo los siguientes resultados:

| Indicador | Resultado |
|---|---:|
| Clientes | 420 |
| K sugerido por el codo | 5 |
| K con mayor Silhouette | 5 |
| K elegido | 5 |
| Silhouette K-Means escalado | 0.4171 |
| Silhouette sin escalar, en espacio original | 0.4158 |
| Silhouette sin escalar, medido en espacio escalado | 0.1713 |
| Varianza explicada por dos componentes PCA | 63.93% |
| DBSCAN eps | 1.5 |
| DBSCAN min_samples | 8 |
| Clusters encontrados por DBSCAN | 5 |
| Puntos de ruido DBSCAN | 55 |
| ARI entre particiones, excluyendo ruido | 1.0000 |

La elección de k combina el codo calculado sobre inercia normalizada y Silhouette (tolerancia de 0.02 respecto al máximo). DBSCAN prueba ocho configuraciones; selecciona una solución con al menos dos grupos y ruido, priorizando Silhouette ponderado por la cobertura, con cobertura mínima del 50% si existe una solución válida. PCA se utiliza para mostrar los resultados, no para entrenar K-Means ni DBSCAN.

La visualización PCA conserva el 63.93% de la varianza; el resto de la información no se ve en el plano. La comparación de siluetas debe considerar qué puntos y qué espacio métrico utiliza cada modelo. Los cinco segmentos descubiertos incluyen un grupo de clientes con fricción, adicional a los cuatro arquetipos iniciales. Las 12 conductas poco habituales de la simulación pueden formar un grupo separado; DBSCAN no tiene por qué etiquetarlas todas como ruido.

Las versiones exactas de NumPy, pandas y scikit-learn se imprimen al inicio del programa. Los identificadores numéricos de los clusters pueden cambiar entre versiones sin que necesariamente cambie el significado de los grupos.

## Gráficos obligatorios

1. Matriz de dispersión de nueve variables.
2. Curva del codo para k de 2 a 12.
3. Silhouette Score para el mismo intervalo de k.
4. Heatmap de centroides en unidades originales (color relativo por variable).
5. Agrupamiento K-Means en PCA.
6. Agrupamiento DBSCAN y puntos de ruido en PCA.

La séptima figura identifica el cliente de ruido con mayor distancia a su vecino más cercano en el espacio escalado.

## Reproducibilidad

El código regenera los CSV y los PNG cada vez que se ejecuta. Los resultados de referencia se obtuvieron con NumPy 2.3.5, pandas 2.2.3 y scikit-learn 1.8.0. Todos los análisis son exploratorios sobre datos simulados. No constituyen una validación comercial con datos reales.
