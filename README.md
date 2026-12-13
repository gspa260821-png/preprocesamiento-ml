# Preprocesamiento de datos y regresión con Auto MPG

Flujo de preprocesamiento de machine learning (estadísticas básicas, imputación, escalamiento y
codificación) y un modelo de regresión con búsqueda de hiperparámetros (`GridSearchCV`) para
predecir el rendimiento de combustible (`mpg`) de un automóvil.

## Contenido

| Archivo | Descripción |
|---|---|
| `preprocesamiento_ml.ipynb` | Notebook con todo el flujo, ya ejecutado con sus resultados |
| `data/auto-mpg.data` | Dataset original (398 autos, 9 columnas) |
| `data/auto-mpg.names` | Descripción original del dataset |
| `requirements.txt` | Librerías necesarias |

## Dataset

*Auto MPG*, UCI Machine Learning Repository. Quinlan, R. (1993). Auto MPG [Dataset].
https://doi.org/10.24432/C5859H — licencia CC BY 4.0.

- **Variable objetivo (y):** `mpg` (millas por galón).
- **Variables de entrada (X):** `cylinders`, `displacement`, `horsepower`, `weight`,
  `acceleration`, `model_year`, `origin`. Se descarta `car_name` (texto casi único por fila).

## Cómo ejecutarlo

Requiere Python 3.10 o superior.

```bash
pip install -r requirements.txt
jupyter notebook preprocesamiento_ml.ipynb
```

En Jupyter, usar *Run All*. El notebook lee el dataset desde la carpeta `data/`, así que debe
abrirse desde la carpeta del repositorio.

## Flujo

1. Carga del dataset y separación en `X` e `y`.
2. Estadística básica: valores faltantes, tipos, rangos, distribuciones y correlaciones.
3. División 80/20 con `shuffle`, `random_state=42` y `stratify` por quintiles de `mpg`.
4. Preprocesamiento con `ColumnTransformer`: imputación con la mediana y `StandardScaler` para las
   variables numéricas; `OneHotEncoder` para `origin`. Se ajusta solo con el entrenamiento.
5. Modelo base: regresión lineal.
6. `SVR` (kernel RBF) con `GridSearchCV` sobre `C`, `epsilon` y `gamma` (80 combinaciones,
   validación cruzada de 5 particiones).
7. Evaluación en el conjunto de prueba.

## Resultados en el conjunto de prueba

| Modelo | MAE (mpg) | RMSE (mpg) | R² |
|---|---|---|---|
| Regresión lineal (base) | 2,55 | 3,24 | 0,82 |
| SVR con GridSearch (`C=50`, `epsilon=0.05`, `gamma=0.1`) | 1,74 | 2,45 | 0,90 |
