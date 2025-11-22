# 📘 Proyecto: Reconocimiento de Lenguaje de Señas (ASL) con MediaPipe + MLP

Autor: **Isaac Yael Zaragoza Oldendorff** 
Matricula : **A00837859**
Fecha : **21 de Noviembre del 2025** 

Link al repositorio de github : https://github.com/ZaragozaIsaac/TC3007C---Deep-Learning-Proyecto.git

Este proyecto implementa un sistema de reconocimiento de lenguaje de señas americano (ASL) basado en:

- Landmarks de la mano obtenidos con **MediaPipe Hands**.
- Un modelo de **Deep Learning tipo MLP (Multilayer Perceptron)**.
- Un script de **inferencia en tiempo real** usando cámara web.

El dataset fue extraido desde : https://www.kaggle.com/datasets/harshitpathak18/hand-sign-dataset 

El flujo general es:

1. Extraer y utilizar un dataset de distancias entre landmarks de la mano (`sign_data.csv`).  
2. Entrenar y guardar un modelo MLP junto con su `scaler` y `label_encoder` (`model.ipynb`). 
3. Cargar el modelo entrenado y realizar reconocimiento de señas en tiempo real con MediaPipe y OpenCV (`realtime_sign.py`).  

---

## 📂 Estructura principal del proyecto

- `data/`
  - `sign_data.csv` → Dataset 
- `models/`
  - `model.h5` → Mejor modelo durante el entrenamiento (checkpoint).
  - `sign_mlp_model.h5` → Modelo final para inferencia.
  - `scaler.pkl` → Escalador de características (StandardScaler).
  - `label_encoder.pkl` → Codificador de etiquetas (LabelEncoder).
- `notebooks/`:
  - `model.ipynb` / Notebook → Entrenamiento del modelo MLP.
- raíz:
  - `realtime_sign.py` → Script de inferencia en tiempo real con MediaPipe.

---

## ✅ Requisitos

Paquetes principales utilizados:

- `pandas`, `numpy`
- `matplotlib`, `seaborn`
- `scikit-learn` → `LabelEncoder`, `train_test_split`, `StandardScaler`, `metrics`
- `tensorflow` / `keras`
- `joblib`, `pickle`
- `opencv-python` (`cv2`)
- `mediapipe`
- `time`

Instalación sugerida

```
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow opencv-python mediapipe joblib
```

# 1️⃣ Entrenamiento del modelo — model.ipynb

Archivo: model.ipynb

Este script se encarga de:

Cargar el dataset

Preprocesar y escalar los datos

Construir un MLP profundo

Entrenar el modelo con EarlyStopping y ModelCheckpoint

Evaluar el desempeño

Guardar el modelo final, el scaler y el label encoder

## 2️⃣ Inferencia en tiempo real — realtime_sign.py

Archivo: realtime_sign.py

Este script se encarga de:

Abrir la cámara web con OpenCV

Usar MediaPipe Hands para detectar la mano y obtener landmarks

Convertir los landmarks en 210 distancias

Escalar las distancias con el scaler entrenado

Usar el modelo MLP guardado para predecir la letra

Aplicar lógica de suavizado y umbrales para mayor estabilidad

Mostrar la letra actual y el texto acumulado en pantalla y consola

## ▶️ Cómo ejecutar realtime_sign.py

Asegurarte de que existen en models/:

sign_mlp_model.h5

scaler.pkl

label_encoder.pkl

Activar tu entorno de Python.

Ejecutar:

```
python realtime_sign.py
```

Se abrirá una ventana con la cámara:

Haz un gesto de una letra ASL.

Mantén el gesto unos instantes para que se acepte la predicción.

Verás la letra en pantalla y el texto acumulado en la consola.
