# %% [markdown]
# # MODELO ASL RECOGNITION  
# 
# 
# Isaac Yael Zaragoza Oldendorff A00837859

# %% [markdown]
# ## Objetivo
# 
# Este proyecto tiene como objetivo el desarrollar un modelo de Deep Learning capaz de reconocer los simbolos del lenguaje de señas americano ( ASL ) en tiempo real con una precisión alta, buscando crear un traductor en tiempo real ofreciendo alternativas de comunicación a aquellas personas que hacen uso del lenguaje de señas día con día.

# %% [markdown]
# # Contexto
# 
# De acuerdo con datos recopilados por el INEGI en 2020 , existen aproximadamente 6 Millones de personas con discapacidad, de acuerdo con análisis realizados por la Secretartia de Salud y el Instituto Nacional de Rehabilitación ( INR ) se estima que hay aproximadamente 2.3 Millones de personas con discapacidad auditiva en el país. Esto engloba todos los aspectos de la perdida auditiva, desde la hipocausia ( leve y moderada ) hasta la cofosis ( sordera profunda ).
# 
# # Introducción 
# 
# Este proyecto busca crear un sistema capaz de traducir lenguaje de señas en tiempo real mediante la aplicación de MLP'S ( Multilayer Perceptron), utilizando el dataset 'nombre del dataset' extraido desde kaggle.com , para esto se utilizo la herramienta desarrollada por Google 'Mediapipe Hands' la cuál nos permite obtener 21 puntos de referencia en la mano, facilitando el reconocimiento de gestos y posiciones de la misma.
# 

# %% [markdown]
# # Carga de librerias

# %%
# Carga de librerias necesarias para el modelo
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import confusion_matrix, classification_report
import joblib
import pickle

# %% [markdown]
# # Análisis del dataset
# 
# Nuestro dataset contiene información sobre las distancias calculadas entre los distintos puntos de observacion que nos ofrece la herramienta de MediaPipe Hands, lo que nos permite trabajar con un reconocimiento de manos directamente desde números, el dataset contiene un total de 210 features ( distancias ) por cada observación realizada en una seña, así mismo se cuenta un una columna más ( label ) la cuál nos menciona la letra a la que hace referencia esta observación. Por ultimo cada letra contiene un total de 100 obsewrvaciones, de manera que :  
# 
# 
# -210 Columnas  
# -1 Columna extra para label  
# -100 Observaciones por letra del alfabeto  
# -100 observaciones para agregar el caracter de 'espacio' al escribir en computadoras  
# -2,700 registros  
# 

# %% [markdown]
# # Carga de datos 

# %%
# 1. Cargar el dataset
df = pd.read_csv("../data/sign_data.csv")

# %% [markdown]
# ## Visualización de datos

# %% [markdown]
# Head ( visualización de 210 distancias y señal identificada)

# %%
# 2. Ver columnas y primeras filas
df.head()


# %% [markdown]
# Tamaño de nuestro dataset

# %%
print(df.shape)        


# %% [markdown]
# Cantidad de muestras por señal ( letra del abecedario ), incluyendo el caracter para 'espacio'

# %%
df['Sign'].value_counts()

# %% [markdown]
# # Separación de variable objetivo

# %%
# 3. Separar X (features) e y (labels)
X = df.drop(columns=['Sign']).values   # shape: (N, 210)
y = df['Sign'].values                  # shape: (N,)


# %%
print(f"El tamaño de los datos es de : {X.shape}")

# %% [markdown]
# # Encoder

# %%
label_encoder = LabelEncoder() # Instanciar el codificador de etiquetas
y_encoded = label_encoder.fit_transform(y) # Codificar las etiquetas

num_classes = len(label_encoder.classes_) # Número de clases únicas
print(label_encoder.classes_)  # ['A', 'B', ..., 'Space']
print(num_classes) 

# %% [markdown]
# # División de datos

# %%
# Dividimos el dataset en 70%  datos de entrenamiento y 15% validación y 15% test
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y_encoded, test_size=0.30, random_state=42, stratify=y_encoded
)

# Dividimos el 30% restante en partes iguales para validación y test
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)


# %%
# Mostramos el tamaño de cada conjunto
print(f"El total de datos de entrenamientos es de: {X_train.shape[0]}")
print(f"El total de datos de validación es de: {X_val.shape[0]}")
print(f"El total de datos de prueba es de: {X_test.shape[0]}")

# %% [markdown]
# # Estandarización

# %%
scaler = StandardScaler() # Instanciar el escalador
X_train_scaled = scaler.fit_transform(X_train) # Ajustar y transformar los datos de entrenamiento
X_val_scaled   = scaler.transform(X_val) # Transformar los datos de validación
X_test_scaled  = scaler.transform(X_test) # Transformar los datos de prueba

# %% [markdown]
# # Modelo

# %%
# Definición de entrada del modelo
input_dim = X_train_scaled.shape[1]  # 210

model = models.Sequential([
    layers.Input(shape=(input_dim,)),
    layers.GaussianNoise(0.05),  # Data Augmentation
    # Capa oculta 1
    layers.Dense(512,activation='relu', kernel_regularizer=regularizers.l2(1e-4)),
    layers.Dropout(0.4),

    # Capa oculta 2
    layers.Dense(256, activation='relu', kernel_regularizer=regularizers.l2(1e-4)),
    layers.Dropout(0.3),

    # Capa oculta 3
    layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(1e-4)),
    layers.Dropout(0.3),
    # Capa oculta 4
    layers.Dense(64, activation='relu'),
    # Capa de salida
    layers.Dense(num_classes, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()


# %% [markdown]
# # Justificación del diseño del modelo  
# 
# Se utilizaron 4 capas con la finalidad de mejorar la precisión del modelo al capturar tener distintas oportunidades para extraer información precisa, a su vez se utiliza la función de *Ruido Gaussiano* como data augmentation para generar distancias 'movidas' ligeramente.  
# 
# Se decidio un proceso de 512 -> 256 -> 128 -> 64 neuronas para cada capa oculta con la finalidad de ir refinando detalles que cada una de las capas anteriores aprendió, principalmente se habían utilizado 3 Capas con 256 -> 128 -> 64 sin embargo existían confusiones entre letras como M y N , U y V. A su vez optó por la activación 'ReLu' debido a su rapidez que será necesaria para la aplicación en tiempo real.
# 

# %%
early_stop = EarlyStopping( # Configuración de Early Stopping
    monitor='val_loss',
    patience=10,
    restore_best_weights=True
)


# %%
checkpoint = ModelCheckpoint( # Configuración de Model Checkpoint
    '../models/model.h5',
    monitor='val_loss',
    save_best_only=True
)

# %%

history = model.fit( # Entrenamiento del modelo
    X_train_scaled, y_train,
    validation_data=(X_val_scaled, y_val),
    epochs=100,
    batch_size=32,
    callbacks=[early_stop, checkpoint],
    verbose=1
)


# %%
test_loss, test_acc = model.evaluate(X_test_scaled, y_test, verbose=0)
print(f"Test accuracy: {test_acc:.3f}")


# %%
y_pred_probs = model.predict(X_test_scaled)
y_pred = np.argmax(y_pred_probs, axis=1)

cm = confusion_matrix(y_test, y_pred)
print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))


# %%
print(f"Train acc: {model.evaluate(X_train_scaled, y_train)[1]:.4f}")
print(f"Val acc:   {model.evaluate(X_val_scaled, y_val)[1]:.4f}") 
print(f"Test acc:  {model.evaluate(X_test_scaled, y_test)[1]:.4f}")


# %%
# Extraer métricas del entrenamiento
acc = history.history['accuracy']
val_acc = history.history['val_accuracy']

epochs = range(1, len(acc) + 1)

plt.figure(figsize=(8, 5))
plt.plot(epochs, acc, 'b-', label='Train Accuracy')
plt.plot(epochs, val_acc, 'r--', label='Validation Accuracy')
plt.title('Training and Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.show()
plt.savefig('accuracy_plot.png')


# %%
loss = history.history['loss']
val_loss = history.history['val_loss']

plt.figure(figsize=(8, 5))
plt.plot(epochs, loss, 'b-', label='Train Loss')
plt.plot(epochs, val_loss, 'r--', label='Validation Loss')
plt.title('Training and Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.show()
plt.savefig('loss_plot.png')

# %% [markdown]
# # Guardado del modelo

# %%
#  Cargar el mejor modelo encontrado por ModelCheckpoint
best_model = tf.keras.models.load_model("../models/model.h5")
print("Mejor modelo cargado correctamente.")

# Guardar este mejor modelo como tu modelo final para inferencia
best_model.save("../models/sign_mlp_model.h5")
print("Modelo final guardado como sign_mlp_model.h5")

#  Guardar el scaler
joblib.dump(scaler, "../models/scaler.pkl")
print("Scaler guardado como scaler.pkl")

#  Guardar el label encoder
with open("../models/label_encoder.pkl", "wb") as f:
    pickle.dump(label_encoder, f)
print("Label encoder guardado como label_encoder.pkl")

print("\n Modelo Final Guardado Correctamente.")



