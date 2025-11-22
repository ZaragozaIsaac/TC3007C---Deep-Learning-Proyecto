# Importe de librerias a utilizar
import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import joblib
import pickle
import time

# Función para calcular las 210 distancias entre puntos de la mano
def calculate_distances(landmarks):
    distances = []
    for i in range(21):
        for j in range(i + 1, 21):
            p1 = np.array(landmarks[i])
            p2 = np.array(landmarks[j])
            dist = np.linalg.norm(p1 - p2)
            distances.append(dist)
    return np.array(distances)


# 2. Cargar modelo, scaler y encoder
model = tf.keras.models.load_model("models/sign_mlp_model.h5") # Cargamos el modelo ya entrenado
scaler = joblib.load("models/scaler.pkl")
with open("models/label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)

print("Modelo, scaler y encoder cargados correctamente.")



# Configuración para MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False, # detección en tiempo real
    max_num_hands=1, # solo una mano
    min_detection_confidence=0.6, # Confianza mínima para detección
    min_tracking_confidence=0.6 # Confianza mínima para seguimiento
)


# Aceeso a la camara
cap = cv2.VideoCapture(0)

text_output = "" 
last_pred = None
same_count = 0

# Ajustes para una predicción más estable
THRESHOLD_FRAMES = 12      # más frames = más estable
CONF_THRESHOLD = 0.90      # probabilidad mínima para aceptar una letra
APPEND_INTERVAL = 0.7      # segundos mínimos entre letras para evitar repeticiones de letras
last_append_time = 0.0

print("Reconocimiento en tiempo real iniciado.")
print("Presiona 'q' para salir.\n")



# Bucle principal de captura

while True:
    ret, frame = cap.read() # Leer frame de la cámara
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) # Convertir a RGB
    result = hands.process(rgb) # Procesar con MediaPipe Hands

    if result.multi_hand_landmarks: # Si se detecta una mano
        hand_landmarks = result.multi_hand_landmarks[0] # Tomar la primera mano detectada

        mp_drawing.draw_landmarks( # Dibujar los landmarks en el frame
            frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
        )

        points = [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark] # Extraccón de coordenadas

        distances = calculate_distances(points).reshape(1, -1) # Cálculo de las distancias entre los puntos
        distances_scaled = scaler.transform(distances) # Escalado de las distancias

        preds = model.predict(distances_scaled, verbose=0) # Predicción con el modelo
        prob = np.max(preds)                    # se menciona la probabilidad más alta
        class_index = np.argmax(preds) # Índice de la clase predicha
        predicted_sign = label_encoder.inverse_transform([class_index])[0] # Decodificación de la etiqueta predicha

        # Suavizado
        if predicted_sign == last_pred:
            same_count += 1
        else:
            same_count = 0

        # Funcionamiento en tiempo real
        current_time = time.time()

        # Condición para aceptar la predicción
        if (
            prob >= CONF_THRESHOLD and
            same_count >= THRESHOLD_FRAMES and
            (current_time - last_append_time) >= APPEND_INTERVAL
        ):
            text_output += predicted_sign
            last_append_time = current_time
            same_count = 0
            print("Texto actual:", text_output)

        last_pred = predicted_sign

        # Mostrar letra actual en pantalla
        cv2.putText(frame, f"Sign: {predicted_sign} ({prob:.2f})",
                    (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (255, 255, 255), 2)

    # Mostrar solo los últimos 30 caracteres
    visible_text = text_output[-30:]
    cv2.putText(frame, visible_text, (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0, 255, 0), 2)

    cv2.imshow("ASL Recognition - Isaac", frame)

    # Salir con 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
