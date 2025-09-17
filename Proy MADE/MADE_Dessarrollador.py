import cv2
import numpy as np

# Inicializar cámara USB
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("No se pudo abrir la cámara")
    exit()

# Función para detectar espacios de estacionamiento (rectángulos)
def detectar_cajones(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 1)
    _, thresh = cv2.threshold(blur, 150, 255, cv2.THRESH_BINARY_INV)

    contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    rectangulos = []
    for cnt in contours:
        approx = cv2.approxPolyDP(cnt, 0.02*cv2.arcLength(cnt, True), True)

        if len(approx) == 4:  # Solo tomamos rectángulos
            area = cv2.contourArea(cnt)
            if area > 1000:  # Filtramos rectángulos muy pequeños
                rectangulos.append(approx)

    return rectangulos

# Bucle principal
while True:
    ret, frame = cap.read()
    if not ret:
        print("No se pudo leer el frame")
        break

    # Detectar cajones
    rectangulos = detectar_cajones(frame)

    for rect in rectangulos:
        # Dibujar el contorno en azul
        cv2.drawContours(frame, [rect], -1, (255, 0, 0), 2)

        # Crear máscara para detectar si está ocupado
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.drawContours(mask, [rect], -1, 255, -1)
        mean_val = cv2.mean(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), mask=mask)[0]

        if mean_val < 120:  # Umbral de detección
            cv2.putText(frame, "Ocupado", tuple(rect[0][0]), cv2.FONT_HERSHEY_SIMPLEX, 
                        0.7, (0, 0, 255), 2)
        else:
            cv2.putText(frame, "Libre", tuple(rect[0][0]), cv2.FONT_HERSHEY_SIMPLEX, 
                        0.7, (0, 255, 0), 2)

    # Mostrar ventana
    cv2.namedWindow("Smart Parking", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Smart Parking", 960, 540)  # Responsive
    cv2.imshow("Smart Parking", frame)

    # Presionar ESC para salir
    key = cv2.waitKey(1)
    if key == 27:  # Tecla ESC
        break

cap.release()
cv2.destroyAllWindows()
