import cv2
import numpy as np

# Valores calibrados
lower_blue = np.array([102, 54, 87])
upper_blue = np.array([111, 255, 255])
lower_white = np.array([50, 0, 142])
upper_white = np.array([177, 26, 248])

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("No se pudo acceder a la cámara")
    exit()

# Umbral para considerar un espacio como libre
WHITE_THRESHOLD = 0.7  # 70% blanco → libre

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Redimensionar para estabilidad
    height, width = frame.shape[:2]
    scale = 800 / width
    frame = cv2.resize(frame, (800, int(height*scale)))

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Detectar líneas azules
    mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)
    kernel = np.ones((5,5), np.uint8)
    mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_CLOSE, kernel)
    mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_OPEN, kernel)

    # Contornos de líneas
    contours, _ = cv2.findContours(mask_blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lines = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) > 50]

    free = 0
    occupied = 0

    if len(lines) >= 2:
        # Ordenar líneas por X
        lines = sorted(lines, key=lambda l: l[0])

        for i in range(len(lines)-1):
            x1, y1, w1, h1 = lines[i]
            x2, y2, w2, h2 = lines[i+1]

            # ROI entre líneas
            x_start = x1 + w1
            x_end = x2
            y_start = min(y1, y2)
            y_end = max(y1+h1, y2+h2)

            if x_end - x_start < 5 or y_end - y_start < 5:
                continue

            roi = frame[y_start:y_end, x_start:x_end]
            if roi.size == 0:
                continue

            roi_hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            mask_white = cv2.inRange(roi_hsv, lower_white, upper_white)
            white_ratio = cv2.countNonZero(mask_white) / (roi.shape[0]*roi.shape[1])

            if white_ratio > WHITE_THRESHOLD:
                free += 1
            else:
                occupied += 1

    # Mostrar conteo en la cámara
    cv2.putText(frame, f"Libres: {free}  Ocupados: {occupied}", (20,50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,255,0), 3)

    cv2.imshow("Estacionamiento", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
