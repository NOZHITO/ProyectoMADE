import cv2
import numpy as np

def nothing(x):
    pass

# Crear ventana de trackbars
cv2.namedWindow("TrackbarsWhite")
cv2.createTrackbar("H Min","TrackbarsWhite",0,179,nothing)
cv2.createTrackbar("H Max","TrackbarsWhite",179,179,nothing)
cv2.createTrackbar("S Min","TrackbarsWhite",0,255,nothing)
cv2.createTrackbar("S Max","TrackbarsWhite",25,255,nothing)
cv2.createTrackbar("V Min","TrackbarsWhite",200,255,nothing)
cv2.createTrackbar("V Max","TrackbarsWhite",255,255,nothing)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("No se pudo acceder a la cámara")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Leer valores de trackbars
    h_min = cv2.getTrackbarPos("H Min","TrackbarsWhite")
    h_max = cv2.getTrackbarPos("H Max","TrackbarsWhite")
    s_min = cv2.getTrackbarPos("S Min","TrackbarsWhite")
    s_max = cv2.getTrackbarPos("S Max","TrackbarsWhite")
    v_min = cv2.getTrackbarPos("V Min","TrackbarsWhite")
    v_max = cv2.getTrackbarPos("V Max","TrackbarsWhite")

    lower_white = np.array([h_min, s_min, v_min])
    upper_white = np.array([h_max, s_max, v_max])

    mask = cv2.inRange(hsv, lower_white, upper_white)

    # Mostrar ventana original y máscara
    cv2.imshow("Frame", frame)
    cv2.imshow("Mask White", mask)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        # Mostrar valores calibrados al salir
        print(f"Valores calibrados blanco HSV: Lower={lower_white}, Upper={upper_white}")
        break

cap.release()
cv2.destroyAllWindows()
