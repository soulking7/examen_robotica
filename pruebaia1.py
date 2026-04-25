import cv2
from ultralytics import YOLO

# 1. Cargar TU modelo entrenado (asegúrate de que best.pt esté en esta carpeta)
# Le ponemos la ruta exacta donde se guardó tu modelo (con una 'r' al inicio)
modelo = YOLO(r'D:\ULSA\examen robotica 2\runs\detect\train-4\weights\best.pt')

# 2. Iniciar tu cámara (cambia el 0 por 1 o por tu IP si estás usando el celular)
cap = cv2.VideoCapture("http://192.168.1.20:8080/video")
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

while True:
    ret, frame = cap.read()
    if not ret: break

    # 3. Hacer que tu modelo analice el frame
    # (conf=0.5 significa que solo te mostrará detecciones de las que esté 50% seguro o más)
    resultados = modelo(frame, conf=0.8, stream=True, verbose=False)

    for resultado in resultados:
        cajas = resultado.boxes
        for caja in cajas:
            # Obtener coordenadas de la caja
            x1, y1, x2, y2 = caja.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            
            # Obtener el nombre de la etiqueta ("ordenado" o "desordenado")
            clase_id = int(caja.cls[0])
            nombre_clase = modelo.names[clase_id]
            
            # Dibujar la caja y el nombre en la pantalla
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
            cv2.putText(frame, nombre_clase, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 255), 2)

    cv2.imshow('Prueba de mi IA', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()