import cv2
import cv2.aruco as aruco
import numpy as np
from ultralytics import YOLO

# --- 1. CARGAMOS TU CEREBRO ENTRENADO ---
# Asegúrate de que 'best.pt' esté en la misma carpeta que este script
modelo = YOLO(r'D:\ULSA\examen robotica 2\runs\detect\train-4\weights\best.pt')

# --- 2. CONFIGURACIÓN DE TUS MEDIDAS FÍSICAS ---
# Pon aquí las medidas EXACTAS con regla desde el centro de tu robot (0,0)
# hasta el centro de cada marcador ArUco en milímetros.
medidas_reales_mm = {
    0: [0, 0],       # ID 0: Ej. Origen inferior izquierdo
    1: [0, 250],     # ID 1: Ej. Inferior derecho
    2: [200, 250],   # ID 2: Ej. Superior derecho
    3: [200, 0]      # ID 3: Ej. Superior izquierdo
}

# --- 3. INICIAR CÁMARA Y ARUCO ---
cap = cv2.VideoCapture("http://192.168.1.20:8080/video")# Cambia a 1 o tu IP si usas el celular


diccionario_aruco = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
parametros = aruco.DetectorParameters()
detector = aruco.ArucoDetector(diccionario_aruco, parametros)

# Variable para guardar el mapa. ¡Así si el robot tapa un QR, no perdemos la vista!
matriz_transformacion = None 

while True:
    ret, frame = cap.read()
    if not ret: break
    
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # --- FASE A: DETECTAR EL MAPA (ARUCO) ---
    esquinas, ids, rechazados = detector.detectMarkers(gris)
    
    if ids is not None:
        aruco.drawDetectedMarkers(frame, esquinas, ids)
        
        # Solo actualizamos la matriz si vemos los 4 marcadores claramente
        if len(ids) >= 4:
            puntos_pixel = []
            puntos_mm = []
            ids_detectados = ids.flatten()
            todos_encontrados = True
            
            for id_buscado in [0, 1, 2, 3]:
                if id_buscado in ids_detectados:
                    indice = np.where(ids_detectados == id_buscado)[0][0]
                    esquina_actual = esquinas[indice][0]
                    
                    # Centro del marcador ArUco
                    centro_x = int(np.mean(esquina_actual[:, 0]))
                    centro_y = int(np.mean(esquina_actual[:, 1]))
                    
                    puntos_pixel.append([centro_x, centro_y])
                    puntos_mm.append(medidas_reales_mm[id_buscado])
                else:
                    todos_encontrados = False
                    break
            
            if todos_encontrados:
                pts_pixel_arr = np.float32(puntos_pixel)
                pts_mm_arr = np.float32(puntos_mm)
                # ¡Actualizamos el mapa en tiempo real!
                matriz_transformacion = cv2.getPerspectiveTransform(pts_pixel_arr, pts_mm_arr)

    # --- FASE B: ENCONTRAR EL CUBO Y TRADUCIR COORDENADAS (YOLO) ---
    # Solo buscamos objetos si ya tenemos un mapa válido calculado
    if matriz_transformacion is not None:
        
        # YOLO busca el cubo (conf=0.6 para que esté muy seguro)
        resultados = modelo(frame, conf=0.6, stream=True, verbose=False)
        
        for resultado in resultados:
            cajas = resultado.boxes
            for caja in cajas:
                # 1. Sacar los píxeles de la caja
                x1, y1, x2, y2 = caja.xyxy[0]
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                
                # 2. Saber si está ordenado o desordenado
                clase_id = int(caja.cls[0])
                estado_cubo = modelo.names[clase_id] 
                
                # 3. Calcular el centro del cubo en PÍXELES
                # OJO: Si tu cámara está muy inclinada, podrías usar centro_y = y2 (la base del cubo)
                centro_cubo_x = int((x1 + x2) / 2)
                centro_cubo_y = int((y1 + y2) / 2)
                
                # 4. TRADUCCIÓN A MILÍMETROS REALES
                punto_pixel_matriz = np.float32([[[centro_cubo_x, centro_cubo_y]]])
                coordenada_real = cv2.perspectiveTransform(punto_pixel_matriz, matriz_transformacion)
                
                # Coordenadas exactas para enviar a tu robot
                robot_x = int(coordenada_real[0][0][0])
                robot_y = int(coordenada_real[0][0][1])
                
                # 5. Dibujar en la pantalla para nosotros
                color = (0, 255, 0) if estado_cubo == "ordenado" else (0, 0, 255)
                
                # Caja de YOLO
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                # Punto central que el robot va a buscar
                cv2.circle(frame, (centro_cubo_x, centro_cubo_y), 5, color, -1)
                
                # Texto con la información vital
                texto_robot = f"{estado_cubo.upper()} | Ir a -> X: {robot_x}mm, Y: {robot_y}mm"
                cv2.putText(frame, texto_robot, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.imshow('Vision Central del Robot', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()