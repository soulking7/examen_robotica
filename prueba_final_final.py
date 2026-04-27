import cv2
import cv2.aruco as aruco
import numpy as np
from ultralytics import YOLO
import socket
import time
import math

# --- 1. CONFIGURACIÓN DEL SOCKET (CLIENTE) ---
HOST = '127.0.0.1'  
PORT = 8000            
cliente_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

try:
    print("[*] Conectando a RobotStudio...")
    cliente_socket.connect((HOST, PORT))
    print("[+] Conectado exitosamente al Robot.")
    cliente_socket.settimeout(0.05) 
except Exception as e:
    print(f"[-] Error al conectar con RobotStudio: {e}")
    exit()

# --- 2. OFFSET, ALTURA Y PARALAJE ---
OFFSET_ROBOT_X = 480   
OFFSET_ROBOT_Y = 100  
ALTURA_CUBO_MM = 55.0 

def compensar_paralaje(cx_px, cy_px, matriz_transformacion, altura_objeto_mm=55.0):
    punto_pixel_matriz = np.float32([[[cx_px, cy_px]]])
    coord_suelo = cv2.perspectiveTransform(punto_pixel_matriz, matriz_transformacion)
    
    x_sombra = coord_suelo[0][0][0]
    y_sombra = coord_suelo[0][0][1]

    camara_x_mm = 100.0   
    camara_y_mm = 125.0   
    camara_z_mm = 500.0   

    vector_x = x_sombra - camara_x_mm
    vector_y = y_sombra - camara_y_mm

    factor_escala = altura_objeto_mm / camara_z_mm
    x_real = x_sombra - (vector_x * factor_escala)
    y_real = y_sombra - (vector_y * factor_escala)

    return x_real, y_real

# --- 3. CONFIGURACIÓN IA Y MAPA ---
modelo = YOLO(r'D:\ULSA\examen robotica 2\runs\detect\train-4\weights\best.pt') 

medidas_reales_mm = {
    0: [0, 0],       
    1: [0, 250],     
    2: [200, 250],   
    3: [200, 0]      
}

URL_TELEFONO = "http://192.168.1.22:8080/video"
cap = cv2.VideoCapture(URL_TELEFONO)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

cv2.namedWindow('Vision Dinamica', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Vision Dinamica', 1280, 720)

try:
    diccionario_aruco = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    parametros = aruco.DetectorParameters()
    detector = aruco.ArucoDetector(diccionario_aruco, parametros)
except AttributeError:
    diccionario_aruco = aruco.Dictionary_get(aruco.DICT_4X4_50)
    parametros = aruco.DetectorParameters_create()

# ========================================================
# VARIABLES DEL FILTRO DINÁMICO (NUEVO)
# ========================================================
ALPHA_FILTRO = 0.15          # 15% nuevo frame, 85% memoria (Amortiguador de vibración)
UMBRAL_ESTABLE = 2.5         # Máximo movimiento permitido para considerar estable (píxeles)
UMBRAL_GOLPE = 20.0          # Si salta más de 20 píxeles, alguien movió la cámara
puntos_suavizados = {0: None, 1: None, 2: None, 3: None}
malla_estable = False
matriz_transformacion = None
matriz_inversa = None

# Variables para YOLO y comunicación
calculando_media = False
tiempo_inicio = 0
lista_x = []
lista_y = []
clase_detectada = 1
estado_envio = "BUSCANDO" # Puede ser BUSCANDO, VALIDANDO, ENVIADO
mensaje_pendiente = ""
frame_congelado = None

print("\n[*] SISTEMA INICIADO: Malla Dinámica Activa...")

while True:
    ret, frame = cap.read()
    if not ret: break
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    try:
        esquinas, ids, _ = detector.detectMarkers(gris)
    except AttributeError:
        esquinas, ids, _ = aruco.detectMarkers(gris, diccionario_aruco, parameters=parametros)
        
    puntos_crudos = {} 
    
    # --- 1. LECTURA CRUDA DE ARUCOS ---
    if ids is not None:
        for i, esquina in enumerate(esquinas):
            id_actual = ids[i][0]
            if id_actual in [0, 1, 2, 3]:
                cx = int(np.mean(esquina[0][:, 0]))
                cy = int(np.mean(esquina[0][:, 1]))
                puntos_crudos[id_actual] = (cx, cy) 
                
                # Dibujamos un punto blanco delgado donde la cámara "cree" que está
                cv2.circle(frame, (cx, cy), 3, (255, 255, 255), -1) 

    # --- 2. FILTRO DE AMORTIGUACIÓN (SMOOTHING) ---
    if len(puntos_crudos) == 4:
        movimiento_maximo = 0
        
        for id_aruco in [0, 1, 2, 3]:
            cx, cy = puntos_crudos[id_aruco]
            
            # Si es la primera vez que lo vemos, lo guardamos directo
            if puntos_suavizados[id_aruco] is None:
                puntos_suavizados[id_aruco] = [cx, cy]
            else:
                # Medimos qué tanto saltó respecto al suavizado anterior
                distancia = math.hypot(cx - puntos_suavizados[id_aruco][0], cy - puntos_suavizados[id_aruco][1])
                if distancia > movimiento_maximo: 
                    movimiento_maximo = distancia
                
                # Si le dimos un golpe fuerte a la cámara, reseteamos el filtro de golpe
                if distancia > UMBRAL_GOLPE:
                    puntos_suavizados[id_aruco] = [cx, cy]
                else:
                    # Aplicamos la fórmula del filtro exponencial (EMA)
                    nuevo_x = (ALPHA_FILTRO * cx) + ((1 - ALPHA_FILTRO) * puntos_suavizados[id_aruco][0])
                    nuevo_y = (ALPHA_FILTRO * cy) + ((1 - ALPHA_FILTRO) * puntos_suavizados[id_aruco][1])
                    puntos_suavizados[id_aruco] = [nuevo_x, nuevo_y]

        # Evaluación de estabilidad
        if movimiento_maximo < UMBRAL_ESTABLE:
            malla_estable = True
        else:
            malla_estable = False
            calculando_media = False # Si tiembla, abortamos cualquier cálculo de YOLO

        # --- 3. ACTUALIZACIÓN MATEMÁTICA DE LA MALLA ---
        pts_px = np.float32([
            puntos_suavizados[0], puntos_suavizados[1], 
            puntos_suavizados[2], puntos_suavizados[3]
        ])
        pts_mm = np.float32([
            medidas_reales_mm[0], medidas_reales_mm[1], 
            medidas_reales_mm[2], medidas_reales_mm[3]
        ])

        matriz_transformacion = cv2.getPerspectiveTransform(pts_px, pts_mm)
        matriz_inversa = np.linalg.inv(matriz_transformacion)

    else:
        malla_estable = False
        calculando_media = False

    # --- 4. DIBUJADO DINÁMICO DE LA MALLA ---
    if matriz_inversa is not None:
        # Si es estable, malla verde. Si calibra/tiembla, malla roja.
        color_malla = (0, 255, 0) if malla_estable else (0, 0, 255)
        estado_texto = "MALLA ESTABLE" if malla_estable else "CALIBRANDO/VIBRANDO..."
        cv2.putText(frame, estado_texto, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color_malla, 2)

        # Dibujar perímetro con los puntos suavizados (para que no tiemble visualmente)
        p0 = (int(puntos_suavizados[0][0]), int(puntos_suavizados[0][1]))
        p1 = (int(puntos_suavizados[1][0]), int(puntos_suavizados[1][1]))
        p2 = (int(puntos_suavizados[2][0]), int(puntos_suavizados[2][1]))
        p3 = (int(puntos_suavizados[3][0]), int(puntos_suavizados[3][1]))
        
        cv2.line(frame, p0, p1, color_malla, 2)
        cv2.line(frame, p1, p2, color_malla, 2)
        cv2.line(frame, p2, p3, color_malla, 2)
        cv2.line(frame, p3, p0, color_malla, 2)

        # Cuadrícula interna 50mm
        for x in range(0, 201, 50):
            p_ini = cv2.perspectiveTransform(np.float32([[[x, 0]]]), matriz_inversa)[0][0]
            p_fin = cv2.perspectiveTransform(np.float32([[[x, 250]]]), matriz_inversa)[0][0]
            cv2.line(frame, (int(p_ini[0]), int(p_ini[1])), (int(p_fin[0]), int(p_fin[1])), color_malla, 1)
        
        for y in range(0, 251, 50):
            p_ini = cv2.perspectiveTransform(np.float32([[[0, y]]]), matriz_inversa)[0][0]
            p_fin = cv2.perspectiveTransform(np.float32([[[200, y]]]), matriz_inversa)[0][0]
            cv2.line(frame, (int(p_ini[0]), int(p_ini[1])), (int(p_fin[0]), int(p_fin[1])), color_malla, 1)

    # ==========================================
    # LÓGICA DE YOLO (SOLO SI LA MALLA ESTÁ ESTABLE)
    # ==========================================
    if estado_envio == "BUSCANDO":
        if malla_estable and matriz_transformacion is not None:
            resultados = modelo(frame, conf=0.7, stream=True, verbose=False)
            cubo_encontrado_este_frame = False
            
            for resultado in resultados:
                cajas = resultado.boxes
                if len(cajas) > 0: 
                    cubo_encontrado_este_frame = True
                    caja = cajas[0] 
                    x1, y1, x2, y2 = map(int, caja.xyxy[0])
                    clase_id = int(caja.cls[0])
                    estado_cubo = modelo.names[clase_id] 
                    
                    color_yolo = (0, 255, 0) if estado_cubo == "ordenado" else (0, 0, 255)
                    clase_envio = 1 if estado_cubo == "ordenado" else 2
                    
                    centro_x = int((x1 + x2) / 2)
                    centro_y = int((y1 + y2) / 2)
                    
                    # COMPENSACIÓN DE PARALAJE
                    x_aruco, y_aruco = compensar_paralaje(centro_x, centro_y, matriz_transformacion, ALTURA_CUBO_MM)
                    x_aruco = int(x_aruco)
                    y_aruco = int(y_aruco)

                    robot_x = x_aruco + OFFSET_ROBOT_X
                    robot_y = (y_aruco * -1) + OFFSET_ROBOT_Y
                    
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color_yolo, 2)
                    cv2.circle(frame, (centro_x, centro_y), 5, color_yolo, -1)
                    cv2.putText(frame, f"Hoja X:{x_aruco} Y:{y_aruco}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_yolo, 2)
                    
                    # --- RECOPILACIÓN DE DATOS (PROMEDIO) ---
                    if not calculando_media:
                        calculando_media = True
                        tiempo_inicio = time.time()
                        lista_x = []
                        lista_y = []
                    
                    lista_x.append(robot_x)
                    lista_y.append(robot_y)
                    clase_detectada = clase_envio 
                    
                    tiempo_transcurrido = time.time() - tiempo_inicio
                    cv2.putText(frame, f"CALCULANDO MEDIA... {max(0, 2.0 - tiempo_transcurrido):.1f}s", (50, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)

                    if tiempo_transcurrido >= 2.0:
                        # Sacamos la media final del cubo
                        robot_x_final = int(np.median(lista_x))
                        robot_y_final = int(np.median(lista_y))
                        mensaje_pendiente = f"{robot_x_final},{robot_y_final},{clase_detectada}"
                        
                        frame_congelado = frame.copy()
                        cv2.putText(frame_congelado, f"LISTO: X={robot_x_final} Y={robot_y_final}", (x1, y1 - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                        
                        estado_envio = "VALIDANDO"
                        calculando_media = False
                    break 
                    
            if not cubo_encontrado_este_frame and calculando_media:
                calculando_media = False # Si pierde el cubo, cancela el promedio

    # ==========================================
    # LÓGICA DE VALIDACIÓN Y COMUNICACIÓN
    # ==========================================
    elif estado_envio == "VALIDANDO":
        frame = frame_congelado.copy()
        cv2.putText(frame, "PRESIONA 'E' PARA ENVIAR O 'C' PARA CANCELAR", (50, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    elif estado_envio == "ENVIADO":
        cv2.putText(frame, "ESPERANDO CONFIRMACION DEL ROBOT...", (50, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
        try:
            respuesta = cliente_socket.recv(1024).decode()
            if "OK" in respuesta:
                print("[+] Robot finalizó. Listo para la siguiente pieza.")
                estado_envio = "BUSCANDO"    
                for _ in range(10): cap.read() # Limpiar buffer
        except socket.timeout: pass 
        except Exception: pass 

    cv2.imshow('Vision Dinamica', frame)
    
    # ===========================================
    # LECTURA DE TECLADO
    # ===========================================
    tecla = cv2.waitKey(1) & 0xFF
    
    if tecla == ord('q'): break
    elif tecla == ord('e') or tecla == ord('E'):
        if estado_envio == "VALIDANDO":
            cliente_socket.send(f"{mensaje_pendiente}\n".encode('utf-8'))
            estado_envio = "ENVIADO"
    elif tecla == ord('c') or tecla == ord('C'):
        if estado_envio == "VALIDANDO":
            estado_envio = "BUSCANDO"

cliente_socket.close()
cap.release()
cv2.destroyAllWindows()