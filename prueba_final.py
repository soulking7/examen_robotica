import cv2
import cv2.aruco as aruco
import numpy as np
from ultralytics import YOLO
import socket
import time

# --- 1. CONFIGURACIÓN DEL SOCKET (CLIENTE) ---
HOST = '127.0.0.1'  # IP de RobotStudio
PORT = 8000            # Puerto
cliente_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

try:
    print("[*] Conectando a RobotStudio...")
    cliente_socket.connect((HOST, PORT))
    print("[+] Conectado exitosamente al Robot.")
    cliente_socket.settimeout(0.05) 
except Exception as e:
    print(f"[-] Error al conectar con RobotStudio: {e}")
    exit()

# --- 2. CONFIGURACIÓN DEL DESFASE (OFFSET) ---
OFFSET_ROBOT_X = 480   
OFFSET_ROBOT_Y = 100  

# --- 3. CONFIGURACIÓN DE VISIÓN E IA ---
modelo = YOLO(r'D:\ULSA\examen robotica 2\runs\detect\train-4\weights\best.pt') 

medidas_reales_mm = {
    0: [0, 0],       
    1: [0, 250],     
    2: [200, 250],   
    3: [200, 0]      
}

# --- CONFIGURACIÓN DE CÁMARA ---
URL_TELEFONO = "http://192.168.1.19:8080/video"
cap = cv2.VideoCapture(URL_TELEFONO)
cv2.namedWindow('Mapeo del Robot', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Mapeo del Robot', 800, 600)

try:
    diccionario_aruco = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    parametros = aruco.DetectorParameters()
    detector = aruco.ArucoDetector(diccionario_aruco, parametros)
except AttributeError:
    diccionario_aruco = aruco.Dictionary_get(aruco.DICT_4X4_50)
    parametros = aruco.DetectorParameters_create()

matriz_transformacion = None 
centro_mapa_px_x = 0
centro_mapa_px_y = 0

# --- VARIABLES DEL SISTEMA ---
calculando_media = False
tiempo_inicio = 0
lista_x = []
lista_y = []
clase_detectada = 1
frame_congelado = None
mensaje_pendiente = ""

estado_sistema = "MAPEAR" 
print("\n[*] FASE 1: Buscando marcadores ArUco...")

while True:
    # LECTURA NATIVA (Sin hacerle resize artificial para no dañar los ArUcos)
    ret, frame = cap.read()
    if not ret: break
    
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    datos_listos_para_enviar = False
    
    # ==========================================
    # ESTADO 1: MAPEAR EL ENTORNO (ArUco)
    # ==========================================
    if estado_sistema == "MAPEAR":
        cv2.putText(frame, "CALIBRANDO MAPA ARUCO...", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 3)
        
        try:
            esquinas, ids, rechazados = detector.detectMarkers(gris)
        except AttributeError:
            esquinas, ids, rechazados = aruco.detectMarkers(gris, diccionario_aruco, parameters=parametros)
        
        if ids is not None:
            aruco.drawDetectedMarkers(frame, esquinas, ids)
            if len(ids) >= 4:
                puntos_pixel = []
                puntos_mm = []
                ids_detectados = ids.flatten()
                todos_encontrados = True
                
                for id_buscado in [0, 1, 2, 3]:
                    if id_buscado in ids_detectados:
                        indice = np.where(ids_detectados == id_buscado)[0][0]
                        centro_x = int(np.mean(esquinas[indice][0][:, 0]))
                        centro_y = int(np.mean(esquinas[indice][0][:, 1]))
                        puntos_pixel.append([centro_x, centro_y])
                        puntos_mm.append(medidas_reales_mm[id_buscado])
                    else:
                        todos_encontrados = False
                        break
                
                if todos_encontrados:
                    matriz_transformacion = cv2.getPerspectiveTransform(np.float32(puntos_pixel), np.float32(puntos_mm))
                    
                    centro_mapa_px_x = int(np.mean(np.array(puntos_pixel)[:, 0]))
                    centro_mapa_px_y = int(np.mean(np.array(puntos_pixel)[:, 1]))
                    
                    estado_sistema = "BUSCAR_PIEZA"
                    print("[+] Mapa ArUco calibrado. FASE 2: Buscando pieza...")

    # ==========================================
    # ESTADO 2: BUSCAR PIEZA Y VALIDAR (YOLO PURO)
    # ==========================================
    elif estado_sistema == "BUSCAR_PIEZA":
        cv2.putText(frame, "BUSCANDO PIEZA...", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
        
        try:
            esquinas, ids, _ = detector.detectMarkers(gris)
        except AttributeError:
            esquinas, ids, _ = aruco.detectMarkers(gris, diccionario_aruco, parameters=parametros)
            
        if ids is not None: aruco.drawDetectedMarkers(frame, esquinas, ids)

        # Centro natural de la hoja
        cv2.circle(frame, (centro_mapa_px_x, centro_mapa_px_y), 6, (255, 255, 0), -1)
        cv2.putText(frame, "Centro Hoja (X:100, Y:125)", (centro_mapa_px_x - 100, centro_mapa_px_y - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)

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
                
                if estado_cubo == "ordenado":
                    clase_envio = 1
                    color = (0, 255, 0)
                else:
                    clase_envio = 2 
                    color = (0, 0, 255)
                
                # USAMOS SOLO YOLO (Precisión pura sin sombras)
                centro_x = int((x1 + x2) / 2)
                centro_y = int((y1 + y2) / 2)
                
                coord_real = cv2.perspectiveTransform(np.float32([[[centro_x, centro_y]]]), matriz_transformacion)
                
                x_aruco = int(coord_real[0][0][0])
                y_aruco = int(coord_real[0][0][1])
                
                robot_x = x_aruco + OFFSET_ROBOT_X
                robot_y = (y_aruco * -1) + OFFSET_ROBOT_Y
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.circle(frame, (centro_x, centro_y), 5, color, -1)
                
                cv2.putText(frame, f"Hoja X:{x_aruco} Y:{y_aruco}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                cv2.putText(frame, f"Robot X:{robot_x} Y:{robot_y}", (x1, y1 - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
                
                # --- LÓGICA DE MEDIA ESTADÍSTICA (2 SEGUNDOS) ---
                if not calculando_media:
                    calculando_media = True
                    tiempo_inicio = time.time()
                    lista_x = []
                    lista_y = []
                    print("[*] Pieza detectada. Iniciando recopilación de datos (2s)...")
                
                lista_x.append(robot_x)
                lista_y.append(robot_y)
                clase_detectada = clase_envio 
                
                tiempo_transcurrido = time.time() - tiempo_inicio
                tiempo_restante = max(0, 2.0 - tiempo_transcurrido)
                
                cv2.putText(frame, f"RECOPILANDO DATOS... {tiempo_restante:.1f}s", (50, 430), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 3)
                
                if tiempo_transcurrido >= 2.0:
                    media_x = np.median(lista_x)
                    media_y = np.median(lista_y)
                    
                    robot_x_final = int(media_x)
                    robot_y_final = int(media_y)
                    
                    mensaje_pendiente = f"{robot_x_final},{robot_y_final},{clase_detectada}"
                    print(f"[+] Media calculada con {len(lista_x)} frames: X={robot_x_final}, Y={robot_y_final}")
                    
                    cv2.putText(frame, f"MEDIA LISTA: X={robot_x_final} Y={robot_y_final}", (x1, y1 - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    cv2.putText(frame, "PRESIONA 'E' PARA ENVIAR O 'C' PARA CANCELAR", (50, 430), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 3)
                    
                    frame_congelado = frame.copy()
                    estado_sistema = "VALIDAR_MEDIA"
                    calculando_media = False
                    datos_listos_para_enviar = True

                break 
                
        if not cubo_encontrado_este_frame and calculando_media:
            calculando_media = False
            print("[-] Pieza perdida. Cálculo cancelado.")

    # ==========================================
    # ESTADO 3: CONGELAR Y VALIDAR
    # ==========================================
    elif estado_sistema == "VALIDAR_MEDIA":
        frame = frame_congelado.copy()

    # ==========================================
    # ESTADO 4: ESPERAR AL ROBOT
    # ==========================================
    elif estado_sistema == "ESPERAR_ROBOT":
        cv2.putText(frame, "ROBOT EN MOVIMIENTO...", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 3)
        try:
            respuesta = cliente_socket.recv(1024).decode()
            if "OK" in respuesta:
                print("[+] Robot terminó su tarea. Reiniciando ciclo completo.")
                matriz_transformacion = None 
                estado_sistema = "MAPEAR"    
                for _ in range(10): cap.read() 
                print("\n[*] FASE 1: Buscando marcadores ArUco...")
        except socket.timeout:
            pass 
        except Exception as e:
            pass 

    cv2.imshow('Mapeo del Robot', frame)
    
    # ==========================================
    # LECTURA DE TECLADO
    # ==========================================
    tecla = cv2.waitKey(1) & 0xFF
    
    if tecla == ord('q'):
        break
    elif tecla == ord('e') or tecla == ord('E'):
        if estado_sistema == "VALIDAR_MEDIA":
            print("\n===========================================================")
            print(f"[>] ENVÍO CONFIRMADO POR OPERADOR")
            print(f"[>] DATO EXACTO ENVIADO AL ROBOT: {mensaje_pendiente}")
            print("===========================================================\n")
            
            comando_con_salto = f"{mensaje_pendiente}\n"
            cliente_socket.send(comando_con_salto.encode('utf-8'))
            
            estado_sistema = "ESPERAR_ROBOT"
            print("[*] FASE 4: Robot en movimiento. Esperando señal OK...")
            
    elif tecla == ord('c') or tecla == ord('C'):
        if estado_sistema == "VALIDAR_MEDIA":
            print("[-] Envío cancelado por el operador. Buscando de nuevo...")
            estado_sistema = "BUSCAR_PIEZA"

cliente_socket.close()
cap.release()
cv2.destroyAllWindows()