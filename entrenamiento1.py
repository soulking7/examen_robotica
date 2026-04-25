from ultralytics import YOLO

if __name__ == '__main__':
    
    # ¡CAMBIO 1: Usamos el modelo 'Small' (s) que es más inteligente!
    # Se descargará automáticamente la primera vez.
    modelo = YOLO('yolo26s.pt') 

    resultados = modelo.train(
        data=r"D:\ULSA\examen robotica 2\cubo rubic robotic.v1i.yolo26\data.yaml",
        epochs=200,   # ¡CAMBIO 2: Le damos hasta 200 vueltas de estudio!
        imgsz=640,
        device=0,
        batch=16,
        workers=2,
        patience=50   # Si pasan 50 épocas sin que mejore, se detiene solo.
    )