from ultralytics import YOLO
import cv2

model = YOLO('runs/detect/epi/v1/weights/best.pt')

resultados = model('EPI-2/test/images', save = True, conf = 0.6)

for resultado in resultados:
    for box in resultado.boxes:


        classe_id = int(box.cls)
        nome_classe = model.names[classe_id]
        print(f"nome do objeto: {nome_classe} - id do objeto: {classe_id}")

    print("--------------------------")
    img = resultado.plot()
    cv2.imshow("imagens", img)
    cv2.waitKey(0)

cv2.destroyAllWindows()