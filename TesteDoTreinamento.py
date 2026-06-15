from ultralytics import YOLO
import cv2

model = YOLO('runs/detect/epi/v1/weights/best.pt')

model.predict(
    'EPI-2/test/images',
    save = True,
    project = 'ImagensTeste',
    name = 'ImagensProcessadas',
    imgsz = 320,
    conf = 0.5
)