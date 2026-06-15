from pickletools import optimize

from ultralytics import YOLO
from roboflow import Roboflow



rf = Roboflow(api_key="esjSaPpZGKC4e0Lt3JQC")
project = rf.workspace("gabriel-fujarra").project("epi-1qrdw-vrdjw")
version = project.version(2)
dataset = version.download("yolov8")

model = YOLO('yolov8n.pt')

model.train(
    data = f"{dataset.location}/data.yaml",
    imgsz = 320,
    epochs = 15,
    batch = 6,
    freeze = 10,
    optimizer = "AdamW",
    lr0 = 0.0003,
    project = "epi",
    name = "v1"
)


