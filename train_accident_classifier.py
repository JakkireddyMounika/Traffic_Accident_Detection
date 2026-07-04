from ultralytics import YOLO
import os

# Path to dataset
DATASET_PATH = os.path.join(os.getcwd(), "dataset")

# Load YOLOv8 classification model
model = YOLO("yolov8n-cls.pt")

# Train model
model.train(
    data=DATASET_PATH,
    epochs=25,
    imgsz=224,
    batch=16
)
