# Avoid running this code if you don't have the ultralytics package installed and the YOLO11n model downloaded.
import sys
sys.path.append(r"C:\YOLO-learning\ultralytics")

# --------------------------------------------------------------------------------

# Begin the code
from ultralytics import YOLO

# Load a pretrained YOLO11n model
model = YOLO("yolo11n.yaml")

# Train from scratch on COCO8
results = model.train(
    data="datasets/coco8.yaml",  # your dataset yaml
    epochs=20,                    # number of epochs (adjust for testing)
    imgsz=640                     # image size
)
