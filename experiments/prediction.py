# experiments/predict_custom.py

import sys
sys.path.append(r"C:\YOLO-learning\ultralytics")  # path to YOLOv11 repo

from ultralytics import YOLO
import os

# Load your trained weights
weights_path = r"C:\YOLO-learning\ultralytics\runs\detect\train\weights\best.pt"
model = YOLO(weights_path)

# Path to your custom image
image_path = r"C:\YOLO-learning\experiments\custom_images\explorer.jpg"

# Make sure the image exists
if not os.path.exists(image_path):
    raise FileNotFoundError(f"{image_path} does not exist!")

# Run inference and save annotated results
results = model(image_path, save=True, project=r"C:\YOLO-learning\experiments\runs\detect_custom")

# results is a list → take the first element to display
results[0].show()
