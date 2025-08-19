import sys
import subprocess

def install_and_import(package, import_name=None):
    import_name = import_name or package
    try:
        __import__(import_name)
    except ImportError:
        print(f"Installing missing dependency: {package}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])

# Check and install dependencies
required_packages = [
    ("opencv-python", "cv2"),
    ("ultralytics", "ultralytics"),
]

for pkg, imp in required_packages:
    install_and_import(pkg, imp)

import cv2
from ultralytics import YOLO

MODEL_NAMES = ['yolov8n.pt', 'yolov8s.pt', 'yolov8m.pt', 'yolov8l.pt', 'yolov8x.pt']
PRE_TRAINED_MODEL = YOLO(MODEL_NAMES[0])

cap = cv2.VideoCapture(0)  # 0 is the default webcam

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = PRE_TRAINED_MODEL(frame, verbose=False)
    annotated_frame = results[0].plot()

    cv2.imshow('YOLOv8 Webcam Detection', annotated_frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:  # 27 is the Esc key
        cv2.destroyAllWindows()
        break

cap.release()
cv2.destroyAllWindows()