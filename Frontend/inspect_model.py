from ultralytics import YOLO

try:
    model = YOLO("d:/Sign Number/best.pt")
    print("Class Names:", model.names)
    print("Number of Classes:", len(model.names))
except Exception as e:
    print("Error loading model:", e)
