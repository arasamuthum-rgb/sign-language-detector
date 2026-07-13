from ultralytics import YOLO
import cv2

# ================= LOAD MODEL =================
model = YOLO("best.pt")

# 🔑 YOLO'S OWN CLASS NAMES (IMPORTANT)
CLASS_NAMES = model.names  # dict: {id: name}

# Only digits we want
VALID_DIGITS = {'0','1','2','3','4','5','6','7','8','9'}

# ================= CAMERA =================
cap = cv2.VideoCapture(1)  # change to 0 if needed

if not cap.isOpened():
    print("❌ Camera not opened")
    exit()

print("✅ Live Digit Detection Started")
print("Press Q to exit")

# ================= LOOP =================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.4, verbose=False)

    for r in results:
        if r.boxes is None:
            continue

        for box in r.boxes:
            cls_id = int(box.cls[0])
            label = CLASS_NAMES[cls_id]

            # 🚫 Ignore non-digits
            if label not in VALID_DIGITS:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # BOX
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 3)

            # LABEL
            text = f"SIGN: {label}"
            cv2.putText(
                frame, text,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255,255,255),
                2,
                cv2.LINE_AA
            )

    cv2.imshow("YOLOv11 Digit Detection", frame)

    if cv2.waitKey(1) & 0xFF in (ord('q'), ord('Q')):
        break

cap.release()
cv2.destroyAllWindows()
