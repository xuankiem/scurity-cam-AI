import datetime
import os
from ultralytics import YOLO
import cv2

def on_key(event):
    if event.char == 'q':
        print("Thoát chương trình")
        cap.release()
        cv2.destroyAllWindows()
        root.destroy()

root.bind("<Key>", on_key)

root.mainloop()

# Load model
model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(0)
last_capture_time = 0

while True:
    ret, frame = cap.read()

    if not ret:
        print("Không mở được camera")
        break

    # Nhận diện
    results = model(frame, conf=0.4)
    person_detected = False

    # Duyệt kết quả
    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])

            if cls == 0:
                person_detected = True

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                conf = float(box.conf[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
                cv2.putText(frame, f"PERSON {conf: .2f}", (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    # ===== CHỤP ẢNH =====
    if person_detected:
        current_time = datetime.datetime.now().timestamp()

        if current_time - last_capture_time > 5:
            filename = datetime.datetime.now().strftime("images/%Y%m%d_%H%M%S.jpg")

            cv2.imwrite(filename, frame)
            print("📸 Đã chụp:", filename)

            last_capture_time = current_time

    # ===== HIỂN THỊ =====
    cv2.imshow("AI Camera", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
