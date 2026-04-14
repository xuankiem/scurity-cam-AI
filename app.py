import cv2
import datetime
import threading
from ultralytics import YOLO
import tkinter as tk
from PIL import Image, ImageTk
from flask import Flask, Response

# ===== BIẾN CHUNG =====
frame = None
lock = threading.Lock()

# ===== LOAD MODEL =====
model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(0)

# ===== FLASK WEB =====
app = Flask(__name__)

def generate_frames():
    global frame
    while True:
        with lock:
            if frame is None:
                continue
            _, buffer = cv2.imencode('.jpg', frame)
            output_frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + output_frame + b'\r\n')

@app.route('/')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

def run_flask():
    app.run(host='0.0.0.0', port=5000, debug=False)

# ===== TKINTER GUI =====
root = tk.Tk()
root.title("AI Security Camera")

label = tk.Label(root)
label.pack()

status_label = tk.Label(root, text="Status: No person", fg="red", font=("Arial", 14))
status_label.pack()

running = True

def toggle_camera():
    global running
    running = not running

btn = tk.Button(root, text="Start/Stop", command=toggle_camera)
btn.pack()

# ===== CAMERA LOOP =====
def update_frame():
    global frame

    if not running:
        root.after(100, update_frame)
        return

    ret, img = cap.read()
    if not ret:
        return

    # ===== AI DETECT =====
    results = model(img, conf=0.6)
    person_detected = False

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])

            if cls == 0 and conf > 0.6:
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                person_detected = True

                cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 2)
                cv2.putText(img, f"PERSON {conf:.2f}", (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    # ===== STATUS =====
    if person_detected:
        status_label.config(text="🚨 PERSON DETECTED", fg="red")
    else:
        status_label.config(text="Status: No person", fg="green")

    # ===== SHARE FRAME =====
    with lock:
        frame = img.copy()

    # ===== HIỂN THỊ GUI =====
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    imgtk = ImageTk.PhotoImage(image=Image.fromarray(img_rgb))

    label.imgtk = imgtk
    label.configure(image=imgtk)

    root.after(10, update_frame)

# ===== CHẠY FLASK SONG SONG =====
threading.Thread(target=run_flask, daemon=True).start()

# ===== START =====
update_frame()
root.mainloop()

cap.release()
cv2.destroyAllWindows()
