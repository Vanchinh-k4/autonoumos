from flask import Flask, Response
from picamera2 import Picamera2
import cv2
import numpy as np
from gpiozero import Motor
import time

app = Flask(__name__)

# ===== SPEED =====
BASE_SPEED = 0.30
STRAFE_SPEED = 0.40

# ===== MOTOR =====
FL = Motor(forward=6, backward=5)
FR = Motor(forward=12, backward=13)
RL = Motor(forward=19, backward=16)
RR = Motor(forward=20, backward=21)

# ===== MOVEMENT =====
def stop():
    FL.stop()
    FR.stop()
    RL.stop()
    RR.stop()

def forward():
    FL.forward(BASE_SPEED)
    FR.forward(BASE_SPEED)
    RL.forward(BASE_SPEED)
    RR.forward(BASE_SPEED)

# ===== MECANUM STRAFE =====
def left():
    FL.forward(STRAFE_SPEED)
    FR.backward(STRAFE_SPEED)
    RL.backward(STRAFE_SPEED)
    RR.forward(STRAFE_SPEED)

def right():
    FL.backward(STRAFE_SPEED)
    FR.forward(STRAFE_SPEED)
    RL.forward(STRAFE_SPEED)
    RR.backward(STRAFE_SPEED)

# ===== CAMERA =====
picam2 = Picamera2()
picam2.configure(
    picam2.create_preview_configuration(
        main={"size": (320, 240)}
    )
)
picam2.start()

# ===== CONTROL STATE =====
last_action = "stop"
last_time = time.time()

def decide(left_val, center_val, right_val):
    global last_action, last_time

    threshold_center = 150
    threshold_diff = 40

    diff = right_val - left_val

    now = time.time()
    if now - last_time < 0.12:
        return last_action

    if center_val < threshold_center:
        action = "forward"
    else:
        if diff > threshold_diff:
            action = "right"
        elif diff < -threshold_diff:
            action = "left"
        else:
            action = "stop"

    last_action = action
    last_time = now
    return action

def run_action(action):
    if action == "forward":
        forward()
    elif action == "left":
        left()
    elif action == "right":
        right()
    else:
        stop()

def gen_frames():
    while True:
        frame = picam2.capture_array()

        if frame is None:
            continue

        if len(frame.shape) < 3:
            continue

        # ===== FIX COLOR =====
        if frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        # ===== FLIP (nếu cần) =====
        frame = cv2.flip(frame, 1)

        # ===== PROCESS IMAGE =====
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (7, 7), 0)
        edges = cv2.Canny(blur, 60, 120)

        h, w = edges.shape
        roi = edges[int(h * 0.6):, :]

        roi_h, roi_w = roi.shape
        left_zone = roi[:, :roi_w // 3]
        center_zone = roi[:, roi_w // 3: 2 * roi_w // 3]
        right_zone = roi[:, 2 * roi_w // 3:]

        # đếm số pixel trắng thay vì sum
        left_val = np.count_nonzero(left_zone)
        center_val = np.count_nonzero(center_zone)
        right_val = np.count_nonzero(right_zone)

        # ===== DECISION =====
        action = decide(left_val, center_val, right_val)
        run_action(action)

        # ===== DEBUG =====
        cv2.putText(frame, f"L:{left_val}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.putText(frame, f"C:{center_val}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.putText(frame, f"R:{right_val}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.putText(frame, f"{action}", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            continue

        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    return '<h2>Mecanum Auto Car</h2><img src="/video">'

@app.route('/video')
def video():
    return Response(gen_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    try:
        app.run(host="0.0.0.0", port=5000)
    finally:
        stop()
        picam2.stop()