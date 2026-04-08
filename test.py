from flask import Flask, Response
from picamera2 import Picamera2
import cv2
import numpy as np
from gpiozero import Motor
import time
import atexit

app = Flask(__name__)

# =========================================================
# CONFIG
# =========================================================
FRAME_WIDTH = 320
FRAME_HEIGHT = 240

BASE_SPEED = 0.65
STRAFE_SPEED = 0.70

# Nếu camera gắn ngược hoặc muốn soi gương trên web thì bật True
FLIP_FRAME = False

# Vùng quan sát phía dưới ảnh
ROI_Y_START_RATIO = 0.60

# Ngưỡng quyết định
CENTER_THRESHOLD = 120      # số pixel trắng ở vùng giữa để cho đi thẳng
DIFF_THRESHOLD = 35         # chênh lệch trái/phải để quyết định rẽ

# Thời gian giữ lệnh tối thiểu để tránh rung
ACTION_HOLD_TIME = 0.12

# =========================================================
# MOTOR SETUP
# =========================================================
FL = Motor(forward=6, backward=5)
FR = Motor(forward=12, backward=13)
RL = Motor(forward=19, backward=16)
RR = Motor(forward=20, backward=21)

# =========================================================
# MOVEMENT
# =========================================================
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

def backward():
    FL.backward(BASE_SPEED)
    FR.backward(BASE_SPEED)
    RL.backward(BASE_SPEED)
    RR.backward(BASE_SPEED)

# Trượt trái đúng theo mapping bạn đã test tay
def left():
    FL.forward(STRAFE_SPEED)
    FR.backward(STRAFE_SPEED)
    RL.backward(STRAFE_SPEED)
    RR.forward(STRAFE_SPEED)

# Trượt phải đúng theo mapping bạn đã test tay
def right():
    FL.backward(STRAFE_SPEED)
    FR.forward(STRAFE_SPEED)
    RL.forward(STRAFE_SPEED)
    RR.backward(STRAFE_SPEED)

def run_action(action):
    if action == "forward":
        forward()
    elif action == "left":
        left()
    elif action == "right":
        right()
    elif action == "backward":
        backward()
    else:
        stop()

# =========================================================
# CLEANUP
# =========================================================
def cleanup():
    try:
        stop()
    except:
        pass
    try:
        picam2.stop()
    except:
        pass
    try:
        FL.close()
        FR.close()
        RL.close()
        RR.close()
    except:
        pass

atexit.register(cleanup)

# =========================================================
# CAMERA SETUP
# =========================================================
picam2 = Picamera2()
picam2.configure(
    picam2.create_preview_configuration(
        main={"size": (FRAME_WIDTH, FRAME_HEIGHT)}
    )
)
picam2.start()
time.sleep(1)

# =========================================================
# CONTROL STATE
# =========================================================
last_action = "stop"
last_time = time.time()

def decide(left_val, center_val, right_val):
    global last_action, last_time

    now = time.time()

    # giữ lệnh cũ một khoảng nhỏ để đỡ rung
    if now - last_time < ACTION_HOLD_TIME:
        return last_action

    diff = right_val - left_val

    # LOGIC:
    # - giữa còn khá trống -> tiến
    # - nếu giữa không ổn thì so trái/phải để trượt
    # - không rõ thì dừng
    if center_val < CENTER_THRESHOLD:
        action = "forward"
    else:
        if diff > DIFF_THRESHOLD:
            action = "right"
        elif diff < -DIFF_THRESHOLD:
            action = "left"
        else:
            action = "stop"

    last_action = action
    last_time = now
    return action

# =========================================================
# FRAME GENERATOR
# =========================================================
def gen_frames():
    global last_action

    while True:
        try:
            frame = picam2.capture_array()

            if frame is None:
                continue

            if len(frame.shape) < 3:
                continue

            # Picamera2 thường trả RGB/RGBA
            if frame.shape[2] == 4:
                frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
            else:
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

            # Lật ảnh nếu cần
            if FLIP_FRAME:
                frame = cv2.flip(frame, 1)

            # =============================
            # IMAGE PROCESSING
            # =============================
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            blur = cv2.GaussianBlur(gray, (7, 7), 0)
            edges = cv2.Canny(blur, 60, 120)

            h, w = edges.shape
            y_start = int(h * ROI_Y_START_RATIO)
            roi = edges[y_start:, :]

            roi_h, roi_w = roi.shape

            left_zone = roi[:, :roi_w // 3]
            center_zone = roi[:, roi_w // 3: 2 * roi_w // 3]
            right_zone = roi[:, 2 * roi_w // 3:]

            # đếm pixel trắng
            left_val = int(np.count_nonzero(left_zone))
            center_val = int(np.count_nonzero(center_zone))
            right_val = int(np.count_nonzero(right_zone))

            # =============================
            # DECISION + ACTION
            # =============================
            action = decide(left_val, center_val, right_val)
            run_action(action)

            # =============================
            # DEBUG DRAW
            # =============================
            display = frame.copy()

            # Vẽ khung ROI
            cv2.rectangle(display, (0, y_start), (w - 1, h - 1), (255, 255, 0), 2)

            # Vẽ chia 3 vùng
            x1 = roi_w // 3
            x2 = 2 * roi_w // 3

            cv2.line(display, (x1, y_start), (x1, h), (0, 255, 255), 2)
            cv2.line(display, (x2, y_start), (x2, h), (0, 255, 255), 2)

            # Text debug
            cv2.putText(display, f"L: {left_val}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)

            cv2.putText(display, f"C: {center_val}", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)

            cv2.putText(display, f"R: {right_val}", (10, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)

            cv2.putText(display, f"ACTION: {action}", (10, 105),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            cv2.putText(display, f"DIFF: {right_val - left_val}", (10, 135),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 0), 1)

            # Encode JPEG
            ret, buffer = cv2.imencode(".jpg", display)
            if not ret:
                continue

            frame_bytes = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

        except GeneratorExit:
            break
        except Exception as e:
            print("Frame error:", e)
            stop()
            time.sleep(0.1)

# =========================================================
# ROUTES
# =========================================================
@app.route("/")
def index():
    return """
    <html>
        <head>
            <title>Mecanum Auto Car</title>
            <style>
                body { font-family: Arial; text-align: center; background: #111; color: white; }
                img { border: 3px solid #444; margin-top: 10px; }
                a {
                    display: inline-block;
                    margin-top: 15px;
                    padding: 10px 20px;
                    background: red;
                    color: white;
                    text-decoration: none;
                    border-radius: 8px;
                }
            </style>
        </head>
        <body>
            <h2>Mecanum Auto Car</h2>
            <img src="/video" width="640">
            <br>
            <a href="/stop">STOP NOW</a>
        </body>
    </html>
    """

@app.route("/video")
def video():
    return Response(
        gen_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )

@app.route("/stop")
def stop_route():
    stop()
    return "Motor stopped."

# =========================================================
# MAIN
# =========================================================
if __name__ == "__main__":
    try:
        app.run(host="0.0.0.0", port=5000, threaded=True)
    finally:
        cleanup()