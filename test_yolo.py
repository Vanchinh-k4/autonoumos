from flask import Flask, Response
from picamera2 import Picamera2
import ncnn
import cv2
import numpy as np
import time
from gpiozero import Motor

app = Flask(__name__)

# ===== MOTOR =====
FL = Motor(forward=6, backward=5)
FR = Motor(forward=12, backward=13)
RL = Motor(forward=19, backward=16)
RR = Motor(forward=20, backward=21)

SPEED = 0.4
TURN_SPEED = 0.35

def stop():
    FL.stop(); FR.stop(); RL.stop(); RR.stop()

def forward():
    FL.forward(SPEED)
    FR.forward(SPEED)
    RL.forward(SPEED)
    RR.forward(SPEED)

def turn_left():
    FL.backward(TURN_SPEED)
    FR.forward(TURN_SPEED)
    RL.backward(TURN_SPEED)
    RR.forward(TURN_SPEED)

def turn_right():
    FL.forward(TURN_SPEED)
    FR.backward(TURN_SPEED)
    RL.forward(TURN_SPEED)
    RR.backward(TURN_SPEED)

# ===== LOAD MODEL =====
net = ncnn.Net()
net.load_param("yolov8n_ncnn_model/model.ncnn.param")
net.load_model("yolov8n_ncnn_model/model.ncnn.bin")

# ===== CAMERA =====
picam2 = Picamera2()
picam2.configure(
    picam2.create_preview_configuration(
        main={"size": (320, 240)}
    )
)
picam2.start()
time.sleep(1)

# ===== GLOBAL =====
last_cx = None
last_direction = "STOP"
stable_count = 0
frame_count = 0
boxes_cache = []
last_motor = None

# ===== IOU =====
def iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2]-box1[0])*(box1[3]-box1[1])
    area2 = (box2[2]-box2[0])*(box2[3]-box2[1])
    union = area1 + area2 - inter
    return inter/union if union != 0 else 0

# ===== NMS =====
def nms(boxes, iou_threshold=0.3):
    boxes = sorted(boxes, key=lambda x: x[4], reverse=True)
    result = []
    while boxes:
        best = boxes.pop(0)
        result.append(best)
        boxes = [b for b in boxes if iou(best, b) < iou_threshold]
    return result

# ===== DETECT =====
def detect(frame):
    h, w, _ = frame.shape
    input_size = 320

    img = cv2.resize(frame, (input_size, input_size))

    mat = ncnn.Mat.from_pixels(
        img,
        ncnn.Mat.PixelType.PIXEL_BGR2RGB,
        input_size,
        input_size
    )

    ex = net.create_extractor()
    ex.input("in0", mat)
    ret, out = ex.extract("out0")

    boxes = []
    if ret != 0:
        return boxes

    for i in range(out.h):
        values = out.row(i)

        score = max(values[4:])
        if score < 0.5:
            continue

        cx = values[0] * input_size
        cy = values[1] * input_size
        bw = values[2] * input_size
        bh = values[3] * input_size

        scale_x = w / input_size
        scale_y = h / input_size

        x1 = int((cx - bw/2)*scale_x)
        y1 = int((cy - bh/2)*scale_y)
        x2 = int((cx + bw/2)*scale_x)
        y2 = int((cy + bh/2)*scale_y)

        w_box = x2 - x1
        h_box = y2 - y1
        if w_box <= 0 or h_box <= 0:
            continue

        ratio = w_box / h_box
        if ratio < 0.2 or ratio > 4:
            continue

        boxes.append([x1,y1,x2,y2,score])

    boxes = nms(boxes, 0.3)
    boxes = sorted(boxes, key=lambda x:(x[2]-x[0])*(x[3]-x[1]), reverse=True)

    return boxes[:5]

# ===== CHECK OBSTACLE =====
def check_obstacle(boxes, w):
    center_left = w//2 - 120
    center_right = w//2 + 120

    best = None
    best_area = 0

    for (x1,y1,x2,y2,score) in boxes:
        area = (x2-x1)*(y2-y1)
        if area < 1500:
            continue

        overlap = max(0, min(x2,center_right) - max(x1,center_left))

        if overlap > 0:
            if area > best_area:
                best_area = area
                cx = (x1+x2)//2
                best = (x1,y1,x2,y2,cx,area)

    return best

# ===== SMOOTH =====
def smooth(new, old, alpha=0.7):
    return int(alpha*old + (1-alpha)*new)

# ===== STREAM =====
def gen_frames():
    global last_cx, last_direction, stable_count
    global frame_count, boxes_cache, last_motor

    while True:
        frame = picam2.capture_array()

        if frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        frame_count += 1
        if frame_count % 2 == 0:
            boxes_cache = detect(frame)

        boxes = boxes_cache
        obstacle = check_obstacle(boxes, frame.shape[1])
        center = frame.shape[1] // 2

        new_direction = "FORWARD"

        if obstacle:
            x1,y1,x2,y2,cx,area = obstacle

            if last_cx is None:
                last_cx = cx
            else:
                cx = smooth(cx, last_cx)
                last_cx = cx

            if area > 25000:
                new_direction = "STOP"
            elif cx < center - 60:
                new_direction = "TURN RIGHT"
            elif cx > center + 60:
                new_direction = "TURN LEFT"

            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,0,255),2)

        # ===== ANTI JITTER =====
        if new_direction == last_direction:
            stable_count += 1
        else:
            stable_count = 0

        direction = new_direction if stable_count > 2 else last_direction
        last_direction = direction

        # ===== MOTOR CONTROL =====
        if direction != last_motor:
            if direction == "FORWARD":
                forward()
            elif direction == "TURN LEFT":
                turn_left()
            elif direction == "TURN RIGHT":
                turn_right()
            elif direction == "STOP":
                stop()

            last_motor = direction

        # ===== DISPLAY =====
        cv2.putText(frame, direction, (10,60),
                    cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,255,0),2)

        ok, buffer = cv2.imencode(".jpg", frame)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

# ===== WEB =====
@app.route('/')
def index():
    return '<img src="/video" width="640">'

@app.route('/video')
def video():
    return Response(gen_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame')

# ===== MAIN =====
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, threaded=True)