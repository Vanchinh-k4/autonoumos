from picamera2 import Picamera2
import time

picam2 = Picamera2()
config = picam2.create_preview_configuration(main={"size": (640, 480)})
picam2.configure(config)
picam2.start()

print("Camera started...")

try:
    while True:
        frame = picam2.capture_array()
        print("Frame shape:", frame.shape)
        time.sleep(0.5)

except KeyboardInterrupt:
    print("Stop")

finally:
    picam2.stop()