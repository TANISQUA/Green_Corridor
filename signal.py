import cv2
import time
from picamera2 import Picamera2
from ultralytics import YOLO
import RPi.GPIO as GPIO

# ------------------ GPIO Setup ------------------
RED = 17
YELLOW = 27
GREEN = 22

GPIO.setmode(GPIO.BCM)
GPIO.setup(RED, GPIO.OUT)
GPIO.setup(YELLOW, GPIO.OUT)
GPIO.setup(GREEN, GPIO.OUT)

def set_lights(red, yellow, green):
    GPIO.output(RED, red)
    GPIO.output(YELLOW, yellow)
    GPIO.output(GREEN, green)

# ------------------ Camera Setup ------------------
picam2 = Picamera2()
config = picam2.create_preview_configuration(
    main={"size": (640, 480), "format": "RGB888"},  # Lower resolution for speed
    controls={"FrameRate": 30}  # Request 30 FPS
)
picam2.configure(config)
picam2.start()

# ------------------ YOLO Model ------------------
model = YOLO("yolov8n.pt")  # Nano model = fastest

# ------------------ FPS Measurement ------------------
frame_count = 0
start_time = time.time()

# ------------------ Frame Skipping Control ------------------
process_every_n = 2  # Process every 2nd frame
last_results = None
truck_detected = False

print("[INFO] Press 'q' to quit.")

try:
    while True:
        frame = picam2.capture_array()

        # Only run YOLO on every Nth frame
        if frame_count % process_every_n == 0:
            last_results = model(frame, verbose=False)
            truck_detected = False

            # Check detection results
            if last_results is not None:
                for box in last_results[0].boxes:
                    cls_id = int(box.cls[0])
                    label = model.names[cls_id]
                    if label.lower() == "truck":
                        truck_detected = True
                        break

        # Control LEDs
        if truck_detected:
            # Truck detected → Green ON, others OFF
            set_lights(False, False, True)
            print("🚛 Truck detected → Green Light ON")
        else:
           # Normal cycle if no truck (2s per LED)
            cycle_time = int(time.time()) % 6
            if cycle_time < 2:      # Red for 2s
                set_lights(True, False, False)
            elif cycle_time < 4:    # Yellow for 2s
                set_lights(False, True, False)
            else:                   # Green for 2s
                set_lights(False, False, True)
                
    # Annotate with last results if available
        if last_results is not None:
            annotated_frame = last_results[0].plot()
        else:
            annotated_frame = frame

        # Calculate FPS
        frame_count += 1
        elapsed_time = time.time() - start_time
        if elapsed_time >= 1:
            fps = frame_count / elapsed_time
            print(f"FPS: {fps:.1f}")
            frame_count = 0
            start_time = time.time()

        # Display FPS text
        cv2.putText(annotated_frame, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        # Show video feed
        cv2.imshow("YOLO Camera", annotated_frame)

        # Exit key
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

except KeyboardInterrupt:
    pass

finally:
    # Cleanup
    GPIO.cleanup()
    cv2.destroyAllWindows()
