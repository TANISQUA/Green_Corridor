#!/usr/bin/env python3
import cv2
import time
import threading
import subprocess
import gc
import numpy as np
from picamera2 import Picamera2, Preview
from ultralytics import YOLO
import RPi.GPIO as GPIO

# ------------------ User-tweakable settings ------------------
CAM_SIZE = (320, 240)        # camera capture size (smaller = faster)
DISPLAY_EVERY_N = 2         # show every Nth frame on screen
PROCESS_EVERY_N = 4         # initial: run YOLO every Nth frame
TEMP_CHECK_INTERVAL = 2.0   # seconds between temperature checks
TEMP_WARNING = 75.0         # deg C → start throttling behavior
TEMP_CRITICAL = 85.0        # deg C → heavy throttling behavior
MODEL_PATH = "yolov8n.pt"   # change to custom model if you have one
SHOW_WINDOW = True          # keep HDMI display on

# ------------------ GPIO Setup ------------------
RED, YELLOW, GREEN = 17, 27, 22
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
    main={"size": CAM_SIZE, "format": "RGB888"},
    controls={"FrameRate": 30}
)
picam2.configure(config)
picam2.start()

# ------------------ YOLO Setup ------------------
model = YOLO(MODEL_PATH)
# Warmup (one tiny dummy inference) to avoid lag on first real run
_dummy = np.zeros((CAM_SIZE[1], CAM_SIZE[0], 3), dtype=np.uint8)
try:
    model(_dummy, verbose=False)
except Exception:
    # ignore warmup errors — model may still work
    pass

# ------------------ Globals ------------------
frame_lock = threading.Lock()
shared_frame = None
last_results = None
truck_detected = False
running = True

# FPS counters
proc_frame_count = 0
proc_start_time = time.time()
display_frame_count = 0
display_start_time = time.time()

# Temperature / throttling control
last_temp_check = 0.0
current_temp = 0.0
throttled = False
process_every_n = PROCESS_EVERY_N  # can be increased when hot

# ------------------ Helper functions ------------------
def get_temp_c():
    """Return CPU temperature in °C as float. Uses vcgencmd (Pi-specific)."""
    try:
        out = subprocess.check_output(["vcgencmd", "measure_temp"]).decode()
        # output example: temp=48.1'C
        val = out.strip().split('=')[1].split("'")[0]
        return float(val)
    except Exception:
        return 0.0

def get_throttled():
    """Return throttled hex string from vcgencmd get_throttled (if available)."""
    try:
        out = subprocess.check_output(["vcgencmd", "get_throttled"]).decode().strip()
        return out  # e.g., "throttled=0x0"
    except Exception:
        return "throttled=unknown"

# ------------------ Detection thread ------------------
def detection_loop():
    global shared_frame, last_results, truck_detected, running, process_every_n
    loop_count = 0
    while running:
        loop_count += 1
        # copy current frame under lock
        with frame_lock:
            f = None if shared_frame is None else shared_frame.copy()

        if f is None:
            time.sleep(0.01)
            continue

        # Only do detection on every Nth frame (to reduce CPU load)
        if loop_count % process_every_n == 0:
            # Optionally resize to a smaller size for detection (keeps aspect)
            small = cv2.resize(f, CAM_SIZE, interpolation=cv2.INTER_LINEAR)
            try:
                results = model(small, verbose=False)
            except Exception as e:
                # If model inference fails, skip this frame
                results = None
                print("[WARN] YOLO inference error:", e)

            truck_detected = False
            last_results = results

            # parse results for 'ambulance' or 'truck' (case-insensitive)
            if results is not None and len(results) > 0:
                for box in results[0].boxes:
                    cls_id = int(box.cls[0])
                    label = model.names.get(cls_id, "").lower()
                    if label in ("ambulance", "truck", "emergency vehicle"):
                        truck_detected = True
                        break

        # small sleep to yield CPU
        time.sleep(0.01)

# Start detection thread
det_thread = threading.Thread(target=detection_loop, daemon=True)
det_thread.start()

# ------------------ Main loop ------------------
print("[INFO] Press 'q' to quit.")
try:
    global_proc_frame_count = 0
    main_loop_count = 0
    while True:
        # capture frame (Picamera2 returns numpy array)
        f = picam2.capture_array()

        # update shared frame
        with frame_lock:
            # keep a reference to frame for detector thread
            shared_frame = f

        main_loop_count += 1
        proc_frame_count += 1
        global_proc_frame_count += 1

        # Temperature check and dynamic throttling adjustments
        now = time.time()
        if now - last_temp_check > TEMP_CHECK_INTERVAL:
            last_temp_check = now
            current_temp = get_temp_c()
            th = get_throttled()
            # If hot, increase process_every_n to reduce load
            if current_temp >= TEMP_CRITICAL:
                # critical: reduce CPU work heavily
                process_every_n = max(process_every_n, 8)
                throttled = True
                print(f"[CRITICAL] CPU temp {current_temp:.1f}°C — reducing work (process_every_n={process_every_n})")
            elif current_temp >= TEMP_WARNING:
                # warning: moderate reduction
                process_every_n = max(process_every_n, 6)
                throttled = True
                print(f"[WARN] CPU temp {current_temp:.1f}°C — throttling behavior (process_every_n={process_every_n})")
            else:
                # normal: restore to base if not throttled
                if not throttled:
                    process_every_n = PROCESS_EVERY_N
                else:
                    # try to step back down slowly if temp has dropped
                    process_every_n = max(PROCESS_EVERY_N, process_every_n - 1)
                    if process_every_n <= PROCESS_EVERY_N:
                        throttled = False
                print(f"[INFO] CPU temp {current_temp:.1f}°C, throttled: {th}. process_every_n={process_every_n}")

        # LED control using detection flag
        if truck_detected:
            set_lights(False, False, True)
            # print once per detection window
            if main_loop_count % 30 == 0:
                print("🚑 Emergency vehicle detected → Green Light ON")
        else:
            cycle_time = int(time.time()) % 6
            if cycle_time < 2:
                set_lights(True, False, False)
            elif cycle_time < 4:
                set_lights(False, True, False)
            else:
                set_lights(False, False, True)

        # Annotate with last results if available (for visual feedback)
        if last_results is not None and len(last_results) > 0:
            try:
                annotated = last_results[0].plot()
            except Exception:
                annotated = f.copy()
        else:
            annotated = f.copy()

        # Display FPS (processing FPS measured by how many frames processed)
        elapsed_proc = time.time() - proc_start_time
        if elapsed_proc >= 1.0:
            fps_proc = proc_frame_count / elapsed_proc
            proc_frame_count = 0
            proc_start_time = time.time()
            print(f"[INFO] Processing FPS (loop): {fps_proc:.1f} | CPU temp: {current_temp:.1f}°C")
        else:
            fps_proc = None

        # Control how often we actually update the OpenCV window (display)
        if SHOW_WINDOW and (main_loop_count % DISPLAY_EVERY_N == 0):
            # Overlay on-screen text
            if fps_proc is not None:
                cv2.putText(annotated, f"Proc FPS: {fps_proc:.1f}", (10, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(annotated, f"Temp: {current_temp:.1f}C", (10, 46),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            if throttled:
                cv2.putText(annotated, "THROTTLING - add fan", (10, 68),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            cv2.imshow("YOLO Camera", annotated)
            display_frame_count += 1

            # Displayed FPS counter
            elapsed_disp = time.time() - display_start_time
            if elapsed_disp >= 1.0:
                print(f"[INFO] Displayed FPS (window updates): {display_frame_count}")
                display_frame_count = 0
                display_start_time = time.time()

            # WaitKey only when showing window; small delay
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        # Periodic housekeeping to release memory and avoid long-lived arrays
        if global_proc_frame_count % 120 == 0:
            # free references and run GC occasionally
            del annotated
            gc.collect()

except KeyboardInterrupt:
    pass
finally:
    running = False
    det_thread.join(timeout=1.0)
    GPIO.cleanup()
    if SHOW_WINDOW:
        cv2.destroyAllWindows()
    print("[INFO] Exiting cleanly.")
