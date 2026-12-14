# Green Corridor – Real-Time Emergency Vehicle Detection

A Raspberry Pi-based traffic signal prototype that uses a camera and YOLOv8 object detection to identify vehicles in a live video stream and control a three-LED traffic signal. When a configured target vehicle is detected, the program switches the signal to green; otherwise, it runs a timed traffic-light cycle.

> **Important scope note:** The uploaded project contains the standard `yolov8n.pt` weights and scripts that detect the COCO class `truck` (or, in the experimental `testfps.py`, attempt to detect `ambulance`, `truck`, or `emergency vehicle`). The standard pretrained YOLOv8n COCO model does **not** provide a dedicated ambulance class. Therefore, this repository should currently be described as a vehicle-detection/traffic-signal prototype, not as a validated ambulance-specific detector. To detect ambulances reliably, train or obtain compatible custom weights and update the detection labels accordingly.

## Features

- Live camera capture using Raspberry Pi Camera and `Picamera2`.
- Object detection using Ultralytics YOLOv8 Nano (`yolov8n.pt`).
- OpenCV display with annotated detection output.
- GPIO control of red, yellow, and green LEDs.
- Timed signal cycle when no target vehicle is detected.
- Frame skipping to reduce inference workload.
- Experimental performance script with a background detection thread, CPU-temperature checks, and adaptive inference throttling.

## Repository contents

```text
yolo object detection/
├── yolov8n.pt    # YOLOv8n model weights
├── yolo.py       # Camera-based YOLO detection and display
├── signal.py     # YOLO detection integrated with traffic-light GPIO control
├── test.py       # Standalone GPIO traffic-light sequence test
└── testfps.py    # Performance-oriented detection and signal-control experiment
```

### Script overview

| File | Purpose |
|---|---|
| `yolo.py` | Captures camera frames, runs YOLO inference on every second frame, displays annotated output, and reports FPS. |
| `signal.py` | Detects the `truck` class and turns the green LED on while a truck is detected. Otherwise, it cycles red, yellow, and green using a six-second repeating schedule. |
| `test.py` | Tests the three GPIO-controlled LEDs independently of the camera and AI model. |
| `testfps.py` | Uses a separate detection thread, processes frames at a configurable interval, monitors Raspberry Pi temperature with `vcgencmd`, and adjusts inference frequency when the CPU is hot. |
| `yolov8n.pt` | Model weights loaded by the scripts. |

## Hardware requirements

The code is written for a Raspberry Pi environment and expects:

- Raspberry Pi with Raspberry Pi OS.
- Raspberry Pi Camera supported by `Picamera2`.
- Three LEDs: red, yellow, and green.
- Appropriate current-limiting resistors and jumper wires.
- Breadboard or equivalent prototyping connections.
- Display/monitor if the OpenCV preview window is required.

### GPIO pin mapping

The scripts use **BCM numbering**:

| Traffic light | BCM GPIO pin |
|---|---:|
| Red | GPIO 17 |
| Yellow | GPIO 27 |
| Green | GPIO 22 |

Connect each LED through an appropriate current-limiting resistor. Confirm the wiring and GPIO numbering before running the program. Do not connect LEDs directly without resistors.

## Software requirements

- Raspberry Pi OS with camera support enabled.
- Python 3.
- Picamera2.
- OpenCV (`cv2`).
- Ultralytics.
- NumPy (`testfps.py`).
- Raspberry Pi GPIO library (`RPi.GPIO`).
- `vcgencmd` for the temperature/throttling diagnostics used by `testfps.py`.

The exact package versions are not pinned in this repository. Install packages using Raspberry Pi OS-compatible versions and follow the Raspberry Pi documentation for Picamera2 and GPIO setup.

## Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/TANISQUA/Green_Corridor.git
   cd Green_Corridor
   ```

2. Check the project files:

   ```bash
   ls
   ```

   If the files are inside a subdirectory, enter it:

   ```bash
   cd "yolo object detection"
   ```

3. Install the Python dependencies. On Raspberry Pi OS, install the camera and GPIO packages using the OS package manager where appropriate, then install Ultralytics and the other Python dependencies in a compatible environment.

   Example:

   ```bash
   sudo apt update
   sudo apt install -y python3-picamera2 python3-opencv python3-rpi.gpio python3-numpy
   python3 -m pip install ultralytics
   ```

   Depending on the Raspberry Pi OS release and Python environment, package installation may need to be adjusted. Avoid mixing system-managed Python packages with a virtual environment unless you know how the camera and GPIO libraries are exposed to that environment.

4. Verify that the model file is present:

   ```bash
   ls -lh yolov8n.pt
   ```

## Running the project

Run commands from the directory containing the Python scripts and `yolov8n.pt`.

### 1. Test the traffic-light LEDs

```bash
sudo python3 test.py
```

The script cycles red, yellow, and green LEDs. Press `Ctrl+C` to stop.

### 2. Run camera-based object detection

```bash
python3 yolo.py
```

The camera preview displays YOLO annotations. Press `q` in the preview window to exit.

### 3. Run detection with traffic-light control

```bash
sudo python3 signal.py
```

Current behavior in `signal.py`:

- If the model detects a `truck`, the green LED is switched on and the red/yellow LEDs are switched off.
- If no truck is detected, the program runs a repeating red → yellow → green cycle, with each state lasting approximately two seconds.
- The camera preview shows the latest detection result.
- Press `q` in the preview window to exit.

### 4. Run the performance experiment

```bash
sudo python3 testfps.py
```

This version captures frames and runs detection in a background thread. It checks CPU temperature periodically and increases the frame interval used for inference when the configured temperature thresholds are reached. Press `q` in the preview window to exit.

## Configuration notes

The main settings are defined near the top of `testfps.py`:

| Setting | Current value | Meaning |
|---|---:|---|
| `CAM_SIZE` | `(320, 240)` | Camera capture size |
| `DISPLAY_EVERY_N` | `2` | Display every second main-loop frame |
| `PROCESS_EVERY_N` | `4` | Initial detection interval |
| `TEMP_CHECK_INTERVAL` | `2.0` seconds | Temperature check interval |
| `TEMP_WARNING` | `75.0°C` | Warning threshold for reducing inference workload |
| `TEMP_CRITICAL` | `85.0°C` | Critical threshold for stronger workload reduction |
| `MODEL_PATH` | `yolov8n.pt` | Model weights path |
| `SHOW_WINDOW` | `True` | Enables the OpenCV preview |

In `signal.py` and `yolo.py`, the camera is configured for 640 × 480 RGB frames and requests a 30 FPS frame rate. Both use frame skipping and run inference on every second frame.

## Detection model and ambulance-class limitation

The repository includes `yolov8n.pt`, the standard pretrained YOLOv8 Nano weights. The integrated scripts currently use the following class checks:

- `signal.py`: `truck`
- `testfps.py`: `ambulance`, `truck`, or `emergency vehicle`

A class-name check does not create a class that the model was not trained to recognize. The included standard COCO model has a `truck` class but no dedicated `ambulance` class. As a result, the `ambulance` and `emergency vehicle` checks in `testfps.py` will not make this model ambulance-aware.

For an ambulance-specific implementation:

1. Prepare and annotate an ambulance/emergency-vehicle image dataset.
2. Train or fine-tune a YOLO model using the desired class names.
3. Save the resulting weights (for example, `best.pt`) in the project directory.
4. Change `MODEL_PATH` in `testfps.py` (and the model path in the other relevant scripts) to the custom weights file.
5. Ensure the detection code checks the exact class names used during training.
6. Test the model in varied lighting, distances, viewpoints, and traffic conditions before relying on its output.

## Safety and testing

This repository is a prototype. It should not be connected to or used to control public-road traffic infrastructure. Test only with a supervised, low-voltage tabletop demonstration setup.

The current scripts do not implement multi-intersection coordination, vehicle tracking, ambulance identity verification, fail-safe signal interlocking, or a certified traffic-controller interface. A real deployment would require robust validation, safety engineering, and approval from the relevant authorities.

Before running GPIO scripts:

- Verify the BCM pin mapping and wiring.
- Use suitable resistors and a safe power arrangement.
- Keep the setup disconnected from real traffic infrastructure.
- Stop the program with `q` or `Ctrl+C` and verify GPIO cleanup.

## Troubleshooting

**Camera initialization fails**
- Confirm the camera is connected and enabled.
- Check that `Picamera2` is installed and the camera works with Raspberry Pi OS camera tools.
- Run the program in an environment where the system camera libraries are accessible.

**GPIO permission or import errors**
- Confirm `RPi.GPIO` is installed for the active Python environment.
- On Raspberry Pi OS, try running the GPIO scripts with `sudo`.
- Confirm the script is running on a compatible Raspberry Pi.

**Model file not found**
- Run the script from the directory containing `yolov8n.pt`, or update the model path to the correct file location.

**Low FPS or high CPU temperature**
- Reduce camera resolution or run inference less frequently.
- Provide adequate cooling and ventilation.
- Review the configurable frame-skipping and temperature thresholds in `testfps.py`.

**No ambulance detections**
- The included standard YOLOv8n weights do not contain a dedicated ambulance class. Use a custom-trained model with the appropriate class labels.

## Future improvements

- Train and integrate a dedicated ambulance-detection model.
- Add confidence thresholds and temporal confirmation to reduce false triggers.
- Add a safer, explicitly defined signal state machine and fail-safe behavior.
- Extend the prototype to coordinate multiple simulated intersections.
- Record detection events and performance metrics for evaluation.
- Add a reproducible dependency file with tested package versions.

## License

No license file was included in the uploaded project. Add a `LICENSE` file if you intend to specify how others may use, modify, and distribute this project.

## Acknowledgements

- Ultralytics YOLO for the object-detection framework.
- OpenCV for image processing and visualization.
- Raspberry Pi and Picamera2 for camera integration.
