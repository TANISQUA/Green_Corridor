import RPi.GPIO as GPIO
import time

# Pin definitions
RED = 17
YELLOW = 27
GREEN = 22

# GPIO setup
GPIO.setmode(GPIO.BCM)   # Use BCM pin numbering
GPIO.setup(RED, GPIO.OUT)
GPIO.setup(YELLOW, GPIO.OUT)
GPIO.setup(GREEN, GPIO.OUT)

def traffic_light():
    try:
        while True:
            # Red light ON
            GPIO.output(RED, True)
            GPIO.output(YELLOW, False)
            GPIO.output(GREEN, False)
            print("RED ON")
            time.sleep(1)  # 5 seconds red

            # Yellow light ON
            GPIO.output(RED, False)
            GPIO.output(YELLOW, True)
            GPIO.output(GREEN, False)
            print("YELLOW ON")
            time.sleep(1)  # 2 seconds yellow

            # Green light ON
            GPIO.output(RED, False)
            GPIO.output(YELLOW, False)
            GPIO.output(GREEN, True)
            print("GREEN ON")
            time.sleep(1)  # 5 seconds green

    except KeyboardInterrupt:
        print("Exiting program...")

    finally:
        GPIO.cleanup()  # Reset GPIO pins

# Run the traffic light
traffic_light()
