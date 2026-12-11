
import cv2
import time
from ultralytics import YOLO

# Load YOLO-World model
model = YOLO("yolov8s-worldv2.pt")

# Objects to detect
selected_classes = [
    "person",
    "book",
    "bottle",
    "chair",
    "laptop",
    "cell phone",
    "pen",
    "wristwatch"
]

# Set detection classes
model.set_classes(selected_classes)

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not access webcam.")
    raise SystemExit

print("YOLO-World Object Detection Started!")
print("Press 'q' to stop.")

frame_count = 0
total_time = 0

try:
    while True:
        success, frame = cap.read()

        if not success:
            print("Unable to read webcam frame.")
            break

        start_time = time.time()

        # Detect objects
        results = model.predict(
            source=frame,
            conf=0.10,
            imgsz=960,
            verbose=False
        )

        # Draw bounding boxes and labels
        output_frame = results[0].plot()

        # Calculate FPS
        inference_time = time.time() - start_time

        if inference_time > 0:
            current_fps = 1 / inference_time
        else:
            current_fps = 0

        frame_count += 1
        total_time += inference_time
        average_fps = frame_count / total_time

        # Display FPS
        cv2.putText(
            output_frame,
            f"Current FPS: {current_fps:.2f}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.putText(
            output_frame,
            f"Average FPS: {average_fps:.2f}",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        # Display detection window
        cv2.imshow("YOLO-World Object Detection", output_frame)

        # Press q to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()

    if frame_count > 0:
        print("Total frames processed:", frame_count)
        print(
            "Average inference FPS:",
            round(frame_count / total_time, 2)
        )

