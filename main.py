
import cv2
import time
from ultralytics import YOLO

# Load pretrained YOLO model
model = YOLO("yolo11n.pt")

# Selected object classes
selected_classes = [0, 39, 56, 67, 73]

# Open laptop webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not access webcam.")
    raise SystemExit

print("Real-Time Object Detection Started!")
print("Press 'q' to stop.")

frame_count = 0
total_time = 0

try:
    while True:
        # Capture webcam frame
        success, frame = cap.read()

        if not success:
            print("Unable to read webcam frame.")
            break

        start_time = time.time()

        # Detect selected objects
        results = model.predict(
            frame,
            classes=selected_classes,
            conf=0.4,
            verbose=False
        )

        # Draw bounding boxes and labels
        output_frame = results[0].plot()

        # Calculate inference FPS
        inference_time = time.time() - start_time
        current_fps = 1 / inference_time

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
        cv2.imshow("Real-Time Object Detection", output_frame)

        # Exit when q is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()

    if frame_count > 0:
        print("Total frames processed:", frame_count)
        print("Average inference FPS:", round(frame_count / total_time, 2))
