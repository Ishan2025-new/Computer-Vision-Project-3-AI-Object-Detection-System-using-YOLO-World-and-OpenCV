import cv2
import time
import argparse
from ultralytics import YOLOWorld

def main():
    # Command Line Arguments
    parser = argparse.ArgumentParser(description="AI Object Detection System")

    parser.add_argument("--source", type=str, default="0", help="Webcam index, video path or video URL")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence Threshold")

    args = parser.parse_args()

    # Select webcam or video source
    source = int(args.source) if args.source.isdigit() else args.source

    # Load YOLO World Model
    print("[INFO] Loading YOLO-World Model...")
    model = YOLOWorld("yolov8s-worldv2.pt")

    # Define Objects to Detect
    custom_classes = ["Car", "Drinking Glass", "Glass", "Book", "Books", "Pen", "Human Hand"]

    model.set_classes(custom_classes)

    print("[INFO] Model Loaded Successfully!")
    print("[INFO] Detecting:", custom_classes)

    # Start Video Detection
    results = model.predict(source=source, conf=args.conf, stream=True, verbose=False)

    prev_time = 0

    # Process Every frame
    for result in results:
        # Get annotated frame
        frame = result.plot()

        # Calculate FPS
        current_time = time.time()
        fps = 1 / (current_time - prev_time) if prev_time else 0
        prev_time = current_time

        # Count detected objects
        object_count = len(result.boxes)

        # Display FPS
        cv2.putText(frame, f"FPS: {int(fps)}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # Display Object Count
        cv2.putText(frame, f"Objects Detected: {object_count}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        # Display Application Title
        cv2.putText(frame, "AI OBJECT DETECTION SYSTEM", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Show Video Window
        cv2.imshow("AI Object Detection", frame)

        # Press Q to quit
        if cv2.waitKey(1) % 0xFF == ord('q'):
            break

    # Close Appplication
    cv2.destroyAllWindows()

    print("[INFO] Detection stopped successfully!")

if __name__ == "__main__":
    main()