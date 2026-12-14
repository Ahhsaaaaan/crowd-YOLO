from ultralytics import YOLO
import cv2
import torch

# Device configuration (same as MiDaS code)
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")

# Load YOLOv8 model with device
model = YOLO("yolov8n.pt")
# Move YOLO model to the appropriate device
model.to(device)

# Input video path
video_path = "crowd.mp4"

# Open video file
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print(f"Could not open video file: {video_path}")
    exit()

print("Processing video... Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Could not read frame")
        break
    
    # YOLO detection
    results = model.predict(source=frame, verbose=False, device=device)
    
    # Get annotated frame (with boxes and labels)
    annotated_frame = results[0].plot()
    
    # Display device info
    cv2.putText(annotated_frame, f"Device: {device}", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Show frame
    cv2.imshow("YOLO Detection", annotated_frame)
    
    # Exit when 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()