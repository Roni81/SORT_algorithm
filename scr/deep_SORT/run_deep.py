import cv2
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import os
import sys

def run_deepsort(source_video, output_video):
    # Load the YOLOv8 model for object detection
    model = YOLO('yolov8n.pt')
    
    # Initialize DeepSort
    tracker = DeepSort(max_age=30)

    # Video setup
    cap = cv2.VideoCapture(source_video)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

    print(f"Processing DeepSORT on {source_video}...")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Detect objects
        results = model(frame, verbose=False)[0]
        
        detections = []
        for r in results.boxes.data.tolist():
            x1, y1, x2, y2, conf, cls = r
            # Check if it's a person (class 0) or generic object. 
            # We can track everything or just specific classes. 
            # For this comparison, let's track everything or stick to what YOLO defaults.
            w = x2 - x1
            h = y2 - y1
            detections.append(([x1, y1, w, h], conf, int(cls)))
            
        # Update tracker
        tracks = tracker.update_tracks(detections, frame=frame)
        
        for track in tracks:
            if not track.is_confirmed():
                continue
            
            track_id = track.track_id
            ltrb = track.to_ltrb() # left, top, right, bottom
            
            # Draw bounding box
            cv2.rectangle(frame, (int(ltrb[0]), int(ltrb[1])), (int(ltrb[2]), int(ltrb[3])), (255, 0, 0), 2)
            cv2.putText(frame, f"ID: {track_id}", (int(ltrb[0]), int(ltrb[1]) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

        out.write(frame)

    cap.release()
    out.release()
    print(f"DeepSORT result saved to {output_video}")

if __name__ == "__main__":
    # Default paths
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    data_dir = os.path.join(base_dir, "data")
    
    # Check if a specific file exists, otherwise find the first video file
    video_files = [f for f in os.listdir(data_dir) if f.endswith(('.mp4', '.avi', '.mkv'))]
    if not video_files:
        print("No video files found in data directory.")
        sys.exit(1)
        
    source = os.path.join(data_dir, video_files[0])
    output = os.path.join(data_dir, "deepsort_result.mp4")
    
    run_deepsort(source, output)
