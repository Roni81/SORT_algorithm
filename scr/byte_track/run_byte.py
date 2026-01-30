import cv2
from ultralytics import YOLO
import os
import sys

def run_bytetrack(source_video, output_video):
    # Load the YOLOv8 model
    model = YOLO('yolov8n.pt')

    # Run tracking with ByteTrack
    # persist=True tells the tracker that the current frame is a sequence of the previous
    results = model.track(source=source_video, conf=0.3, iou=0.5, persist=True, tracker="bytetrack.yaml", show=False, stream=True)

    # Video writer setup
    cap = cv2.VideoCapture(source_video)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

    print(f"Processing ByteTrack on {source_video}...")
    
    for r in results:
        # Plot results on the frame
        im_array = r.plot()  # plot a BGR numpy array of predictions
        
        # Write the frame to the output video
        out.write(im_array)

    cap.release()
    out.release()
    print(f"ByteTrack result saved to {output_video}")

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
    output = os.path.join(data_dir, "bytetrack_result.mp4")
    
    run_bytetrack(source, output)
