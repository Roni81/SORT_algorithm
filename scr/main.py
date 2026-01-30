import cv2
import os
import sys
import numpy as np

# Adjust path to import from sibling directories
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from byte_track.run_byte import run_bytetrack
from deep_SORT.run_deep import run_deepsort
from SORT_BOT.run_bot import run_botsort

def get_video_properties(cap):
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    return width, height, fps

def resize_frame(frame, target_width, target_height):
    return cv2.resize(frame, (target_width, target_height))

def main():
    # Setup paths
    base_dir = os.path.dirname(current_dir)
    data_dir = os.path.join(base_dir, "data")
    
    # Verify data directory
    if not os.path.exists(data_dir):
        print(f"Error: Data directory not found at {data_dir}")
        return

    # Find input video
    video_files = [f for f in os.listdir(data_dir) if f.endswith(('.mp4', '.avi', '.mkv')) and not f.endswith('result.mp4')]
    if not video_files:
        print("Error: No input video file found in data directory.")
        return

    # Use the first valid video found
    input_video_name = video_files[0]
    input_video_path = os.path.join(data_dir, input_video_name)
    print(f"Input video: {input_video_path}")

    # Define output paths
    byte_out = os.path.join(data_dir, "bytetrack_result.mp4")
    deep_out = os.path.join(data_dir, "deepsort_result.mp4")
    bot_out = os.path.join(data_dir, "botsort_result.mp4")
    final_out = os.path.join(data_dir, "comparison_output.mp4")

    # 1. Run Trackers
    print("\n--- Starting ByteTrack ---")
    run_bytetrack(input_video_path, byte_out)
    
    print("\n--- Starting DeepSORT ---")
    run_deepsort(input_video_path, deep_out)
    
    print("\n--- Starting BoT-SORT ---")
    run_botsort(input_video_path, bot_out)

    # 2. Visualization (Combine Videos)
    print("\n--- Creating Comparison Video ---")
    
    cap_byte = cv2.VideoCapture(byte_out)
    cap_deep = cv2.VideoCapture(deep_out)
    cap_bot = cv2.VideoCapture(bot_out)

    if not (cap_byte.isOpened() and cap_deep.isOpened() and cap_bot.isOpened()):
        print("Error: Could not open one or more result videos.")
        return

    # Get properties from one of the videos (assuming all are same)
    w, h, fps = get_video_properties(cap_byte)
    
    # Calculate new dimensions for side-by-side (1/3 width each to fit in original width, or just stack 3 full width?)
    # Let's stack 3 videos horizontally, resizing if necessary to fit a reasonable screen or just keeping full resolution.
    # To avoid massive files, we'll resize each to 1/3 width of a standard HD frame or keep them 640x480.
    # Let's target a combined width of ~1920.
    
    target_single_width = 640
    target_single_height = int(h * (target_single_width / w))
    
    combined_width = target_single_width * 3
    combined_height = target_single_height
    
    # Add space for labels
    label_height = 50
    final_height = combined_height + label_height

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(final_out, fourcc, fps, (combined_width, final_height))

    while True:
        ret1, frame1 = cap_byte.read()
        ret2, frame2 = cap_deep.read()
        ret3, frame3 = cap_bot.read()

        if not (ret1 and ret2 and ret3):
            break

        # Resize frames
        f1 = resize_frame(frame1, target_single_width, target_single_height)
        f2 = resize_frame(frame2, target_single_width, target_single_height)
        f3 = resize_frame(frame3, target_single_width, target_single_height)

        # Concatenate horizontally
        row_frames = np.hstack((f1, f2, f3))

        # Create canvas with label space
        canvas = np.zeros((final_height, combined_width, 3), dtype=np.uint8)
        
        # Add labels
        cv2.putText(canvas, "ByteTrack", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(canvas, "DeepSORT", (target_single_width + 10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(canvas, "BoT-SORT", (target_single_width * 2 + 10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        # Place frames onto canvas
        canvas[label_height:, :, :] = row_frames

        out.write(canvas)
        # Optional: cv2.imshow("Comparison", canvas)
        # if cv2.waitKey(1) == ord('q'): break

    cap_byte.release()
    cap_deep.release()
    cap_bot.release()
    out.release()
    cv2.destroyAllWindows()

    print(f"\nSUCCESS: Comparison video saved to {final_out}")

if __name__ == "__main__":
    main()
