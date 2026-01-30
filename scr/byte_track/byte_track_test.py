import cv2
import numpy as np
# YOLOX 및 ByteTrack 라이브러리가 설치되어 있다고 가정합니다.
from yolox.predictor import Predictor
from yolox.tracker.byte_tracker import BYTETracker

class VideoTracker:
    def __init__(self, model_path):
        # 1. 검출기 및 추적기 초기화 [cite: 378]
        self.detector = Predictor(model_path) 
        self.tracker = BYTETracker(track_thresh=0.6, match_thresh=0.8, track_buffer=30) # [cite: 396, 399]

    def process_video(self, video_source=0):
        cap = cv2.VideoCapture(video_source)
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break

            # 2. 객체 검출 (YOLOX 등) [cite: 297]
            outputs, img_info = self.detector.inference(frame)

            # 3. BYTE 알고리즘 적용 (고점수/저점수 2단계 매칭) [cite: 359, 361, 367]
            online_targets = self.tracker.update(outputs, [img_info['height'], img_info['width']], (img_info['height'], img_info['width']))

            # 4. 결과 시각화 및 타겟 고정 로직
            for t in online_targets:
                tlwh = t.tlwh # 박스 좌표
                tid = t.track_id # 고유 ID [cite: 357]
                # 여기서 특정 ID를 선택하여 로봇 제어 값으로 변환할 수 있습니다.
                cv2.rectangle(frame, (int(tlwh[0]), int(tlwh[1])), (int(tlwh[0]+tlwh[2]), int(tlwh[1]+tlwh[3])), (0, 255, 0), 2)
                cv2.putText(frame, f"ID:{tid}", (int(tlwh[0]), int(tlwh[1])), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            cv2.imshow("ByteTrack Test", frame)
            if cv2.waitKey(1) == ord('q'): break
        cap.release()