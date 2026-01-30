import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge
# ByteTrack 관련 라이브러리 임포트 필요

class ObjectFollowerNode(Node):
    def __init__(self):
        super().__init__('object_follower_node')
        self.bridge = CvBridge()
        self.tracker = BYTETracker(track_thresh=0.6, track_buffer=30) # [cite: 396, 399]
        
        # 구독자: 카메라 이미지 [cite: 356]
        self.image_sub = self.create_subscription(Image, '/camera/image_raw', self.image_callback, 10)
        # 발행자: 로봇 속도 제어
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        
        self.target_id = None # 고정할 타겟 ID

    def image_callback(self, msg):
        # 1. ROS 이미지를 OpenCV로 변환
        cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        
        # 2. ByteTrack 업데이트 (검출 결과 outputs가 있다고 가정) [cite: 359]
        # (실제 구현 시 detector.inference() 결과가 필요함)
        online_targets = self.tracker.update(outputs, img_info, img_size)

        twist = Twist()
        for target in online_targets:
            # 첫 번째 발견된 객체를 추종 대상으로 고정하거나 특정 ID를 추적
            if self.target_id is None: self.target_id = target.track_id
            
            if target.track_id == self.target_id:
                # 3. 객체 중심점 기반 제어 로직 (간단한 예시)
                center_x = target.tlwh[0] + target.tlwh[2] / 2
                img_center = msg.width / 2
                
                # 가로 중심에서 벗어난 만큼 회전 속도 결정
                error_x = img_center - center_x
                twist.angular.z = error_x * 0.005 # P-제어 게인
                
                # 객체 크기(거리)에 따라 전진 속도 결정
                target_height = target.tlwh[3]
                if target_height < 300: # 너무 멀면 전진
                    twist.linear.x = 0.2
                else: # 가까우면 정지
                    twist.linear.x = 0.0
                
                break # 타겟을 찾았으므로 루프 종료
        
        # 4. 속도 명령 발행
        self.cmd_vel_pub.publish(twist)

def main():
    rclpy.init()
    node = ObjectFollowerNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()