import csv
import cv2
import mediapipe as mp
import os
from datetime import datetime

# 保留的关键点索引：0号鼻尖 + 11-16号 + 23-32号
KEPT_LANDMARK_INDICES = [0] + list(range(11, 17)) + list(range(23, 33))

# 对应的关键点名称（用于CSV表头）
LANDMARK_NAMES = [
    "nose",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_heel", "right_heel", "left_foot_index", "right_foot_index"
]


def create_csv_headers():
    """创建包含frame_id和关键点坐标的CSV表头"""
    headers = ["frame_index"]  # 添加frame_index作为第一列
    for name in LANDMARK_NAMES:
        headers.extend([f"{name}_x", f"{name}_y"])
    return headers


def detect_video(video_path):
    mp_pose = mp.solutions.pose
    mp_drawing = mp.solutions.drawing_utils
    pose = mp_pose.Pose(
        static_image_mode=False,  # 视频模式
        model_complexity=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    # 创建保存目录（如果不存在）
    csv_dir = './camera_data'
    os.makedirs(csv_dir, exist_ok=True)

    # 生成唯一的CSV文件名（基于时间戳）
    time = datetime.now().strftime('%Y%m%d_%H%M%S')
    csv_path = f"{csv_dir}/{time}.csv"

    # 创建新CSV文件并写入表头
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(create_csv_headers())

    # 打开视频或摄像头
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"无法打开输入源: {video_path}")
        return

    total_frames = 0  # 记录总处理帧数（包括未检测到的）

    print(f"开始处理，CSV文件已创建: {csv_path}")
    print(f"按 'q' 键停止...")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        total_frames += 1

        # 转换为RGB格式
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(image_rgb)

        if results.pose_landmarks:
            keypoints_data = [total_frames]

            # 按保留的关键点顺序提取坐标
            for idx in KEPT_LANDMARK_INDICES:
                landmark = results.pose_landmarks.landmark[idx]
                x, y = round(landmark.x, 4), round(landmark.y, 4)
                keypoints_data.extend([x, y])

            # 写入CSV
            with open(csv_path, 'a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(keypoints_data)

            # 在画面上绘制关键点
            mp_drawing.draw_landmarks(
                frame,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                connection_drawing_spec=mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2),
            )
        else:
            print(f"帧 {total_frames} 未检测到关键点，已跳过")

        cv2.putText(frame, f"Frame: {total_frames}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
        cv2.imshow('Pose Detection', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("处理结束，释放资源。")




if __name__ == "__main__":
    video_path = '202509090855.mp4'
    detect_video(video_path)


