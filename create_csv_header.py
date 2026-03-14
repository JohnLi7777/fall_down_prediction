import csv
import os


# 定义CSV表头（按关键点顺序排列）
headers = [
    "video_id", "label", "frame_index",
    # 鼻尖
    "nose_x", "nose_y",
    # 肩膀
    "left_shoulder_x", "left_shoulder_y",
    "right_shoulder_x", "right_shoulder_y",
    # 肘部
    "left_elbow_x", "left_elbow_y",
    "right_elbow_x", "right_elbow_y",
    # 手腕
    "left_wrist_x", "left_wrist_y",
    "right_wrist_x", "right_wrist_y",
    # 髋部
    "left_hip_x", "left_hip_y",
    "right_hip_x", "right_hip_y",
    # 膝盖
    "left_knee_x", "left_knee_y",
    "right_knee_x", "right_knee_y",
    # 脚踝
    "left_ankle_x", "left_ankle_y",
    "right_ankle_x", "right_ankle_y",
    # 脚跟
    "left_heel_x", "left_heel_y",
    "right_heel_x", "right_heel_y",
    # 脚趾
    "left_foot_index_x", "left_foot_index_y",
    "right_foot_index_x", "right_foot_index_y"
]

# 检查文件是否存在，不存在则写入表头
file_exists = os.path.isfile("fall_detection_keypoints_ad.csv")
with open("fall_detection_keypointsad.csv", 'a', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    if not file_exists:
        writer.writerow(headers)
