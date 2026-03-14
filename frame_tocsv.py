import csv
import cv2
import mediapipe as mp
import os
import glob

mp_pose = mp.solutions.pose
# 指定文件夹路径
folder_path = 'ad_data'
# 支持的图片文件类型
image_extensions = ('*.png')

# 遍历文件夹
for root, dirs, files in os.walk(folder_path):
    for dir_name in dirs:
        # 遍历所有图片
        for extension in image_extensions:
            time_mark = 1
            for image_path in glob.glob(os.path.join(os.path.join(root, dir_name), extension)):
                image = cv2.imread(image_path)
                if image is None:
                    continue
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

                with mp_pose.Pose(
                            static_image_mode=True,  # 静态图片模式
                            model_complexity=2,  # 高精度模型（轻量可改为0）
                            enable_segmentation=False,  # 分割
                            min_detection_confidence=0.5
                ) as pose:
                    results_pose = pose.process(image_rgb)
                    if results_pose.pose_landmarks:
                        # print(results_pose.pose_landmarks)
                        # 1. 筛选需要保留的关键点（0号鼻尖 + 11-32号躯干/四肢点）
                        kept_landmarks = []  # 存储保留的关键点信息（索引+坐标+身体部位）
                        video_id = os.path.basename(image_path).split('-')[0] + os.path.basename(image_path).split('-')[1]
                        keypoints_data = [video_id, 0, time_mark]
                        time_mark = time_mark + 1
                        for idx, landmark in enumerate(results_pose.pose_landmarks.landmark):
                            # 跳过1-10号头部点,17-22号手部点
                            if idx == 0 or (11 <= idx <= 16) or (23 <= idx <= 32):
                                part_name = mp_pose.PoseLandmark(idx).name
                                x, y = round(landmark.x, 4), round(landmark.y, 4)
                                keypoints_data.extend([x, y])
                                # print(keypoints_data)
                                kept_landmarks.append({
                                    "idx": idx,
                                    "landmark": landmark,
                                    "part_name": part_name
                                })

                        with open("fall_detection_keypointsad.csv", 'a', newline='', encoding='utf-8') as f:
                            writer = csv.writer(f)
                            # 写入数据行
                            writer.writerow(keypoints_data)
                    else:
                        time_mark = time_mark + 1
                        print(image_path)
                        # # 2. 输出保留的关键点坐标
                        # for info in kept_landmarks:
                        #     idx = info["idx"]
                        #     # print(info)
                        #     '''
                        #     info格式：
                        #         {'idx': 32, 'landmark': x: 0.630039334
                        #         y: 0.680524647
                        #         z: 0.225996211
                        #         visibility: 0.726597786,
                        #         'part_name': 'RIGHT_FOOT_INDEX'}
                        #     '''
                        #     print(
                        #         f"  关键点{idx:02d}（{info['part_name']}）：归一化坐标(x={info['landmark'].x:.4f}, y={info['landmark'].y:.4f}）")


