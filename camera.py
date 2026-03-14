import csv
import cv2
import mediapipe as mp
import os
import torch
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.preprocessing import StandardScaler
import torch.nn as nn
# 导入你的模型定义（需与训练时的my_models.py保持一致）
from my_models import FallDetectionLSTM  # 确保FallDetectionLSTM类定义正确

# --------------------------
# 1. 配置参数（需与训练时保持一致）
# --------------------------
WINDOW_SIZE = 30  # 滑动窗口大小（必须与训练时SEQUENCE_LENGTH相同）
INPUT_SIZE = 34  # 输入特征数（17个关键点×2个坐标，与训练时keypoint_columns数量一致）
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "best_model.pth"  # 训练好的模型路径
SCALER_PATH = "scaler_params.npy"  # 训练时保存的StandardScaler参数路径（需提前从训练代码中导出）

# 保留的关键点索引和名称（与视频采集代码一致）
KEPT_LANDMARK_INDICES = [0] + list(range(11, 17)) + list(range(23, 33))
LANDMARK_NAMES = [
    "nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee",
    "right_knee", "left_ankle", "right_ankle", "left_heel", "right_heel",
    "left_foot_index", "right_foot_index"
]
# 构建关键点列名（与训练时keypoint_columns一致）
KEYPOINT_COLUMNS = []
for name in LANDMARK_NAMES:
    KEYPOINT_COLUMNS.extend([f"{name}_x", f"{name}_y"])

# 标签映射（改为英文，与视频显示对应）
LABEL_MAP = {0: "Normal", 1: "Falling", 2: "Fallen"}
# 标签颜色（绿色=正常，黄色=正在摔倒，红色=完全摔倒，保持不变）
LABEL_COLOR = {0: (0, 255, 0), 1: (0, 255, 255), 2: (0, 0, 255)}


# --------------------------
# 2. 加载模型和标准化参数
# --------------------------
def load_model_and_scaler():
    """加载训练好的模型和StandardScaler参数"""
    # 加载模型
    model = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    model.to(DEVICE)
    model.eval()  # 切换为评估模式
    # 加载StandardScaler参数（需提前从训练代码中导出，见下方说明）
    scaler = StandardScaler()
    if os.path.exists(SCALER_PATH):
        scaler_params = np.load(SCALER_PATH, allow_pickle=True).item()
        scaler.mean_ = scaler_params["mean"]
        scaler.scale_ = scaler_params["scale"]
    else:
        raise FileNotFoundError(f"请先从训练代码中导出Scaler参数到{SCALER_PATH}")
    return model, scaler


# --------------------------
# 3. 滑动窗口预测核心类
# --------------------------
class SlidingWindowPredictor:
    def __init__(self, window_size, model, scaler):
        self.window_size = window_size
        self.model = model
        self.scaler = scaler
        self.frame_cache = []  # 缓存窗口内的帧数据（每个元素是单帧的关键点字典）
        self.current_video_id = f"video_{datetime.now().strftime('%Y%m%d_%H%M%S')}"  # 当前视频标识

    def add_frame(self, frame_index, keypoints):
        """添加单帧数据到缓存，返回是否已满足窗口大小"""
        # 构造单帧数据（包含video_id、label、frame_index、关键点）
        frame_data = {
            "video_id": self.current_video_id,
            "label": 0,  # 预测时无需真实标签，用0占位
            "frame_index": frame_index,
        }
        # 补充关键点坐标
        for col, val in zip(KEYPOINT_COLUMNS, keypoints):
            frame_data[col] = val
        # 添加到缓存，保持窗口大小
        self.frame_cache.append(frame_data)
        if len(self.frame_cache) > self.window_size:
            self.frame_cache.pop(0)  # 移除最旧帧
        # 返回是否缓存满30帧
        return len(self.frame_cache) == self.window_size

    def predict(self):
        """对当前窗口数据进行预测，返回预测标签"""
        if len(self.frame_cache) < self.window_size:
            return None  # 窗口未满，不预测

        # 1. 转换缓存为DataFrame（适配模型输入格式）
        window_df = pd.DataFrame(self.frame_cache)
        # 2. 标准化关键点数据（使用训练时的Scaler）
        window_df[KEYPOINT_COLUMNS] = self.scaler.transform(window_df[KEYPOINT_COLUMNS])
        # 3. 提取特征序列（shape: (1, window_size, input_size)）
        feature_sequence = window_df[KEYPOINT_COLUMNS].values[np.newaxis, :, :]
        # 4. 转换为Tensor并送设备
        input_tensor = torch.FloatTensor(feature_sequence).to(DEVICE)
        # 5. 模型推理
        with torch.no_grad():
            output = self.model(input_tensor)
            _, pred_label = torch.max(output, 1)
        # 6. 返回预测标签（转为Python整数）
        return pred_label.item()


# --------------------------
# 4. 视频处理与实时预测
# --------------------------
def process_video_with_prediction(video_path):
    # 初始化MediaPipe姿态检测
    mp_pose = mp.solutions.pose
    mp_drawing = mp.solutions.drawing_utils
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    # 加载模型和Scaler
    model, scaler = load_model_and_scaler()
    # 初始化滑动窗口预测器
    predictor = SlidingWindowPredictor(
        window_size=WINDOW_SIZE,
        model=model,
        scaler=scaler
    )

    # 打开视频
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ 无法打开视频文件: {video_path}")
        return
    # 创建窗口
    cv2.namedWindow("Fall Detection - Real-time Prediction", cv2.WINDOW_NORMAL)  # 创建可调整大小的窗口
    cv2.resizeWindow("Fall Detection - Real-time Prediction", 1200, 800)  # 设置窗口大小为800x600
    # 视频参数（用于保存输出视频，可选）
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # 初始化视频写入器（可选，用于保存带预测结果的视频）
    output_video_path = f"./output_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    total_frames = 0  # 总处理帧数
    current_pred = None  # 当前预测标签
    print(f"📹 开始处理视频: {video_path}")
    print(f"⌛ 请等待{WINDOW_SIZE}帧以启动预测...")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break  # 视频结束

        total_frames += 1
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(frame_rgb)
        keypoints = []  # 存储当前帧的关键点坐标（按KEYPOINT_COLUMNS顺序）

        # --------------------------
        # 步骤1：提取当前帧关键点
        # --------------------------
        if results.pose_landmarks:
            # 按保留的关键点索引提取x/y坐标
            for idx in KEPT_LANDMARK_INDICES:
                landmark = results.pose_landmarks.landmark[idx]
                keypoints.extend([round(landmark.x, 4), round(landmark.y, 4)])
            # 绘制关键点和骨骼（可选，便于观察）
            mp_drawing.draw_landmarks(
                frame,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                connection_drawing_spec=mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2)
            )
        else:
            print(f"⚠️  帧 {total_frames} 未检测到关键点，跳过")
            # 若未检测到关键点，用NaN填充（后续模型会忽略，或可根据前一帧插值）
            keypoints = [np.nan] * len(KEYPOINT_COLUMNS)

        # --------------------------
        # 步骤2：滑动窗口预测
        # --------------------------
        if not np.any(np.isnan(keypoints)):  # 仅用有效关键点帧更新窗口
            # 添加当前帧到窗口缓存，判断是否满30帧
            window_ready = predictor.add_frame(
                frame_index=total_frames,
                keypoints=keypoints
            )
            # 窗口满则进行预测
            if window_ready:
                current_pred = predictor.predict()

        # --------------------------
        # 步骤3：在画面渲染预测结果（改为英文显示）
        # --------------------------
        if current_pred is not None:
            # 渲染标签到右上角（背景半透明，便于观察）
            label_text = f"Status: {LABEL_MAP[current_pred]}"  # 中文“状态”改为“Status”
            # 绘制半透明背景矩形
            text_size = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)[0]
            text_x = width - text_size[0] - 20  # 右对齐，距边缘20px
            text_y = 40  # 距顶部40px
            cv2.rectangle(
                frame,
                (text_x - 10, text_y - text_size[1] - 10),
                (text_x + text_size[0] + 10, text_y + 10),
                LABEL_COLOR[current_pred],
                -1,
                cv2.LINE_AA
            )
            # 绘制文字（黑色，与背景对比）
            cv2.putText(
                frame,
                label_text,
                (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 0),
                2,
                cv2.LINE_AA
            )
        else:
            # 窗口未满时显示等待提示（中文改为英文）
            init_text = f"Initializing...({len(predictor.frame_cache)}/{WINDOW_SIZE} frames)"
            cv2.putText(
                frame,
                init_text,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

        # --------------------------
        # 步骤4：显示与保存（可选）
        # --------------------------
        cv2.imshow("Fall Detection - Real-time Prediction", frame)  # 窗口标题保持英文
        out.write(frame)  # 保存带预测结果的视频

        # 按'q'退出
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("🛑 用户手动停止")
            break

    # 释放资源
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    pose.close()
    print(f"✅ 处理完成！输出视频已保存至: {output_video_path}")


# --------------------------
# 5. 关键补充：从训练代码中导出Scaler参数
# --------------------------
# （需在训练代码的FallDetectionDataset类中添加以下代码，训练时保存Scaler）
# 在FallDetectionDataset的__init__函数末尾添加：
# scaler_params = {"mean": self.scaler.mean_, "scale": self.scaler.scale_}
# np.save(SCALER_PATH, scaler_params)
# 注意：SCALER_PATH需与本代码中的路径一致


# --------------------------
# 6. 运行入口
# --------------------------
if __name__ == "__main__":
    # 待处理的视频路径（可替换为摄像头0）
    VIDEO_PATH = "falls.mp4"
    # 若用摄像头实时预测，将VIDEO_PATH改为0
    # VIDEO_PATH = 0
    process_video_with_prediction(VIDEO_PATH)