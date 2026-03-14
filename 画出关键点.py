import cv2
import mediapipe as mp
import os

# 仅初始化姿态检测相关模块
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_pose = mp.solutions.pose  # 姿态检测模型


def process_pose_only(image_path, output_path=None,
                      save_image=True, show_image=True):
    """
    功能：姿态检测（仅保留0号鼻尖、11-32号躯干/四肢关键点）
    - 隐藏1-10号头部点（不绘制、不输出坐标）
    - 隐藏0-10号关键点之间的连线
    - 骨骼连线：蓝色；0号鼻尖：红色；11-32号点：蓝色
    """
    # 处理输出路径
    if output_path is None:
        dir_name, file_name = os.path.split(image_path)
        name, ext = os.path.splitext(file_name)
        output_path = os.path.join(dir_name, f"{name}_pose_marked{ext}")

    # 读取图片并获取尺寸（用于坐标转换）
    image = cv2.imread(image_path)
    if image is None:
        print(f"❌ 无法读取图片: {image_path}")
        return None
    image_height, image_width, _ = image.shape
    annotated_image = image.copy()  # 用于绘制标记的图片副本

    # 转换为RGB（MediaPipe要求输入为RGB，OpenCV默认BGR）
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # -------------------------- 核心：姿态检测（隐藏1-10号点） --------------------------
    print("=" * 60)
    print("🏃 姿态检测结果（仅保留0号鼻尖、11-32号躯干/四肢关键点）")
    print("=" * 60)
    with mp_pose.Pose(
            static_image_mode=True,  # 静态图片模式
            model_complexity=2,  # 高精度模型（轻量可改为0）
            enable_segmentation=True,  # 禁用分割，降低算力
            min_detection_confidence=0.5
    ) as pose:

        results_pose = pose.process(image_rgb)

        if results_pose.pose_landmarks:
            # 1. 筛选需要保留的关键点（0号鼻尖 + 11-32号躯干/四肢点）
            kept_landmarks = []  # 存储保留的关键点信息（索引+坐标+身体部位）
            for idx, landmark in enumerate(results_pose.pose_landmarks.landmark):
                # 仅保留0号、11-32号点，跳过1-10号头部点
                if idx == 0 or (11 <= idx <= 32):
                    x_pixel = int(landmark.x * image_width)
                    y_pixel = int(landmark.y * image_height)
                    z_depth = landmark.z
                    part_name = mp_pose.PoseLandmark(idx).name
                    kept_landmarks.append({
                        "idx": idx,
                        "landmark": landmark,
                        "x_pixel": x_pixel,
                        "y_pixel": y_pixel,
                        "z_depth": z_depth,
                        "part_name": part_name
                    })

            # 2. 输出保留的关键点坐标（隐藏1-10号点）
            for info in kept_landmarks:
                idx = info["idx"]
                if idx == 0:
                    print(
                        f"  📌 鼻尖（关键点00，{info['part_name']}）：归一化坐标(x={info['landmark'].x:.4f}, y={info['landmark'].y:.4f} | 像素坐标({info['x_pixel']}, {info['y_pixel']})（红色标记） | 可见度{info['landmark'].visibility}")
                else:
                    print(info)
                    print(
                        f"  关键点{idx:02d}（{info['part_name']}）：归一化坐标(x={info['landmark'].x:.4f}, y={info['landmark'].y:.4f} | 像素坐标({info['x_pixel']}, {info['y_pixel']})（蓝色标记） | 可见度{info['landmark'].visibility}")

            # 3. 创建自定义绘制规范 - 隐藏1-10号点
            landmark_drawing_specs = {}
            for idx in range(33):
                if idx == 0:  # 鼻尖点
                    landmark_drawing_specs[idx] = mp_drawing.DrawingSpec(
                        color=(0, 0, 255),  # 红色（BGR格式）
                        thickness=3,
                        circle_radius=3
                    )
                elif idx == 16:  # 躯干和四肢点
                    landmark_drawing_specs[idx] = mp_drawing.DrawingSpec(
                        color=(0, 255, 0),  # 绿色
                        thickness=2,
                        circle_radius=2
                    )
                elif 11 <= idx <= 32:  # 躯干和四肢点
                    landmark_drawing_specs[idx] = mp_drawing.DrawingSpec(
                        color=(255, 0, 0),  # 绿色
                        thickness=2,
                        circle_radius=2
                    )
                else:  # 1-10号头部点 - 完全透明
                    landmark_drawing_specs[idx] = mp_drawing.DrawingSpec(
                        color=(0, 0, 0),  # 完全透明
                        thickness=0,
                        circle_radius=0
                    )

            # 4. 创建自定义连接 - 只保留11-32号点之间的连接
            # 获取所有原始连接
            all_connections = mp_pose.POSE_CONNECTIONS

            # 筛选连接：只保留两个端点都在11-32范围内的连接
            filtered_connections = []
            for connection in all_connections:
                start, end = connection
                # 只有当两个端点都在11-32范围内才保留
                if (start >= 11 and start <= 32) and (end >= 11 and end <= 32):
                    filtered_connections.append(connection)

            # 5. 绘制骨骼连线和关键点
            mp_drawing.draw_landmarks(
                image=annotated_image,
                landmark_list=results_pose.pose_landmarks,
                connections=filtered_connections,  # 使用筛选后的连接
                landmark_drawing_spec=landmark_drawing_specs,
                connection_drawing_spec=mp_drawing.DrawingSpec(
                    color=(255, 0, 0),  # 蓝色（BGR格式）
                    thickness=2
                )
            )

            # 6. 第二步：用OpenCV新增绘制黄色关键点（覆盖/补充MediaPipe的点，更醒目）
            # 定义黄色（BGR格式：(0, 255, 255)，OpenCV中颜色顺序为蓝-绿-红）
            YELLOW = (0, 255, 255)
            for info in kept_landmarks:
                idx = info["idx"]
                x = info["x_pixel"]
                y = info["y_pixel"]
                # 根据关键点类型调整黄色点的大小（鼻尖略大，其他点稍小）
                if idx == 0:  # 鼻尖：黄色实心圆（半径4，覆盖红色点）
                    cv2.circle(
                        img=annotated_image,
                        center=(x, y),
                        radius=4,  # 比MediaPipe的红色点大1px，确保覆盖
                        color=YELLOW,
                        thickness=-1  # -1表示实心圆
                    )
                else:  # 11-32号点：黄色实心圆（半径3，与蓝色点形成双圈效果）
                    cv2.circle(
                        img=annotated_image,
                        center=(x, y),
                        radius=3,
                        color=YELLOW,
                        thickness=-1
                    )

            print(f"\n✅ 已隐藏1-10号头部关键点（不绘制、不输出坐标）")
            print(f"✅ 已隐藏0-10号关键点之间的连线")
        else:
            print("❌ 未检测到人体姿态（请确保图片中有人体且姿态清晰）")

    # -------------------------- 保存与显示图片 --------------------------
    if save_image:
        cv2.imwrite(output_path, annotated_image)
        print(f"\n💾 标记图已保存至: {output_path}")

    if show_image:
        cv2.namedWindow('Pose Marked (Keep 0,11-32)', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('Pose Marked (Keep 0,11-32)', 800, 600)
        cv2.imshow('Pose Marked (Keep 0,11-32)', annotated_image)
        print("\n📺 按任意键关闭窗口...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return annotated_image


if __name__ == "__main__":
    # 替换为你的图片实际路径（相对路径或绝对路径均可）
    input_image_path = "ad_data/adl-15-cam0-rgb/adl-15-cam0-rgb-256.png"

    # 调用函数（按需调整save_image/show_image）
    process_pose_only(
        image_path=input_image_path,
        save_image=False,  # True=保存标记图，False=不保存
        show_image=True  # True=显示图片，False=不显示
    )