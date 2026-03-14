import torch
from matplotlib import pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, roc_auc_score
from sklearn.preprocessing import label_binarize
from torch import optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset, Subset
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import seaborn as sns
from tqdm import tqdm
from utils import *
from my_models import *

# 设置Matplotlib的字体参数
plt.rcParams['font.family'] = 'SimHei' # 使用黑体
plt.rcParams['axes.unicode_minus'] = False # 正常显示负号
# device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"使用设备：{device}")


class FallDetectionDataset(Dataset):
    def __init__(self, df, sequence_length=30):
        self.sequence_length = sequence_length

        #标准化特征
        self.scaler = StandardScaler()
        keypoint_columns = [col for col in df.columns if col not in ['video_id', 'label', 'frame_index']]
        df[keypoint_columns] = self.scaler.fit_transform(df[keypoint_columns])

        #按视频分组
        videos = df['video_id'].unique()
        print(videos)
        self.sequences = []
        self.labels = []

        for video in videos:
            video_data = df[df['video_id'] == video].sort_values('frame_index')
            # print(video_data)
            video_features = video_data[keypoint_columns].values
            # print(video_features)
            video_labels = video_data['label'].values
            # print(video_labels)

            # 创建序列
            for i in range(len(video_features) - sequence_length):
                self.sequences.append(video_features[i:i + sequence_length])
                # 使用序列最后一帧的标签作为整个序列的标签
                self.labels.append(video_labels[i + sequence_length - 1])

        self.sequences = np.array(self.sequences)
        self.labels = np.array(self.labels)

        # 在训练代码的FallDetectionDataset.__init__末尾添加
        scaler_params = {"mean": self.scaler.mean_, "scale": self.scaler.scale_}
        np.save("scaler_params.npy", scaler_params)  # 与预测代码中的SCALER_PATH一致
        # print(f"创建了 {len(self.sequences)} 个序列")

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        sequence = torch.FloatTensor(self.sequences[idx])
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return sequence, label

def train_model(model, train_loader, val_loader, criterion,
                optimizer, scheduler, num_epochs, patience):
    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []

    best_val_loss = float('inf')
    patience_counter = 0

    for epoch in range(num_epochs):
        model.train()

        running_loss = 0.0
        correct = 0
        total = 0
        # 获取当前学习率
        current_lr = optimizer.param_groups[0]['lr']
        print(f'Epoch [{epoch + 1}/{num_epochs}], 学习率: {current_lr:.6f}')

        train_loader_tqdm = tqdm(train_loader,
                                 desc=f"Epoch {epoch + 1}/{num_epochs}",
                                 leave=True)
        for sequences, labels in train_loader_tqdm:
            sequences = sequences.to(device)
            labels = labels.to(device)

            # 前向传播
            outputs = model(sequences)
            loss = criterion(outputs, labels)

            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # 统计
            running_loss += loss.item() * sequences.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            # 更新进度条的损失
            train_loader_tqdm.set_postfix(loss=running_loss / ((train_loader_tqdm.n + 1) * sequences.size(0)))

        train_loss = running_loss / len(train_loader.dataset)
        train_accuracy = 100 * correct / total
        train_losses.append(train_loss)
        train_accuracies.append(train_accuracy)

        # 验证阶段
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for sequences, labels in val_loader:
                sequences, labels = sequences.to(device), labels.to(device)
                outputs = model(sequences)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * sequences.size(0)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        val_loss = val_loss / len(val_loader.dataset)
        val_accuracy = 100 * correct / total
        val_losses.append(val_loss)
        val_accuracies.append(val_accuracy)

        # 学习率调整
        scheduler.step(val_loss)

        print(f'Epoch {epoch + 1}/{num_epochs}')
        print(f'Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val ACC: {val_accuracy:.4f}')
        print('-' * 60)

        # 早停检查
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # 保存最佳模型
            torch.save(model.state_dict(), 'best_model_transformer.pth')
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f'Early stopping at epoch {epoch + 1}')
                break

    return model, train_losses, val_losses, train_accuracies, val_accuracies

def evaluate_model(model, val_loader):
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for sequences, labels in val_loader:
            sequences, labels = sequences.to(device), labels.to(device)
            outputs = model(sequences)
            # 获取预测概率（使用softmax转换为概率）
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs.data, 1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    return all_labels, all_preds, all_probs # 返回标签、预测类别和预测概率


def plot_auc_curve(y_true, y_probs, class_names, model_name="模型"):
    """绘制多类别的AUC曲线"""
    # 将标签二值化（one-hot编码）
    n_classes = len(class_names)
    y_true_bin = label_binarize(y_true, classes=np.arange(n_classes))

    # 计算每个类别的ROC曲线和AUC
    fpr = dict()
    tpr = dict()
    roc_auc = dict()

    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_probs[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    # 计算微平均ROC曲线和AUC
    fpr["micro"], tpr["micro"], _ = roc_curve(y_true_bin.ravel(), y_probs.ravel())
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

    # 绘制所有类别的ROC曲线
    plt.figure(figsize=(10, 8))
    plt.plot(fpr["micro"], tpr["micro"],
             label=f'微平均 ROC曲线 (AUC = {roc_auc["micro"]:.3f})',
             color='deeppink', linestyle=':', linewidth=4)

    colors = ['aqua', 'darkorange', 'cornflowerblue']
    for i, color in zip(range(n_classes), colors):
        plt.plot(fpr[i], tpr[i], color=color, lw=2,
                 label=f'{class_names[i]} ROC曲线 (AUC = {roc_auc[i]:.3f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('假正例率 (FPR)')
    plt.ylabel('真正例率 (TPR)')
    plt.title(f'{model_name} 的ROC曲线和AUC值')
    plt.legend(loc="lower right")
    plt.savefig(f'{model_name}_auc_curve.png', dpi=300, bbox_inches='tight')
    plt.show()

    # 打印每个类别的AUC值
    print("\n各类别AUC值:")
    for i in range(n_classes):
        print(f'{class_names[i]}: {roc_auc[i]:.4f}')
    print(f'微平均AUC值: {roc_auc["micro"]:.4f}')

    return roc_auc




if __name__ == '__main__':
    same_seeds(522)
    file_path = 'fall_detection_keypoints.csv'
    # 设置序列长度
    SEQUENCE_LENGTH = 30
    num_epochs = 100
    batch_size = 32
    lr = 0.001
    patience = 12

    # data_analyze(file_path)

    df = pd.read_csv(file_path)
    keypoint_columns = [col for col in df.columns if col not in ['video_id', 'label', 'frame_index']]

    # 创建数据集
    full_dataset = FallDetectionDataset(df, SEQUENCE_LENGTH)
    # 划分训练集和测试集
    train_indices, val_indices = train_test_split(
        range(len(full_dataset)),
        test_size=0.2,
        random_state=42,
        stratify=full_dataset.labels,
    )

    train_dataset = Subset(full_dataset, train_indices)
    val_dataset = Subset(full_dataset, val_indices)

    # 数据加载器
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    print(f"训练集大小: {len(train_dataset)}")
    print(f"验证集大小: {len(val_dataset)}")

    # 创建模型
    input_size = len(keypoint_columns)
    print(input_size)
    # model = FallDetectionLSTM(input_size,64,1).to(device)
    # model = FallDetectionLSTMS(input_size, 128, 1).to(device)
    model = FallDetectionTransformer(input_size,32,4,3).to(device)
    print(model)

    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, min_lr=0.000001)

    model, train_losses, val_losses, train_accuracies, val_accuracies = train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs, patience)

    # 加载之前保存的最佳模型参数（best_model_LSTM.pth）
    model.load_state_dict(torch.load('best_model_transformer.pth'))
    # 确保模型处于评估模式（与原代码中 evaluate_model 内的 model.eval() 不冲突，双重保障）
    model.eval()

    # 评估模型
    true_labels, predictions, probabilities = evaluate_model(model, val_loader)

    # 将 Python 列表转为 NumPy 数组
    true_labels = np.array(true_labels)
    probabilities = np.array(probabilities)

    # 计算准确率
    accuracy = np.mean(np.array(true_labels) == np.array(predictions))
    print(f'验证集准确率: {accuracy:.4f}')

    # 分类报告
    print("\n分类报告:")
    print(classification_report(true_labels, predictions, target_names=['正常', '正在摔倒', '完全摔倒']))

    # 混淆矩阵
    cm = confusion_matrix(true_labels, predictions)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['正常', '正在摔倒', '完全摔倒'],
                yticklabels=['正常', '正在摔倒', '完全摔倒'])
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    plt.title('验证集混淆矩阵')
    # plt.savefig('Transformer_confusion_matrix.png', dpi=300, bbox_inches='tight')  # 保存混淆矩阵
    # plt.savefig('LSTM_confusion_matrix.png', dpi=300, bbox_inches='tight')
    # plt.show()

    # 绘制AUC曲线
    plot_auc_curve(true_labels, probabilities, ['正常', '正在摔倒', '完全摔倒'],
                   model_name="LSTM")


    # 绘制训练历史
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(train_accuracies, label='训练准确率')
    plt.plot(val_accuracies, label='验证准确率')
    plt.title('模型准确率')
    plt.xlabel('迭代次数')
    plt.ylabel('准确率 (%)')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(train_losses, label='训练损失')
    plt.plot(val_losses, label='验证损失')
    plt.title('模型损失')
    plt.xlabel('迭代次数')
    plt.ylabel('损失')
    plt.legend()

    plt.tight_layout()
    # plt.savefig('Transformer_training_history.png', dpi=300, bbox_inches='tight')  # 保存训练历史图表
    # plt.savefig('LSTM_training_history.png', dpi=300, bbox_inches='tight')
    # plt.show()











