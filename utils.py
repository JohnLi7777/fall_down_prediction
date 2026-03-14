import torch
import numpy as np
import pandas as pd

def same_seeds(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def data_analyze(file_path):
    df = pd.read_csv(file_path)
    print(f'数据集形状：{df.shape}')
    print(f"标签分布：\n{df['label'].value_counts()}")

    keypoint_columns = [col for col in df.columns if col not in ['video_id', 'label', 'frame_index']]
    print(f"特征数量：{len(keypoint_columns)}")