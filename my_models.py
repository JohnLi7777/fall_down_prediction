import math
import torch.nn.functional as F
import torch.nn as nn
import torch

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

class FallDetectionLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=2, num_classes=3, dropout=0.5):
        super(FallDetectionLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # LSTM层
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=dropout,
            bidirectional=True
        )

        # 批归一化
        self.bn1 = nn.BatchNorm1d(hidden_size)

        # 全连接层
        self.fc1 = nn.Linear(hidden_size, 64)
        self.bn2 = nn.BatchNorm1d(64)
        self.dropout1 = nn.Dropout(dropout)

        self.fc2 = nn.Linear(64, 32)
        self.bn3 = nn.BatchNorm1d(32)
        self.dropout2 = nn.Dropout(dropout)

        self.fc3 = nn.Linear(32, num_classes)

        # 激活函数
        self.relu = nn.ReLU()

    def forward(self, x):
        # LSTM前向传播
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(device)

        out, _ = self.lstm(x, (h0, c0))
        # 只取最后一个时间步的输出
        out = out[:, -1, :]

        # 批归一化和全连接层
        out = self.bn1(out)
        out = self.relu(out)

        out = self.fc1(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.dropout1(out)

        out = self.fc2(out)
        out = self.bn3(out)
        out = self.relu(out)
        out = self.dropout2(out)

        out = self.fc3(out)
        return out


class FallDetectionLSTMS(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=2, num_classes=3, dropout=0.5):
        super(FallDetectionLSTMS, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        # 新增：标记是否为双向LSTM（后续初始化h0/c0和调整全连接层需用到）
        self.bidirectional = True
        # 计算方向数（双向为2，单向为1）
        self.num_directions = 2 if self.bidirectional else 1

        # LSTM层：保持bidirectional=True
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True,  # 输入格式：(batch_size, seq_len, input_size)
            dropout=dropout,
            bidirectional=self.bidirectional  # 双向开启
        )

        # 批归一化：输入维度 = hidden_size × num_directions（双向输出翻倍）
        self.bn1 = nn.BatchNorm1d(hidden_size * self.num_directions)

        # 全连接层1：输入维度 = hidden_size × num_directions（匹配LSTM输出）
        self.fc1 = nn.Linear(hidden_size * self.num_directions, 64)
        self.bn2 = nn.BatchNorm1d(64)
        self.dropout1 = nn.Dropout(dropout)

        self.fc2 = nn.Linear(64, 32)
        self.bn3 = nn.BatchNorm1d(32)
        self.dropout2 = nn.Dropout(dropout)

        self.fc3 = nn.Linear(32, num_classes)

        # 激活函数
        self.relu = nn.ReLU()

    def forward(self, x):
        # 1. 初始化LSTM隐藏状态h0和c0
        # 关键修改：h0的第一个维度 = num_layers × num_directions（双向需乘以2）
        h0 = torch.zeros(
            self.num_layers * self.num_directions,  # 层数×方向数（如2层双向则为4）
            x.size(0),  # batch_size（自动匹配输入批次）
            self.hidden_size  # 隐藏层维度
        ).to(device)

        c0 = torch.zeros(
            self.num_layers * self.num_directions,  # 同h0的第一个维度
            x.size(0),
            self.hidden_size
        ).to(device)

        # 2. LSTM前向传播：输出out的格式为 (batch_size, seq_len, hidden_size × num_directions)
        out, _ = self.lstm(x, (h0, c0))

        # 3. 取最后一个时间步的输出：仅保留 (batch_size, hidden_size × num_directions)
        out = out[:, -1, :]  # 去掉seq_len维度

        # 4. 后续批归一化和全连接层（已匹配翻倍后的维度）
        out = self.bn1(out)
        out = self.relu(out)

        out = self.fc1(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.dropout1(out)

        out = self.fc2(out)
        out = self.bn3(out)
        out = self.relu(out)
        out = self.dropout2(out)

        out = self.fc3(out)
        return out


class PositionalEncoding(nn.Module):
    """正弦余弦位置编码：为序列注入时序位置信息"""

    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        # 计算位置编码矩阵 (max_len, d_model)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)  # 偶数维度用正弦
        pe[:, 0, 1::2] = torch.cos(position * div_term)  # 奇数维度用余弦
        self.register_buffer('pe', pe)  # 非参数缓冲区，不参与训练

    def forward(self, x):
        # x shape: (seq_len, batch_size, d_model)
        x = x + self.pe[:x.size(0)]  # 加入位置编码
        return self.dropout(x)


class FallDetectionTransformer(nn.Module):
    def __init__(self, input_size, d_model=64, nhead=4, num_layers=2, num_classes=3, dropout=0.3):
        super(FallDetectionTransformer, self).__init__()
        self.d_model = d_model  # Transformer特征维度

        # 1. 输入特征映射：将原始关键点特征(input_size)映射到Transformer维度(d_model)
        self.input_proj = nn.Linear(input_size, d_model)
        self.input_norm = nn.LayerNorm(d_model)  # 输入层归一化

        # 2. 位置编码：注入时序信息
        self.pos_encoder = PositionalEncoding(d_model, max_len=30, dropout=dropout)

        # 3. Transformer Encoder层
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,  # 注意力头数（需能被d_model整除）
            dim_feedforward=128,  # 前馈网络隐藏层维度
            dropout=dropout,
            batch_first=False  # 输入格式为(seq_len, batch_size, d_model)
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)

        # 4. 帧级注意力聚合：学习对不同帧的关注度（类似关键帧提取）
        self.frame_attention = nn.Linear(d_model, 1)

        # 5. 分类头（带残差连接的全连接层）
        self.fc1 = nn.Linear(d_model, 32)
        self.fc_norm = nn.LayerNorm(32)
        self.fc2 = nn.Linear(32, num_classes)

        self.dropout = nn.Dropout(dropout)
        self.act = nn.LeakyReLU(0.1)

    def forward(self, x):
        # x shape: (batch_size, seq_len, input_size) 例如(32, 30, 34)

        # 输入映射与归一化
        x = self.input_proj(x)  # (batch_size, seq_len, d_model)
        x = self.input_norm(x)
        x = self.act(x)

        # 转换为Transformer需要的格式：(seq_len, batch_size, d_model)
        x = x.permute(1, 0, 2)  # (seq_len, batch_size, d_model)

        # 加入位置编码
        x = self.pos_encoder(x)  # (seq_len, batch_size, d_model)

        # Transformer Encoder前向传播
        x = self.transformer_encoder(x)  # (seq_len, batch_size, d_model)

        # 帧级注意力聚合：对所有帧的特征加权求和
        attn_weights = F.softmax(self.frame_attention(x).squeeze(-1), dim=0)  # (seq_len, batch_size)
        x = torch.sum(attn_weights.unsqueeze(-1) * x, dim=0)  # (batch_size, d_model)

        # 分类头（带残差连接）
        residual = self.fc1(x)  # (batch_size, 32)
        x = self.fc_norm(residual)
        x = self.act(x)
        x = self.dropout(x)
        x = x + residual  # 残差连接

        out = self.fc2(x)  # (batch_size, num_classes)
        return out