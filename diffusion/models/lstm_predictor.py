"""
LSTM预测模型
架构：Encoder-Decoder LSTM + Attention
输入：(batch, 6, 1024) embedding序列
输出：(batch, 6, 3) 未来路径 [lon, lat, wind]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class AttentionLayer(nn.Module):
    """注意力层"""
    
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, 
                decoder_hidden: torch.Tensor,
                encoder_outputs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            decoder_hidden: (B, hidden_dim)
            encoder_outputs: (B, seq_len, hidden_dim)
            
        Returns:
            context: (B, hidden_dim)
            attention_weights: (B, seq_len)
        """
        batch_size, seq_len, hidden_dim = encoder_outputs.size()
        
        # 扩展decoder_hidden以匹配序列长度
        decoder_hidden_expanded = decoder_hidden.unsqueeze(1).expand(-1, seq_len, -1)
        
        # 拼接
        combined = torch.cat([decoder_hidden_expanded, encoder_outputs], dim=2)
        
        # 计算注意力分数
        attention_scores = self.attention(combined).squeeze(2)  # (B, seq_len)
        
        # Softmax归一化
        attention_weights = F.softmax(attention_scores, dim=1)
        
        # 加权求和
        context = torch.bmm(attention_weights.unsqueeze(1), encoder_outputs).squeeze(1)
        
        return context, attention_weights


class LSTMPredictor(nn.Module):
    """LSTM台风路径预测器"""
    
    def __init__(self,
                 input_dim: int = 1024,
                 hidden_dim: int = 512,
                 num_layers: int = 3,
                 output_dim: int = 3,
                 dropout: float = 0.2,
                 use_attention: bool = True):
        """
        Args:
            input_dim: 输入维度（embedding维度）
            hidden_dim: LSTM隐藏层维度
            num_layers: LSTM层数
            output_dim: 输出维度 [lon, lat, wind]
            dropout: Dropout比率
            use_attention: 是否使用注意力机制
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.output_dim = output_dim
        self.use_attention = use_attention
        
        # Encoder
        self.encoder = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=False
        )
        
        # Decoder
        self.decoder = nn.LSTM(
            input_size=output_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=False
        )
        
        # Attention
        if use_attention:
            self.attention = AttentionLayer(hidden_dim)
            fc_input_dim = hidden_dim * 2
        else:
            fc_input_dim = hidden_dim
        
        # 输出层
        self.fc_out = nn.Sequential(
            nn.Linear(fc_input_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim)
        )
        
        # 初始化
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        for name, param in self.named_parameters():
            if 'weight' in name:
                if 'lstm' in name:
                    nn.init.xavier_uniform_(param)
                else:
                    nn.init.kaiming_normal_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0)
    
    def forward(self,
                input_embeddings: torch.Tensor,
                target_sequence: Optional[torch.Tensor] = None,
                teacher_forcing_ratio: float = 0.5) -> torch.Tensor:
        """
        Args:
            input_embeddings: (batch, seq_len, 1024) 历史embedding
            target_sequence: (batch, pred_len, 3) 目标序列（训练时使用）
            teacher_forcing_ratio: Teacher forcing比率
            
        Returns:
            predictions: (batch, pred_len, 3)
        """
        batch_size = input_embeddings.size(0)
        
        # Encoder
        encoder_outputs, (hidden, cell) = self.encoder(input_embeddings)
        # encoder_outputs: (batch, seq_len, hidden_dim)
        # hidden, cell: (num_layers, batch, hidden_dim)
        
        # 准备decoder输入
        if target_sequence is not None:
            pred_len = target_sequence.size(1)
        else:
            pred_len = 6  # 默认预测6步
        
        # 初始化decoder输入（使用零向量）
        decoder_input = torch.zeros(batch_size, 1, self.output_dim, 
                                    device=input_embeddings.device)
        
        decoder_hidden = hidden
        decoder_cell = cell
        
        predictions = []
        
        for t in range(pred_len):
            # Decoder step
            decoder_output, (decoder_hidden, decoder_cell) = self.decoder(
                decoder_input, (decoder_hidden, decoder_cell)
            )
            # decoder_output: (batch, 1, hidden_dim)
            
            # 获取当前隐藏状态
            current_hidden = decoder_output.squeeze(1)  # (batch, hidden_dim)
            
            # Attention
            if self.use_attention:
                context, _ = self.attention(current_hidden, encoder_outputs)
                # 拼接context和decoder输出
                combined = torch.cat([current_hidden, context], dim=1)
            else:
                combined = current_hidden
            
            # 预测
            prediction = self.fc_out(combined)  # (batch, 3)
            predictions.append(prediction.unsqueeze(1))
            
            # Teacher forcing
            if target_sequence is not None and torch.rand(1).item() < teacher_forcing_ratio:
                decoder_input = target_sequence[:, t:t+1, :]
            else:
                decoder_input = prediction.unsqueeze(1)
        
        # 拼接所有预测
        predictions = torch.cat(predictions, dim=1)  # (batch, pred_len, 3)
        
        return predictions
    
    def predict(self, input_embeddings: torch.Tensor, pred_len: int = 6) -> torch.Tensor:
        """预测模式（无teacher forcing）
        
        Args:
            input_embeddings: (batch, seq_len, 1024)
            pred_len: 预测长度
            
        Returns:
            predictions: (batch, pred_len, 3)
        """
        self.eval()
        with torch.no_grad():
            batch_size = input_embeddings.size(0)
            
            # Encoder
            encoder_outputs, (hidden, cell) = self.encoder(input_embeddings)
            
            decoder_input = torch.zeros(batch_size, 1, self.output_dim,
                                       device=input_embeddings.device)
            decoder_hidden = hidden
            decoder_cell = cell
            
            predictions = []
            
            for t in range(pred_len):
                decoder_output, (decoder_hidden, decoder_cell) = self.decoder(
                    decoder_input, (decoder_hidden, decoder_cell)
                )
                
                current_hidden = decoder_output.squeeze(1)
                
                if self.use_attention:
                    context, _ = self.attention(current_hidden, encoder_outputs)
                    combined = torch.cat([current_hidden, context], dim=1)
                else:
                    combined = current_hidden
                
                prediction = self.fc_out(combined)
                predictions.append(prediction.unsqueeze(1))
                
                decoder_input = prediction.unsqueeze(1)
            
            predictions = torch.cat(predictions, dim=1)
        
        return predictions


def test_lstm_predictor():
    """测试LSTM预测器"""
    print("测试LSTM预测器...")
    
    batch_size = 4
    seq_len = 6
    pred_len = 6
    input_dim = 1024
    
    model = LSTMPredictor(
        input_dim=input_dim,
        hidden_dim=512,
        num_layers=3,
        output_dim=3,
        use_attention=True
    )
    
    # 测试数据
    input_embeddings = torch.randn(batch_size, seq_len, input_dim)
    target_sequence = torch.randn(batch_size, pred_len, 3)
    
    # 前向传播
    predictions = model(input_embeddings, target_sequence, teacher_forcing_ratio=0.5)
    
    print(f"输入形状: {input_embeddings.shape}")
    print(f"目标形状: {target_sequence.shape}")
    print(f"预测形状: {predictions.shape}")
    
    assert predictions.shape == (batch_size, pred_len, 3), "输出形状不正确"
    
    # 测试预测模式
    predictions_eval = model.predict(input_embeddings, pred_len=6)
    print(f"预测模式输出形状: {predictions_eval.shape}")
    
    # 统计参数数量
    num_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数数量: {num_params:,}")
    
    print("LSTM预测器测试通过 ✓")


if __name__ == '__main__':
    test_lstm_predictor()

