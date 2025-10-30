"""
1D UNet去噪网络
用于Diffusion模型的去噪
"""

import torch
import torch.nn as nn
import math
from typing import Optional


class SinusoidalPositionEmbedding(nn.Module):
    """正弦位置编码（时间步编码）"""
    
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
    
    def forward(self, time: torch.Tensor) -> torch.Tensor:
        """
        Args:
            time: (batch,) 时间步
            
        Returns:
            embeddings: (batch, dim)
        """
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat([embeddings.sin(), embeddings.cos()], dim=-1)
        return embeddings


class ResidualBlock(nn.Module):
    """残差块"""
    
    def __init__(self, in_channels: int, out_channels: int, time_embed_dim: int, dropout: float = 0.1):
        super().__init__()
        
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_embed_dim, out_channels)
        )
        
        # 确保通道数能被组数整除
        num_groups = min(8, in_channels)
        while in_channels % num_groups != 0:
            num_groups -= 1
        num_groups = max(1, num_groups)
        
        num_groups_out = min(8, out_channels)
        while out_channels % num_groups_out != 0:
            num_groups_out -= 1
        num_groups_out = max(1, num_groups_out)
        
        self.block1 = nn.Sequential(
            nn.GroupNorm(num_groups, in_channels),
            nn.SiLU(),
            nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1)
        )
        
        self.block2 = nn.Sequential(
            nn.GroupNorm(num_groups_out, out_channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1)
        )
        
        if in_channels != out_channels:
            self.shortcut = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        else:
            self.shortcut = nn.Identity()
    
    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, L)
            time_emb: (B, time_embed_dim)
            
        Returns:
            out: (B, C, L)
        """
        h = self.block1(x)
        
        # 添加时间嵌入
        time_emb = self.time_mlp(time_emb)
        h = h + time_emb[:, :, None]
        
        h = self.block2(h)
        
        return h + self.shortcut(x)


class AttentionBlock(nn.Module):
    """自注意力块"""
    
    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        
        self.num_heads = num_heads
        
        # 确保通道数能被组数整除
        num_groups = min(8, channels)
        while channels % num_groups != 0:
            num_groups -= 1
        num_groups = max(1, num_groups)
        
        self.norm = nn.GroupNorm(num_groups, channels)
        self.qkv = nn.Conv1d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv1d(channels, channels, kernel_size=1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, L)
            
        Returns:
            out: (B, C, L)
        """
        B, C, L = x.shape
        
        h = self.norm(x)
        qkv = self.qkv(h)
        
        # 分离q, k, v
        qkv = qkv.reshape(B, 3, self.num_heads, C // self.num_heads, L)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        
        # Attention
        q = q.permute(0, 1, 3, 2)  # (B, num_heads, C//num_heads, L)
        k = k.permute(0, 1, 3, 2)
        v = v.permute(0, 1, 3, 2)
        
        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(C // self.num_heads)
        attn = torch.softmax(attn, dim=-1)
        
        out = torch.matmul(attn, v)
        out = out.permute(0, 1, 3, 2).reshape(B, C, L)
        
        out = self.proj(out)
        
        return x + out


class UNet1D(nn.Module):
    """1D UNet去噪网络"""
    
    def __init__(self,
                 input_dim: int = 72,
                 condition_dim: int = 6144,
                 hidden_dim: int = 256,
                 num_layers: int = 4,
                 time_embed_dim: int = 128,
                 dropout: float = 0.1):
        """
        Args:
            input_dim: 输入维度（噪声数据维度）
            condition_dim: 条件维度（历史embedding维度）
            hidden_dim: 隐藏层维度
            num_layers: 层数
            time_embed_dim: 时间嵌入维度
            dropout: Dropout比率
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.condition_dim = condition_dim
        
        # 时间嵌入
        self.time_embed = nn.Sequential(
            SinusoidalPositionEmbedding(time_embed_dim),
            nn.Linear(time_embed_dim, time_embed_dim * 4),
            nn.SiLU(),
            nn.Linear(time_embed_dim * 4, time_embed_dim)
        )
        
        # 条件嵌入
        self.condition_embed = nn.Sequential(
            nn.Linear(condition_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )
        
        # 输入投影
        self.input_proj = nn.Conv1d(1, hidden_dim, kernel_size=1)
        
        # Encoder
        self.encoder_blocks = nn.ModuleList()
        self.encoder_attentions = nn.ModuleList()
        
        channels = [hidden_dim * (2 ** i) for i in range(num_layers)]
        
        for i in range(num_layers):
            in_ch = channels[i] if i == 0 else channels[i-1]
            out_ch = channels[i]
            
            self.encoder_blocks.append(
                ResidualBlock(in_ch, out_ch, time_embed_dim, dropout)
            )
            
            if i >= 2:  # 在较深层添加attention
                self.encoder_attentions.append(AttentionBlock(out_ch))
            else:
                self.encoder_attentions.append(nn.Identity())
        
        # Bottleneck
        self.bottleneck = nn.Sequential(
            ResidualBlock(channels[-1], channels[-1], time_embed_dim, dropout),
            AttentionBlock(channels[-1]),
            ResidualBlock(channels[-1], channels[-1], time_embed_dim, dropout)
        )
        
        # Decoder
        self.decoder_blocks = nn.ModuleList()
        self.decoder_attentions = nn.ModuleList()
        
        for i in range(num_layers):
            # 第一个decoder block不需要skip connection
            if i == 0:
                in_ch = channels[-(i+1)]
            else:
                # 后续blocks有skip connection，输入通道加倍
                in_ch = channels[-(i+1)] + channels[-(i+1)]
            
            # 输出通道逐渐减小
            if i < num_layers - 1:
                out_ch = channels[-(i+2)]
            else:
                out_ch = hidden_dim
            
            self.decoder_blocks.append(
                ResidualBlock(in_ch, out_ch, time_embed_dim, dropout)
            )
            
            # 在较深层添加attention
            if num_layers - i >= 2:
                self.decoder_attentions.append(AttentionBlock(out_ch))
            else:
                self.decoder_attentions.append(nn.Identity())
        
        # 输出投影
        num_groups_out = min(8, hidden_dim)
        while hidden_dim % num_groups_out != 0:
            num_groups_out -= 1
        num_groups_out = max(1, num_groups_out)
        
        self.output_proj = nn.Sequential(
            nn.GroupNorm(num_groups_out, hidden_dim),
            nn.SiLU(),
            nn.Conv1d(hidden_dim, 1, kernel_size=1)
        )
    
    def forward(self, x: torch.Tensor, t: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, input_dim) 噪声数据
            t: (batch,) 时间步
            condition: (batch, condition_dim) 条件（历史embedding）
            
        Returns:
            noise_pred: (batch, input_dim) 预测的噪声
        """
        # 时间嵌入
        time_emb = self.time_embed(t)
        
        # 条件嵌入
        cond_emb = self.condition_embed(condition)
        
        # 输入处理：(B, D) -> (B, 1, D) -> (B, C, D)
        x = x.unsqueeze(1)  # (B, 1, D)
        h = self.input_proj(x)  # (B, hidden_dim, D)
        
        # 添加条件
        h = h + cond_emb.unsqueeze(-1)
        
        # Encoder
        encoder_features = []
        for block, attn in zip(self.encoder_blocks, self.encoder_attentions):
            h = block(h, time_emb)
            h = attn(h)
            encoder_features.append(h)
        
        # Bottleneck
        h = self.bottleneck[0](h, time_emb)
        h = self.bottleneck[1](h)
        h = self.bottleneck[2](h, time_emb)
        
        # Decoder
        for i, (block, attn) in enumerate(zip(self.decoder_blocks, self.decoder_attentions)):
            # Skip connection (从第二个decoder block开始)
            if i > 0 and i <= len(encoder_features) - 1:
                skip_idx = -(i+1)
                if skip_idx >= -len(encoder_features):
                    skip = encoder_features[skip_idx]
                    h = torch.cat([h, skip], dim=1)
            
            h = block(h, time_emb)
            h = attn(h)
        
        # 输出
        out = self.output_proj(h)
        out = out.squeeze(1)  # (B, D)
        
        return out


def test_unet1d():
    """测试UNet1D"""
    print("测试UNet1D...")
    
    batch_size = 4
    input_dim = 72
    condition_dim = 6144
    
    model = UNet1D(
        input_dim=input_dim,
        condition_dim=condition_dim,
        hidden_dim=256,
        num_layers=4,
        time_embed_dim=128
    )
    
    # 测试数据
    x = torch.randn(batch_size, input_dim)
    t = torch.randint(0, 1000, (batch_size,))
    condition = torch.randn(batch_size, condition_dim)
    
    # 前向传播
    noise_pred = model(x, t, condition)
    
    print(f"输入形状: {x.shape}")
    print(f"时间步形状: {t.shape}")
    print(f"条件形状: {condition.shape}")
    print(f"输出形状: {noise_pred.shape}")
    
    assert noise_pred.shape == x.shape, "输出形状不正确"
    
    # 统计参数
    num_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数数量: {num_params:,}")
    
    print("UNet1D测试通过 ✓")


if __name__ == '__main__':
    test_unet1d()

