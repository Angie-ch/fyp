"""
Diffusion预测模型
架构：条件DDPM + 1D UNet去噪网络
条件：历史embedding (6, 1024) -> flatten (6144,)
生成：未来轨迹 (24, 3) -> flatten (72,)
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Tuple
from tqdm import tqdm

from .unet1d import UNet1D


class DiffusionPredictor(nn.Module):
    """条件Diffusion预测器"""
    
    def __init__(self,
                 output_dim: int = 72,
                 condition_dim: int = 6144,
                 hidden_dim: int = 256,
                 num_layers: int = 4,
                 time_embed_dim: int = 128,
                 dropout: float = 0.1,
                 num_timesteps: int = 1000,
                 beta_schedule: str = 'linear',
                 beta_start: float = 0.0001,
                 beta_end: float = 0.02):
        """
        Args:
            output_dim: 输出维度 (24 * 3 = 72)
            condition_dim: 条件维度 (6 * 1024 = 6144)
            hidden_dim: UNet隐藏维度
            num_layers: UNet层数
            time_embed_dim: 时间嵌入维度
            dropout: Dropout比率
            num_timesteps: 扩散步数
            beta_schedule: beta调度方式
            beta_start: beta起始值
            beta_end: beta结束值
        """
        super().__init__()
        
        self.output_dim = output_dim
        self.condition_dim = condition_dim
        self.num_timesteps = num_timesteps
        
        # UNet去噪网络
        self.denoising_network = UNet1D(
            input_dim=output_dim,
            condition_dim=condition_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            time_embed_dim=time_embed_dim,
            dropout=dropout
        )
        
        # 创建beta调度
        if beta_schedule == 'linear':
            betas = torch.linspace(beta_start, beta_end, num_timesteps)
        elif beta_schedule == 'cosine':
            betas = self._cosine_beta_schedule(num_timesteps)
        else:
            raise ValueError(f"未知的beta调度: {beta_schedule}")
        
        # 预计算扩散参数
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1), alphas_cumprod[:-1]])
        
        # 注册为buffer（不会被优化）
        self.register_buffer('betas', betas)
        self.register_buffer('alphas', alphas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)
        
        # 计算后验分布参数
        self.register_buffer(
            'posterior_variance',
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )
        
        self.register_buffer(
            'sqrt_alphas_cumprod',
            torch.sqrt(alphas_cumprod)
        )
        
        self.register_buffer(
            'sqrt_one_minus_alphas_cumprod',
            torch.sqrt(1.0 - alphas_cumprod)
        )
    
    def _cosine_beta_schedule(self, timesteps: int, s: float = 0.008) -> torch.Tensor:
        """余弦beta调度"""
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * np.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)
    
    def q_sample(self, x_start: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        """前向扩散过程：q(x_t | x_0)
        
        Args:
            x_start: (B, D) 初始数据
            t: (B,) 时间步
            noise: (B, D) 噪声（如果为None则随机生成）
            
        Returns:
            x_t: (B, D) 扩散后的数据
        """
        if noise is None:
            noise = torch.randn_like(x_start)
        
        sqrt_alpha_cumprod_t = self.sqrt_alphas_cumprod[t]
        sqrt_one_minus_alpha_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t]
        
        # 扩展维度以匹配
        sqrt_alpha_cumprod_t = sqrt_alpha_cumprod_t[:, None]
        sqrt_one_minus_alpha_cumprod_t = sqrt_one_minus_alpha_cumprod_t[:, None]
        
        # x_t = sqrt(alpha_cumprod) * x_0 + sqrt(1 - alpha_cumprod) * noise
        x_t = sqrt_alpha_cumprod_t * x_start + sqrt_one_minus_alpha_cumprod_t * noise
        
        return x_t
    
    def p_losses(self, x_start: torch.Tensor, t: torch.Tensor, condition: torch.Tensor, 
                 noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        """计算扩散损失
        
        Args:
            x_start: (B, D) 真实数据
            t: (B,) 时间步
            condition: (B, C) 条件
            noise: (B, D) 噪声
            
        Returns:
            loss: 标量
        """
        if noise is None:
            noise = torch.randn_like(x_start)
        
        # 前向扩散
        x_noisy = self.q_sample(x_start, t, noise)
        
        # 预测噪声
        predicted_noise = self.denoising_network(x_noisy, t, condition)
        
        # 计算损失（预测噪声 vs 真实噪声）
        loss = nn.functional.mse_loss(predicted_noise, noise)
        
        return loss
    
    def forward(self, x_start: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """训练时的前向传播
        
        Args:
            x_start: (B, D) 真实数据
            condition: (B, C) 条件
            
        Returns:
            loss: 标量
        """
        batch_size = x_start.size(0)
        device = x_start.device
        
        # 随机采样时间步
        t = torch.randint(0, self.num_timesteps, (batch_size,), device=device).long()
        
        # 计算损失
        loss = self.p_losses(x_start, t, condition)
        
        return loss
    
    @torch.no_grad()
    def p_sample(self, x: torch.Tensor, t: int, condition: torch.Tensor) -> torch.Tensor:
        """单步去噪采样：p(x_{t-1} | x_t)
        
        Args:
            x: (B, D) 当前噪声数据
            t: 时间步
            condition: (B, C) 条件
            
        Returns:
            x_prev: (B, D) 去噪后的数据
        """
        batch_size = x.size(0)
        device = x.device
        
        # 时间步tensor
        t_tensor = torch.full((batch_size,), t, device=device, dtype=torch.long)
        
        # 预测噪声
        predicted_noise = self.denoising_network(x, t_tensor, condition)
        
        # 计算参数
        alpha_t = self.alphas[t]
        alpha_cumprod_t = self.alphas_cumprod[t]
        beta_t = self.betas[t]
        
        # 预测x_0
        x_0_pred = (x - torch.sqrt(1 - alpha_cumprod_t) * predicted_noise) / torch.sqrt(alpha_cumprod_t)
        
        if t > 0:
            noise = torch.randn_like(x)
            posterior_variance_t = self.posterior_variance[t]
            
            # 计算均值
            x_prev = (1 / torch.sqrt(alpha_t)) * (
                x - (beta_t / torch.sqrt(1 - alpha_cumprod_t)) * predicted_noise
            )
            
            # 添加噪声
            x_prev = x_prev + torch.sqrt(posterior_variance_t) * noise
        else:
            x_prev = x_0_pred
        
        return x_prev
    
    @torch.no_grad()
    def sample(self, condition: torch.Tensor, num_samples: int = 1, method: str = 'ddpm') -> torch.Tensor:
        """生成样本
        
        Args:
            condition: (B, C) 条件
            num_samples: 每个条件生成的样本数
            method: 采样方法 ('ddpm' 或 'ddim')
            
        Returns:
            samples: (num_samples, B, D) 生成的样本
        """
        batch_size = condition.size(0)
        device = condition.device
        
        all_samples = []
        
        for _ in range(num_samples):
            # 从纯噪声开始
            x = torch.randn(batch_size, self.output_dim, device=device)
            
            if method == 'ddpm':
                # DDPM采样
                for t in reversed(range(self.num_timesteps)):
                    x = self.p_sample(x, t, condition)
            elif method == 'ddim':
                # DDIM采样（更快）
                x = self.ddim_sample(x, condition)
            else:
                raise ValueError(f"未知采样方法: {method}")
            
            all_samples.append(x)
        
        samples = torch.stack(all_samples, dim=0)
        return samples
    
    @torch.no_grad()
    def ddim_sample(self, x: torch.Tensor, condition: torch.Tensor, 
                    num_steps: int = 50, eta: float = 0.0) -> torch.Tensor:
        """DDIM采样（确定性，更快）
        
        Args:
            x: (B, D) 初始噪声
            condition: (B, C) 条件
            num_steps: 采样步数
            eta: 随机性参数（0=确定性）
            
        Returns:
            x: (B, D) 生成的样本
        """
        # 创建采样时间步
        skip = self.num_timesteps // num_steps
        timesteps = list(range(0, self.num_timesteps, skip))
        timesteps.reverse()
        
        batch_size = x.size(0)
        device = x.device
        
        for i, t in enumerate(timesteps):
            t_tensor = torch.full((batch_size,), t, device=device, dtype=torch.long)
            
            # 预测噪声
            predicted_noise = self.denoising_network(x, t_tensor, condition)
            
            # 预测x_0
            alpha_cumprod_t = self.alphas_cumprod[t]
            x_0_pred = (x - torch.sqrt(1 - alpha_cumprod_t) * predicted_noise) / torch.sqrt(alpha_cumprod_t)
            
            if i < len(timesteps) - 1:
                t_prev = timesteps[i + 1]
                alpha_cumprod_t_prev = self.alphas_cumprod[t_prev]
            else:
                alpha_cumprod_t_prev = torch.tensor(1.0, device=device)
            
            # 计算方向
            sigma_t = eta * torch.sqrt(
                (1 - alpha_cumprod_t_prev) / (1 - alpha_cumprod_t) *
                (1 - alpha_cumprod_t / alpha_cumprod_t_prev)
            )
            
            direction = torch.sqrt(1 - alpha_cumprod_t_prev - sigma_t ** 2) * predicted_noise
            
            noise = torch.randn_like(x) if eta > 0 else 0
            
            x = torch.sqrt(alpha_cumprod_t_prev) * x_0_pred + direction + sigma_t * noise
        
        return x


def test_diffusion_predictor():
    """测试Diffusion预测器"""
    print("测试Diffusion预测器...")
    
    batch_size = 4
    output_dim = 72
    condition_dim = 6144
    
    model = DiffusionPredictor(
        output_dim=output_dim,
        condition_dim=condition_dim,
        hidden_dim=256,
        num_layers=4,
        num_timesteps=1000
    )
    
    # 测试数据
    x_start = torch.randn(batch_size, output_dim)
    condition = torch.randn(batch_size, condition_dim)
    
    # 训练模式
    model.train()
    loss = model(x_start, condition)
    print(f"训练损失: {loss.item():.6f}")
    
    # 采样模式
    model.eval()
    samples = model.sample(condition, num_samples=3, method='ddpm')
    print(f"生成样本形状: {samples.shape}")
    
    assert samples.shape == (3, batch_size, output_dim), "样本形状不正确"
    
    # DDIM采样
    x_init = torch.randn(batch_size, output_dim)
    sample_ddim = model.ddim_sample(x_init, condition, num_steps=50)
    print(f"DDIM样本形状: {sample_ddim.shape}")
    
    # 统计参数
    num_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数数量: {num_params:,}")
    
    print("Diffusion预测器测试通过 ✓")


if __name__ == '__main__':
    test_diffusion_predictor()

