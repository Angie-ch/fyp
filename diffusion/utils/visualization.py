"""可视化工具函数"""
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import List, Optional, Tuple
import seaborn as sns


def plot_track_prediction(history_lon: np.ndarray, history_lat: np.ndarray,
                         pred_lon: np.ndarray, pred_lat: np.ndarray,
                         true_lon: np.ndarray, true_lat: np.ndarray,
                         save_path: Optional[str] = None,
                         title: str = "台风路径预测") -> None:
    """绘制台风路径预测图
    
    Args:
        history_lon: 历史经度
        history_lat: 历史纬度
        pred_lon: 预测经度
        pred_lat: 预测纬度
        true_lon: 真实经度
        true_lat: 真实纬度
        save_path: 保存路径
        title: 图标题
    """
    plt.figure(figsize=(12, 8))
    
    # 绘制历史轨迹
    plt.plot(history_lon, history_lat, 'b-o', label='历史轨迹', linewidth=2, markersize=6)
    
    # 绘制预测轨迹
    plt.plot(pred_lon, pred_lat, 'r--s', label='预测轨迹', linewidth=2, markersize=6)
    
    # 绘制真实轨迹
    plt.plot(true_lon, true_lat, 'g-^', label='真实轨迹', linewidth=2, markersize=6)
    
    # 标记起点和终点
    plt.scatter(history_lon[0], history_lat[0], c='blue', s=100, marker='*', 
                label='起点', zorder=5)
    plt.scatter(true_lon[-1], true_lat[-1], c='green', s=100, marker='*',
                label='真实终点', zorder=5)
    
    plt.xlabel('经度', fontsize=12)
    plt.ylabel('纬度', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图像已保存到: {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_ensemble_prediction(history_lon: np.ndarray, history_lat: np.ndarray,
                            ensemble_lon: np.ndarray, ensemble_lat: np.ndarray,
                            true_lon: np.ndarray, true_lat: np.ndarray,
                            save_path: Optional[str] = None,
                            title: str = "台风路径Ensemble预测") -> None:
    """绘制Ensemble预测图（扇形图）
    
    Args:
        history_lon: 历史经度
        history_lat: 历史纬度
        ensemble_lon: Ensemble预测经度 (num_samples, T)
        ensemble_lat: Ensemble预测纬度 (num_samples, T)
        true_lon: 真实经度
        true_lat: 真实纬度
        save_path: 保存路径
        title: 图标题
    """
    plt.figure(figsize=(14, 10))
    
    # 绘制历史轨迹
    plt.plot(history_lon, history_lat, 'b-o', label='历史轨迹', 
             linewidth=3, markersize=8, zorder=3)
    
    # 绘制ensemble成员（半透明）
    for i in range(ensemble_lon.shape[0]):
        if i == 0:
            plt.plot(ensemble_lon[i], ensemble_lat[i], 'r--', 
                    alpha=0.3, linewidth=1, label='Ensemble成员')
        else:
            plt.plot(ensemble_lon[i], ensemble_lat[i], 'r--', 
                    alpha=0.3, linewidth=1)
    
    # 绘制ensemble均值
    mean_lon = np.mean(ensemble_lon, axis=0)
    mean_lat = np.mean(ensemble_lat, axis=0)
    plt.plot(mean_lon, mean_lat, 'r-s', label='Ensemble均值', 
             linewidth=3, markersize=8, zorder=3)
    
    # 绘制真实轨迹
    plt.plot(true_lon, true_lat, 'g-^', label='真实轨迹', 
             linewidth=3, markersize=8, zorder=3)
    
    # 绘制不确定性椭圆
    for t in range(len(mean_lon)):
        std_lon = np.std(ensemble_lon[:, t])
        std_lat = np.std(ensemble_lat[:, t])
        
        from matplotlib.patches import Ellipse
        ellipse = Ellipse((mean_lon[t], mean_lat[t]), 
                         width=2*std_lon, height=2*std_lat,
                         alpha=0.2, color='red', zorder=1)
        plt.gca().add_patch(ellipse)
    
    # 标记点
    plt.scatter(history_lon[0], history_lat[0], c='blue', s=150, marker='*',
                label='起点', zorder=5, edgecolors='black')
    plt.scatter(true_lon[-1], true_lat[-1], c='green', s=150, marker='*',
                label='真实终点', zorder=5, edgecolors='black')
    
    plt.xlabel('经度', fontsize=14)
    plt.ylabel('纬度', fontsize=14)
    plt.title(title, fontsize=16, fontweight='bold')
    plt.legend(loc='best', fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Ensemble图像已保存到: {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_error_curves(timestep_errors: np.ndarray,
                     save_path: Optional[str] = None,
                     labels: Optional[List[str]] = None,
                     title: str = "预测误差随时间变化") -> None:
    """绘制误差曲线
    
    Args:
        timestep_errors: 时间步误差 (num_models, T) 或 (T,)
        save_path: 保存路径
        labels: 标签列表
        title: 图标题
    """
    plt.figure(figsize=(10, 6))
    
    if timestep_errors.ndim == 1:
        timestep_errors = timestep_errors[np.newaxis, :]
    
    if labels is None:
        labels = [f"Model {i+1}" for i in range(len(timestep_errors))]
    
    colors = plt.cm.Set1(np.linspace(0, 1, len(timestep_errors)))
    
    for i, (errors, label, color) in enumerate(zip(timestep_errors, labels, colors)):
        timesteps = np.arange(1, len(errors) + 1)
        plt.plot(timesteps, errors, 'o-', label=label, linewidth=2, 
                markersize=6, color=color)
    
    plt.xlabel('预测时间步', fontsize=12)
    plt.ylabel('平均轨迹误差 (km)', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"误差曲线已保存到: {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_training_history(train_losses: List[float],
                         val_losses: List[float],
                         save_path: Optional[str] = None,
                         title: str = "训练历史") -> None:
    """绘制训练历史
    
    Args:
        train_losses: 训练损失列表
        val_losses: 验证损失列表
        save_path: 保存路径
        title: 图标题
    """
    plt.figure(figsize=(10, 6))
    
    epochs = range(1, len(train_losses) + 1)
    
    plt.plot(epochs, train_losses, 'b-o', label='训练损失', linewidth=2, markersize=4)
    plt.plot(epochs, val_losses, 'r-s', label='验证损失', linewidth=2, markersize=4)
    
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"训练历史已保存到: {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_wind_comparison(pred_wind: np.ndarray,
                        true_wind: np.ndarray,
                        save_path: Optional[str] = None,
                        title: str = "风速预测对比") -> None:
    """绘制风速预测对比图
    
    Args:
        pred_wind: 预测风速 (T,)
        true_wind: 真实风速 (T,)
        save_path: 保存路径
        title: 图标题
    """
    plt.figure(figsize=(10, 6))
    
    timesteps = np.arange(1, len(pred_wind) + 1)
    
    plt.plot(timesteps, true_wind, 'g-o', label='真实风速', linewidth=2, markersize=6)
    plt.plot(timesteps, pred_wind, 'r--s', label='预测风速', linewidth=2, markersize=6)
    
    plt.xlabel('预测时间步', fontsize=12)
    plt.ylabel('风速 (m/s)', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"风速对比图已保存到: {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_uncertainty_quantiles(ensemble_predictions: np.ndarray,
                               true_values: np.ndarray,
                               feature_idx: int = 0,
                               feature_name: str = "经度",
                               save_path: Optional[str] = None) -> None:
    """绘制不确定性分位数图
    
    Args:
        ensemble_predictions: Ensemble预测 (num_samples, T)
        true_values: 真实值 (T,)
        feature_idx: 特征索引
        feature_name: 特征名称
        save_path: 保存路径
    """
    plt.figure(figsize=(12, 6))
    
    timesteps = np.arange(1, ensemble_predictions.shape[1] + 1)
    
    # 计算分位数
    median = np.median(ensemble_predictions, axis=0)
    q25 = np.percentile(ensemble_predictions, 25, axis=0)
    q75 = np.percentile(ensemble_predictions, 75, axis=0)
    q10 = np.percentile(ensemble_predictions, 10, axis=0)
    q90 = np.percentile(ensemble_predictions, 90, axis=0)
    
    # 绘制不确定性区间
    plt.fill_between(timesteps, q10, q90, alpha=0.2, color='red', label='10-90%区间')
    plt.fill_between(timesteps, q25, q75, alpha=0.3, color='red', label='25-75%区间')
    
    # 绘制中位数
    plt.plot(timesteps, median, 'r-', label='预测中位数', linewidth=2)
    
    # 绘制真实值
    plt.plot(timesteps, true_values, 'g-o', label='真实值', linewidth=2, markersize=6)
    
    plt.xlabel('预测时间步', fontsize=12)
    plt.ylabel(feature_name, fontsize=12)
    plt.title(f'{feature_name}预测不确定性', fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"不确定性图已保存到: {save_path}")
    else:
        plt.show()
    
    plt.close()


def setup_matplotlib():
    """设置matplotlib中文支持"""
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False


# 初始化
setup_matplotlib()

