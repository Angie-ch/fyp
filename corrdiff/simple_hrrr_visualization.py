import xarray as xr
import matplotlib.pyplot as plt
import numpy as np

# 加载 HRRR 生成的数据
hrrr_data = xr.open_dataset('generated_hrrr_output_fixed_v2.nc')

# 获取实际时间
actual_time = hrrr_data.time.values[0]
time_str = str(actual_time)[:19]  # 格式化为 YYYY-MM-DDTHH:MM:SS

# 选择第一个时间步和第一个集合成员的风速 U 分量
hrrr_u_wind = hrrr_data['prediction_10u'].isel(time=0, ensemble=0)

# 绘制风速 U 分量图
plt.figure(figsize=(10, 6))
plt.contourf(hrrr_data.lon, hrrr_data.lat, hrrr_u_wind, cmap='RdBu_r')
plt.title(f'HRRR Generated 10m U-wind Component (m/s)\nEnsemble Member 0, Time: {time_str}')
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.colorbar(label='U-wind (m/s)')
plt.show()

# 选择第一个时间步和第一个集合成员的风速 V 分量
hrrr_v_wind = hrrr_data['prediction_10v'].isel(time=0, ensemble=0)

# 绘制风速 V 分量图
plt.figure(figsize=(10, 6))
plt.contourf(hrrr_data.lon, hrrr_data.lat, hrrr_v_wind, cmap='RdBu_r')
plt.title(f'HRRR Generated 10m V-wind Component (m/s)\nEnsemble Member 0, Time: {time_str}')
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.colorbar(label='V-wind (m/s)')
plt.show()

# 计算并绘制风速大小
wind_speed = np.sqrt(hrrr_u_wind**2 + hrrr_v_wind**2)

plt.figure(figsize=(10, 6))
plt.contourf(hrrr_data.lon, hrrr_data.lat, wind_speed, cmap='viridis')
plt.title(f'HRRR Generated 10m Wind Speed (m/s)\nEnsemble Member 0, Time: {time_str}')
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.colorbar(label='Wind Speed (m/s)')
plt.show()

# 绘制真实值对比
truth_u_wind = hrrr_data['truth_10u'].isel(time=0)
truth_v_wind = hrrr_data['truth_10v'].isel(time=0)
truth_wind_speed = np.sqrt(truth_u_wind**2 + truth_v_wind**2)

# 创建对比图
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('HRRR Generated vs Truth Comparison', fontsize=16, fontweight='bold')

# 真实值 - U 分量
ax1 = axes[0, 0]
im1 = ax1.contourf(hrrr_data.lon, hrrr_data.lat, truth_u_wind, cmap='RdBu_r')
ax1.set_title('Truth: 10m U-wind (m/s)')
ax1.set_xlabel('Longitude')
ax1.set_ylabel('Latitude')
plt.colorbar(im1, ax=ax1, shrink=0.8)

# 预测值 - U 分量
ax2 = axes[0, 1]
im2 = ax2.contourf(hrrr_data.lon, hrrr_data.lat, hrrr_u_wind, cmap='RdBu_r')
ax2.set_title('Prediction: 10m U-wind (m/s)')
ax2.set_xlabel('Longitude')
ax2.set_ylabel('Latitude')
plt.colorbar(im2, ax=ax2, shrink=0.8)

# 真实值 - 风速
ax3 = axes[1, 0]
im3 = ax3.contourf(hrrr_data.lon, hrrr_data.lat, truth_wind_speed, cmap='viridis')
ax3.set_title('Truth: Wind Speed (m/s)')
ax3.set_xlabel('Longitude')
ax3.set_ylabel('Latitude')
plt.colorbar(im3, ax=ax3, shrink=0.8)

# 预测值 - 风速
ax4 = axes[1, 1]
im4 = ax4.contourf(hrrr_data.lon, hrrr_data.lat, wind_speed, cmap='viridis')
ax4.set_title('Prediction: Wind Speed (m/s)')
ax4.set_xlabel('Longitude')
ax4.set_ylabel('Latitude')
plt.colorbar(im4, ax=ax4, shrink=0.8)

plt.tight_layout()
plt.show()

# 打印统计信息
print("="*60)
print("HRRR GENERATED DATA STATISTICS")
print("="*60)
print(f"U-wind range: {hrrr_u_wind.min().values:.3f} to {hrrr_u_wind.max().values:.3f} m/s")
print(f"V-wind range: {hrrr_v_wind.min().values:.3f} to {hrrr_v_wind.max().values:.3f} m/s")
print(f"Wind speed range: {wind_speed.min().values:.3f} to {wind_speed.max().values:.3f} m/s")
print(f"Grid size: {hrrr_data.sizes['y']} x {hrrr_data.sizes['x']}")
print(f"Latitude range: {hrrr_data.lat.min().values:.3f} to {hrrr_data.lat.max().values:.3f}")
print(f"Longitude range: {hrrr_data.lon.min().values:.3f} to {hrrr_data.lon.max().values:.3f}")

# 计算误差
u_error = np.abs(hrrr_u_wind - truth_u_wind)
v_error = np.abs(hrrr_v_wind - truth_v_wind)
speed_error = np.abs(wind_speed - truth_wind_speed)

print(f"\nMean Absolute Error:")
print(f"U-wind MAE: {u_error.mean().values:.3f} m/s")
print(f"V-wind MAE: {v_error.mean().values:.3f} m/s")
print(f"Wind speed MAE: {speed_error.mean().values:.3f} m/s")

hrrr_data.close()
