import xarray as xr
import matplotlib.pyplot as plt
import numpy as np

# 加载 ERA5 数据
print("Loading ERA5 data...")
era5_data = xr.open_dataset('D:/ERA5_2018_merged/era5_merged_20180606.nc')

# 选择 2018-06-06T00:00:00 时刻的 10m U 风分量数据（地面风速）
era5_u_wind = era5_data['u10m'].isel(valid_time=0)

# 加载 HRRR 生成的数据
print("Loading HRRR data...")
hrrr_data = xr.open_dataset('generated_hrrr_output_fixed_v2.nc')

# 获取实际时间
actual_time = hrrr_data.time.values[0]
time_str = str(actual_time)[:19]

# 选择第一个时间步和第一个集合成员的风速 U 分量
hrrr_u_wind = hrrr_data['prediction_10u'].isel(time=0, ensemble=0)

# 计算共同的颜色范围，确保两个图使用相同的颜色刻度
u_min = min(era5_u_wind.min().values, hrrr_u_wind.min().values)
u_max = max(era5_u_wind.max().values, hrrr_u_wind.max().values)

print(f"ERA5 U-wind range: {era5_u_wind.min().values:.3f} to {era5_u_wind.max().values:.3f} m/s")
print(f"HRRR U-wind range: {hrrr_u_wind.min().values:.3f} to {hrrr_u_wind.max().values:.3f} m/s")
print(f"Common range: {u_min:.3f} to {u_max:.3f} m/s")

# 创建对比图
fig, axes = plt.subplots(1, 2, figsize=(20, 8))
fig.suptitle('ERA5 vs HRRR Generated U-wind Component Comparison', fontsize=16, fontweight='bold')

# ERA5 数据
ax1 = axes[0]
im1 = ax1.contourf(era5_u_wind.longitude, era5_u_wind.latitude, era5_u_wind, 
                   levels=20, cmap='RdBu_r', vmin=u_min, vmax=u_max)
ax1.set_title('ERA5 10m U-wind\n2018-06-06T00:00:00')
ax1.set_xlabel('Longitude')
ax1.set_ylabel('Latitude')
plt.colorbar(im1, ax=ax1, shrink=0.8, label='U-wind (m/s)')

# HRRR 数据
ax2 = axes[1]
im2 = ax2.contourf(hrrr_data.lon, hrrr_data.lat, hrrr_u_wind, 
                   levels=20, cmap='RdBu_r', vmin=u_min, vmax=u_max)
ax2.set_title(f'HRRR Generated U-wind\nEnsemble Member 0, Time: {time_str}')
ax2.set_xlabel('Longitude')
ax2.set_ylabel('Latitude')
plt.colorbar(im2, ax=ax2, shrink=0.8, label='U-wind (m/s)')

plt.tight_layout()
plt.show()

# 同样对比 V 风分量
print("\nComparing V-wind components...")

# ERA5 V 风分量（10m地面风速）
era5_v_wind = era5_data['v10m'].isel(valid_time=0)

# HRRR V 风分量
hrrr_v_wind = hrrr_data['prediction_10v'].isel(time=0, ensemble=0)

# 计算共同的颜色范围
v_min = min(era5_v_wind.min().values, hrrr_v_wind.min().values)
v_max = max(era5_v_wind.max().values, hrrr_v_wind.max().values)

print(f"ERA5 V-wind range: {era5_v_wind.min().values:.3f} to {era5_v_wind.max().values:.3f} m/s")
print(f"HRRR V-wind range: {hrrr_v_wind.min().values:.3f} to {hrrr_v_wind.max().values:.3f} m/s")
print(f"Common range: {v_min:.3f} to {v_max:.3f} m/s")

# 创建 V 风分量对比图
fig, axes = plt.subplots(1, 2, figsize=(20, 8))
fig.suptitle('ERA5 vs HRRR Generated V-wind Component Comparison', fontsize=16, fontweight='bold')

# ERA5 V 风分量
ax1 = axes[0]
im1 = ax1.contourf(era5_v_wind.longitude, era5_v_wind.latitude, era5_v_wind, 
                   levels=20, cmap='RdBu_r', vmin=v_min, vmax=v_max)
ax1.set_title('ERA5 10m V-wind\n2018-06-06T00:00:00')
ax1.set_xlabel('Longitude')
ax1.set_ylabel('Latitude')
plt.colorbar(im1, ax=ax1, shrink=0.8, label='V-wind (m/s)')

# HRRR V 风分量
ax2 = axes[1]
im2 = ax2.contourf(hrrr_data.lon, hrrr_data.lat, hrrr_v_wind, 
                   levels=20, cmap='RdBu_r', vmin=v_min, vmax=v_max)
ax2.set_title(f'HRRR Generated V-wind\nEnsemble Member 0, Time: {time_str}')
ax2.set_xlabel('Longitude')
ax2.set_ylabel('Latitude')
plt.colorbar(im2, ax=ax2, shrink=0.8, label='V-wind (m/s)')

plt.tight_layout()
plt.show()

# 对比风速大小
print("\nComparing wind speed...")

# 计算风速大小
era5_wind_speed = np.sqrt(era5_u_wind**2 + era5_v_wind**2)
hrrr_wind_speed = np.sqrt(hrrr_u_wind**2 + hrrr_v_wind**2)

# 计算共同的颜色范围
speed_min = min(era5_wind_speed.min().values, hrrr_wind_speed.min().values)
speed_max = max(era5_wind_speed.max().values, hrrr_wind_speed.max().values)

print(f"ERA5 wind speed range: {era5_wind_speed.min().values:.3f} to {era5_wind_speed.max().values:.3f} m/s")
print(f"HRRR wind speed range: {hrrr_wind_speed.min().values:.3f} to {hrrr_wind_speed.max().values:.3f} m/s")
print(f"Common range: {speed_min:.3f} to {speed_max:.3f} m/s")

# 创建风速对比图
fig, axes = plt.subplots(1, 2, figsize=(20, 8))
fig.suptitle('ERA5 vs HRRR Generated Wind Speed Comparison', fontsize=16, fontweight='bold')

# ERA5 风速
ax1 = axes[0]
im1 = ax1.contourf(era5_u_wind.longitude, era5_u_wind.latitude, era5_wind_speed, 
                   levels=20, cmap='viridis', vmin=speed_min, vmax=speed_max)
ax1.set_title('ERA5 10m Wind Speed\n2018-06-06T00:00:00')
ax1.set_xlabel('Longitude')
ax1.set_ylabel('Latitude')
plt.colorbar(im1, ax=ax1, shrink=0.8, label='Wind Speed (m/s)')

# HRRR 风速
ax2 = axes[1]
im2 = ax2.contourf(hrrr_data.lon, hrrr_data.lat, hrrr_wind_speed, 
                   levels=20, cmap='viridis', vmin=speed_min, vmax=speed_max)
ax2.set_title(f'HRRR Generated Wind Speed\nEnsemble Member 0, Time: {time_str}')
ax2.set_xlabel('Longitude')
ax2.set_ylabel('Latitude')
plt.colorbar(im2, ax=ax2, shrink=0.8, label='Wind Speed (m/s)')

plt.tight_layout()
plt.show()

# 打印统计信息
print("\n" + "="*60)
print("COMPARISON STATISTICS")
print("="*60)
print(f"ERA5 U-wind: {era5_u_wind.min().values:.3f} to {era5_u_wind.max().values:.3f} m/s")
print(f"HRRR U-wind: {hrrr_u_wind.min().values:.3f} to {hrrr_u_wind.max().values:.3f} m/s")
print(f"ERA5 V-wind: {era5_v_wind.min().values:.3f} to {era5_v_wind.max().values:.3f} m/s")
print(f"HRRR V-wind: {hrrr_v_wind.min().values:.3f} to {hrrr_v_wind.max().values:.3f} m/s")
print(f"ERA5 Wind Speed: {era5_wind_speed.min().values:.3f} to {era5_wind_speed.max().values:.3f} m/s")
print(f"HRRR Wind Speed: {hrrr_wind_speed.min().values:.3f} to {hrrr_wind_speed.max().values:.3f} m/s")

# 关闭数据集
era5_data.close()
hrrr_data.close()

print("\nComparison completed!")
