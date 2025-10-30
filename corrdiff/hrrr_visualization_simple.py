import xarray as xr
import matplotlib.pyplot as plt
import numpy as np

# 加载 HRRR 生成的数据
hrrr_data = xr.open_dataset('generated_hrrr_output_fixed_v2.nc')

# 选择第一个时间步和第一个集合成员的风速 U 分量
hrrr_u_wind = hrrr_data['prediction_10u'].isel(time=0, ensemble=0)

# 获取实际时间
actual_time = hrrr_data.time.values[0]
time_str = str(actual_time)[:19]  # 格式化为 YYYY-MM-DDTHH:MM:SS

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

hrrr_data.close()
