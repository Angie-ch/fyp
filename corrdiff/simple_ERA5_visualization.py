import xarray as xr
import matplotlib.pyplot as plt

# 加载 ERA5 数据
era5_data = xr.open_dataset('/Users/lucianoli/Documents/Graduation Project/Code/ERA5/ERA5_2018_26data/era5_pl_20180606.nc')

# 选择 2018-06-06T00:00:00 时刻和 1000 hPa 层的温度数据
era5_temperature = era5_data['u'].isel(valid_time=0, pressure_level=0)

# 绘制温度图
plt.figure(figsize=(10, 6))
plt.contourf(era5_temperature.longitude, era5_temperature.latitude, era5_temperature, cmap='viridis')
plt.title('ERA5 Temperature at 1000 hPa on 2018-06-06T00:00:00')
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.colorbar(label='u (K)')
plt.show()
