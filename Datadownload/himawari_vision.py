import xarray as xr
import matplotlib.pyplot as plt
import numpy as np
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# 配置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================================
# ⭐ 可配置变量（修改这些变量来可视化不同的数据）
# ============================================================================

# 【数据路径配置】
DATA_FILE = r'D:\\Himawari\\2018\\20180208_1200\\NC_H08_20180208_1200_R21_FLDK.02401_02401.nc'

# 【可用的Himawari-8数据变量（可修改以下变量）】
# 红外波段（亮温，单位：K）：
# 'tbb_08'  - Band 8 (6.2 μm) - 水汽通道，用于识别高层大气特征
# 'tbb_09'  - Band 9 (6.9 μm) - 水汽通道
# 'tbb_10'  - Band 10 (7.3 μm) - 水汽通道
# 'tbb_11'  - Band 11 (8.6 μm) - 短波红外，沙尘检测
# 'tbb_13'  - Band 13 (10.4 μm) - 长波红外，云顶温度、台风强度
# 'tbb_14'  - Band 14 (11.2 μm) - 长波红外窗区，标准云图
# 'tbb_15'  - Band 15 (12.3 μm) - 长波红外窗区
# 'tbb_16'  - Band 16 (13.3 μm) - 二氧化碳吸收，云顶高度

# 可见光波段（反射率，单位：%）：
# 'albedo_01' - Band 1 (0.47 μm) - 可见光蓝，气溶胶、海洋
# 'albedo_02' - Band 2 (0.51 μm) - 可见光蓝绿
# 'albedo_03' - Band 3 (0.64 μm) - 可见光红，标准可见光影像

# 太阳角度（单位：度）：
# 'SAZ' - 太阳方位角
# 'SOZ' - 太阳天顶角（光照强度）

# 【选定的变量】（修改此行来可视化不同的波段）
SELECTED_VAR = 'tbb_13'  # 默认：Band 13 红外窗区亮温

# 【亮温数据有效范围】（仅红外波段使用）
TBB_VALID_MIN = 100   # 最小有效亮温值
TBB_VALID_MAX = 320   # 最大有效亮温值

# 【可视化显示范围】（根据波段自动调整）
# 注意：如果是albedo，会自动设置为0-100%；如果是tbb，使用下面的值
# Band 8-10 (水汽):    vmin=180, vmax=260
# Band 11 (短波红外):  vmin=240, vmax=320
# Band 13-16 (长波):   vmin=180, vmax=310
DISPLAY_VMIN_IR = 200    # 红外波段显示范围
DISPLAY_VMAX_IR = 300
DISPLAY_VMIN_VIS = 0     # 可见光波段显示范围（反射率0-100%）
DISPLAY_VMAX_VIS = 100

# 【地理显示范围】（经度-纬度）
# 东亚-西太平洋: [100, 180, 0, 60]
# 西北太平洋:    [120, 160, 10, 40]
# 中国区域:      [70, 140, 15, 55]
# 日本-菲律宾:   [120, 145, 20, 45]
# 全盘数据:      [80, 200, -60, 60]
LON_MIN, LON_MAX = 100, 180
LAT_MIN, LAT_MAX = 0, 60

# 【标题配置】
PLOT_TITLE = f'Himawari-8 {SELECTED_VAR}\n东亚-西太平洋区域 (2020-05-13 6:00 UTC)'

# 【颜色方案配置】
# 红外波段推荐: 'gray_r', 'inferno', 'plasma', 'magma'
# 可见光波段推荐: 'gray'（不是'gray_r'），'viridis'
COLORMAP = 'gray_r'   # 可用: 'gray_r', 'gray', 'jet', 'coolwarm', 'RdYlBu', 'viridis', 'plasma', 'inferno'
OUTPUT_FILENAME = 'himawari_visualization.png'

# 根据波段自动选择colormap（如果需要，取消下面的注释）
AUTO_COLORMAP = True  # 是否自动选择colormap

# ============================================================================

# 加载数据
data = xr.open_dataset(DATA_FILE)

lon = data['longitude'].values
lat = data['latitude'].values

# ===== 诊断信息 =====
print("="*70)
print("数据诊断信息")
print("="*70)
print(f"文件: {DATA_FILE}")
print(f"选择变量: {SELECTED_VAR}")
print("="*70)

# 根据选定的变量读取数据并设置对应的显示范围
if SELECTED_VAR.startswith('tbb_'):
    var_data = data[SELECTED_VAR].values
    # 红外波段：将无效数据设为NaN
    var_data_masked = np.where((var_data < TBB_VALID_MIN) | (var_data > TBB_VALID_MAX), np.nan, var_data)
    # 应用红外波段的显示范围
    var_data_masked = np.clip(var_data_masked, DISPLAY_VMIN_IR, DISPLAY_VMAX_IR)
    DISPLAY_VMIN = DISPLAY_VMIN_IR
    DISPLAY_VMAX = DISPLAY_VMAX_IR
    if AUTO_COLORMAP:
        ACTUAL_COLORMAP = 'gray_r'  # 红外用反向灰度，冷的区域（云）显示黑色
elif SELECTED_VAR.startswith('albedo_'):
    var_data = data[SELECTED_VAR].values
    
    # ===== 诊断：打印原始数据统计 =====
    print(f"\n【原始数据统计】")
    print(f"  形状: {var_data.shape}")
    print(f"  最小值: {np.nanmin(var_data):.4f}")
    print(f"  最大值: {np.nanmax(var_data):.4f}")
    print(f"  平均值: {np.nanmean(var_data):.4f}")
    print(f"  NaN数量: {np.isnan(var_data).sum()}")
    print(f"  有效数据数量: {np.sum(~np.isnan(var_data))}")
    
    # 检查数据单位：如果最大值小于2，说明是0-1范围，需要转换
    data_max = np.nanmax(var_data)
    if data_max < 2:
        print(f"  [检测] 数据为无量纲单位(0-1范围)")
        print(f"  [转换] 自动转换为0-100%范围")
        # 转换为百分比：乘以100
        var_data = var_data * 100
    else:
        print(f"  [检测] 数据已经是百分比单位(0-100)")
    
    # 检查是否所有数据都在有效范围外
    out_of_range = np.sum((var_data < 0) | (var_data > 100))
    print(f"  超出范围数据(0-100): {out_of_range}")
    
    # 检查数据是否为空
    if np.isnan(var_data).sum() == var_data.size:
        print("  [警告] 数据全为NaN！")
    elif out_of_range == np.sum(~np.isnan(var_data)):
        print("  [警告] 所有有效数据都在范围外(0-100)！")
    
    # 反射率：将无效数据（<0或>100）设为NaN
    var_data_masked = np.where((var_data < 0) | (var_data > 100), np.nan, var_data)
    
    # ===== 诊断：打印处理后的数据统计 =====
    print(f"\n【处理后数据统计】")
    print(f"  有效数据数量: {np.sum(~np.isnan(var_data_masked))}")
    if np.sum(~np.isnan(var_data_masked)) > 0:
        print(f"  最小值: {np.nanmin(var_data_masked):.4f}")
        print(f"  最大值: {np.nanmax(var_data_masked):.4f}")
        print(f"  平均值: {np.nanmean(var_data_masked):.4f}")
        print(f"  中位数: {np.nanmedian(var_data_masked):.4f}")
    
    # 使用可见光波段的显示范围
    DISPLAY_VMIN = DISPLAY_VMIN_VIS
    DISPLAY_VMAX = DISPLAY_VMAX_VIS
    print(f"\n【显示设置】")
    print(f"  vmin: {DISPLAY_VMIN}, vmax: {DISPLAY_VMAX}")
    
    if AUTO_COLORMAP:
        ACTUAL_COLORMAP = 'gray'  # 可见光用正向灰度，亮的区域（云）显示白色
        print(f"  颜色图: {ACTUAL_COLORMAP}")
    print("="*70)
else:
    var_data = data[SELECTED_VAR].values
    var_data_masked = var_data
    DISPLAY_VMIN = DISPLAY_VMIN_IR
    DISPLAY_VMAX = DISPLAY_VMAX_IR
    if AUTO_COLORMAP:
        ACTUAL_COLORMAP = COLORMAP

# 确定使用的colormap
if not AUTO_COLORMAP:
    ACTUAL_COLORMAP = COLORMAP

# 创建地图投影
fig = plt.figure(figsize=(14, 10))
ax = plt.axes(projection=ccrs.PlateCarree())

# 绘制数据
im = ax.pcolormesh(lon, lat, var_data_masked, 
                   transform=ccrs.PlateCarree(),
                   cmap=ACTUAL_COLORMAP, vmin=DISPLAY_VMIN, vmax=DISPLAY_VMAX, 
                   shading='auto')

# 添加地理要素
ax.coastlines(resolution='50m', color='red', linewidth=1)
ax.add_feature(cfeature.BORDERS, linestyle=':', linewidth=0.8, edgecolor='yellow')

# ===== 关键：设置精确的显示范围 =====
ax.set_extent([LON_MIN, LON_MAX, LAT_MIN, LAT_MAX], crs=ccrs.PlateCarree())
# 格式：[经度最小, 经度最大, 纬度最小, 纬度最大]

# 添加经纬度网格
gl = ax.gridlines(draw_labels=True, linewidth=0.5, alpha=0.5, 
                  linestyle='--', color='gray')
gl.top_labels = False
gl.right_labels = False
gl.xlabel_style = {'size': 10}
gl.ylabel_style = {'size': 10}

# 设置网格线间隔（根据地理范围自动计算）
lon_range = LON_MAX - LON_MIN
lat_range = LAT_MAX - LAT_MIN
lon_step = max(10, round(lon_range / 5))  # 约5条网格线
lat_step = max(10, round(lat_range / 5))  # 约5条网格线

gl.xlocator = plt.FixedLocator(np.arange(LON_MIN, LON_MAX+1, lon_step))
gl.ylocator = plt.FixedLocator(np.arange(LAT_MIN, LAT_MAX+1, lat_step))

# 添加colorbar（根据数据类型设置标签）
if SELECTED_VAR.startswith('tbb_'):
    cbar_label = '亮温 (K)'
elif SELECTED_VAR.startswith('albedo_'):
    cbar_label = '反射率 (%)'
elif SELECTED_VAR in ['SAZ', 'SOZ']:
    cbar_label = '角度 (度)'
else:
    cbar_label = '数值'

cbar = plt.colorbar(im, ax=ax, label=cbar_label, shrink=0.8, pad=0.02)

# 标题
plt.title(PLOT_TITLE, fontsize=14, pad=20)

plt.tight_layout()
plt.savefig(OUTPUT_FILENAME, dpi=200, bbox_inches='tight')
plt.show()
