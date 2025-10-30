import cdsapi
import pandas as pd
import os
from tqdm import tqdm
import time

# ===== 清理旧配置 =====
for key in list(os.environ.keys()):
    if 'CDS' in key.upper():
        del os.environ[key]

# ===== 设置新的 API 配置 =====
CDS_URL = 'https://cds.climate.copernicus.eu/api'
CDS_KEY = ''  # 填入你的API密钥

os.environ['CDSAPI_URL'] = CDS_URL
os.environ['CDSAPI_KEY'] = CDS_KEY
os.environ['CDSAPI_RC'] = ''

print(f"API URL: {CDS_URL}")
print(f"API Key: {CDS_KEY[:10]}...{CDS_KEY[-10:]}" if len(CDS_KEY) > 20 else "请填入API密钥")

# ===== 读取台风数据 =====
print("\n读取台风轨迹数据...")
typhoon_df = pd.read_csv(r'D:\ibtracs\typhoon_data_filtered.csv')
typhoon_df['ISO_TIME'] = pd.to_datetime(typhoon_df['ISO_TIME'])

# 筛选2023-2024年的数据
typhoon_df = typhoon_df[
    (typhoon_df['ISO_TIME'].dt.year >= 2023) & 
    (typhoon_df['ISO_TIME'].dt.year <= 2024)
]

print(f"✅ 已加载 {len(typhoon_df)} 条轨迹记录（2023-2024年）")
print(f"   涉及台风数量: {typhoon_df['SID'].nunique()}")
print(f"   时间范围: {typhoon_df['ISO_TIME'].min()} 到 {typhoon_df['ISO_TIME'].max()}\n")

# ===== 确定下载的地理范围 =====
lat_min = max(typhoon_df['LAT'].min() - 10, -90)
lat_max = min(typhoon_df['LAT'].max() + 10, 90)
lon_min = max(typhoon_df['LON'].min() - 10, -180)
lon_max = min(typhoon_df['LON'].max() + 10, 180)

print(f"下载区域范围:")
print(f"  纬度: {lat_min:.1f}° 到 {lat_max:.1f}°")
print(f"  经度: {lon_min:.1f}° 到 {lon_max:.1f}°\n")

output_dir = r'D:\\ERA5_data'
os.makedirs(output_dir, exist_ok=True)

# ===== 创建客户端 =====
try:
    c = cdsapi.Client(
        url=CDS_URL,
        key=CDS_KEY,
        verify=True,
        retry_max=3
    )
    print("✅ API 客户端创建成功\n")
    
except Exception as e:
    print(f"❌ 创建客户端失败: {e}")
    exit()

# ===== 按年份分批下载 =====
print("开始下载ERA5数据...\n")

for year in [2023, 2024]:
    output_file = os.path.join(output_dir, f'ERA5_typhoon_{year}.nc')
    
    if os.path.exists(output_file):
        print(f"✅ {year}年数据已存在，跳过")
        continue
    
    print(f"⏳ 正在下载 {year} 年数据...")
    
    try:
        # 获取该年份的台风活动月份
        year_data = typhoon_df[typhoon_df['ISO_TIME'].dt.year == year]
        active_months = sorted(year_data['ISO_TIME'].dt.month.unique())
        months = [f'{m:02d}' for m in active_months]
        
        print(f"   活跃月份: {', '.join(months)}")
        
        # ===== ERA5请求参数 =====
        request = {
            'product_type': 'reanalysis',
            
            # 4个必要变量
            'variable': [
                'u_component_of_wind',      # U风分量
                'v_component_of_wind',      # V风分量
                'temperature',               # 温度
                'geopotential',             # 位势高度
            ],
            
            # 多个气压层
            'pressure_level': [
                '1000', '925', '850', 
                '700', '600', '500', 
                '400', '300', '250', '200'
            ],
            
            # 时间参数
            'year': str(year),
            'month': months,
            'day': [f'{d:02d}' for d in range(1, 32)],  # 全部日期
            'time': [
                '00:00', '06:00', '12:00', '18:00'  # 6小时间隔
            ],
            
            # 地理范围 [North, West, South, East]
            'area': [lat_max, lon_min, lat_min, lon_max],
            
            # 输出格式
            'format': 'netcdf'
        }
        
        print(f"   变量: 4个 (u, v, T, z)")
        print(f"   气压层: {len(request['pressure_level'])}个")
        print(f"   时间: {len(months)}个月 × 31天 × 4时次")
        print(f"   预计数据量: 较大（可能数GB）\n")
        
        # 执行下载
        print(f"   开始请求数据（可能需要排队等待）...")
        c.retrieve('reanalysis-era5-pressure-levels', request, output_file)
        
        file_size = os.path.getsize(output_file) / (1024 * 1024)
        print(f"✅ {year}年数据下载完成 ({file_size:.2f} MB)\n")
        
        time.sleep(5)  # 两次请求之间间隔
        
    except Exception as e:
        print(f"❌ {year}年下载失败: {str(e)[:300]}")
        import traceback
        traceback.print_exc()
        
        # 删除不完整的文件
        if os.path.exists(output_file):
            os.remove(output_file)
            print(f"   已删除不完整文件\n")

print("\n✅ 全部完成！")
print(f"数据保存在: {output_dir}")
