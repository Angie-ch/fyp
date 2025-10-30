"""
Himawari-8/9 卫星数据下载器（基于JAXA P-Tree FTP）
数据源：JAXA P-Tree FTP服务器 - ftp.ptree.jaxa.jp
"""

import os
import ftplib
from datetime import datetime
from pathlib import Path
import pandas as pd
from tqdm import tqdm
import time

class Himawari8Downloader:
    """
    Himawari-8/9 数据下载器（FTP方式）
    
    数据特性：
    - 空间分辨率：2km (Full Disk)
    - 时间分辨率：10分钟
    - 数据源：JAXA P-Tree FTP服务器
    - 文件格式：NetCDF (.nc)
    """
    
    def __init__(self, ftp_username=None, ftp_password=None):
        """
        初始化下载器
        
        Parameters:
        -----------
        ftp_username: str
            JAXA P-Tree FTP账户用户名
        ftp_password: str
            JAXA P-Tree FTP账户密码
        """
        self.ftp_host = "ftp.ptree.jaxa.jp"
        self.username = "dc22731_umac.mo"
        self.password = "SP+wari8"
        self.ftp = None
        
        if self.username and self.password:
            print(f"✓ Himawari-8 下载器初始化完成（FTP用户: {self.username}）")
        else:
            print("⚠️ 未提供FTP认证信息")
            print("   请访问 https://www.eorc.jaxa.jp/ptree/ 注册账户")
    
    def connect_ftp(self):
        """连接到JAXA FTP服务器"""
        try:
            if self.ftp is not None:
                try:
                    self.ftp.voidcmd("NOOP")  # 测试连接
                    return True
                except:
                    self.ftp = None
            
            self.ftp = ftplib.FTP(self.ftp_host)
            self.ftp.login(self.username, self.password)
            print(f"✓ 已连接到 {self.ftp_host}")
            return True
        except ftplib.error_perm as e:
            print(f"❌ FTP认证失败: {e}")
            return False
        except Exception as e:
            print(f"❌ FTP连接失败: {e}")
            return False
    
    def disconnect_ftp(self):
        """断开FTP连接"""
        if self.ftp:
            try:
                self.ftp.quit()
            except:
                self.ftp.close()
            self.ftp = None
    
    def parse_time_format(self, time_str, year):
        """
        解析台风CSV的时间格式 (ddmmtt)
        
        Parameters:
        -----------
        time_str: str
            格式：ddmmtt (例如：060600 = 6月6日00时)
        year: int
            年份
        
        Returns:
        --------
        datetime对象
        """
        time_str = str(time_str).zfill(6)
        day = int(time_str[0:2])
        month = int(time_str[2:4])
        hour = int(time_str[4:6])
        return datetime(year, month, day, hour, 0)
    
    def find_closest_himawari_time(self, target_time):
        """
        找到最接近目标时间的Himawari观测时次
        Himawari-8每10分钟观测一次
        
        Parameters:
        -----------
        target_time: datetime
            目标时间
        
        Returns:
        --------
        datetime: 最接近的Himawari观测时间
        """
        # Himawari观测时间：每小时的00, 10, 20, 30, 40, 50分
        minutes = [0, 10, 20, 30, 40, 50]
        
        # 找最接近的分钟
        target_minute = target_time.minute
        closest_minute = min(minutes, key=lambda x: abs(x - target_minute))
        
        return target_time.replace(minute=closest_minute, second=0, microsecond=0)
    
    def build_ftp_path(self, dt):
        """
        构建FTP路径
        
        路径格式：
        jma/netcdf/YYYYMM/DD/NC_H08_YYYYMMDD_HHMM_R21_FLDK.02401_02401.nc
        
        Parameters:
        -----------
        dt: datetime
            观测时间
        
        Returns:
        --------
        tuple: (ftp_dir, filename)
        """
        # 目录路径：jma/netcdf/201806/06
        ftp_dir = f"jma/netcdf/{dt.year:04d}{dt.month:02d}/{dt.day:02d}"
        
        # 文件名：NC_H08_20180606_0000_R21_FLDK.02401_02401.nc
        filename = f"NC_H08_{dt.year:04d}{dt.month:02d}{dt.day:02d}_{dt.hour:02d}{dt.minute:02d}_R21_FLDK.02401_02401.nc"
        
        return ftp_dir, filename
    
    def download_single_file(self, dt, output_dir, debug=False, show_progress=True):
        """
        下载单个时次的Himawari数据
        
        Parameters:
        -----------
        dt: datetime
            观测时间
        output_dir: str
            输出目录
        debug: bool
            是否显示调试信息
        show_progress: bool
            是否显示下载进度条
        
        Returns:
        --------
        tuple: (success: bool, output_path: str, error_message: str)
        """
        try:
            # 确保FTP连接
            if not self.connect_ftp():
                return False, None, "FTP连接失败"
            
            # 构建路径
            ftp_dir, filename = self.build_ftp_path(dt)
            ftp_full_path = f"{ftp_dir}/{filename}"
            
            # 输出路径
            time_dir = os.path.join(output_dir, dt.strftime('%Y%m%d_%H%M'))
            os.makedirs(time_dir, exist_ok=True)
            output_path = os.path.join(time_dir, filename)
            
            # 检查文件是否已存在
            if os.path.exists(output_path):
                if debug:
                    print(f"  文件已存在，跳过: {filename}")
                return True, output_path, None
            
            if debug:
                print(f"  FTP路径: {ftp_full_path}")
            
            # 切换到目标目录
            try:
                self.ftp.cwd(f"/{ftp_dir}")
            except ftplib.error_perm as e:
                return False, None, f"目录不存在: {ftp_dir}"
            
            # 获取文件大小
            try:
                file_size = self.ftp.size(filename)
                if debug:
                    print(f"  文件大小: {file_size/1024/1024:.2f} MB")
            except Exception as e:
                file_size = None
                if debug:
                    print(f"  无法获取文件大小: {e}")
            
            # 下载文件（带进度条）
            with open(output_path, 'wb') as f:
                try:
                    if show_progress:
                        # 带进度条的下载（即使不知道总大小也显示）
                        with tqdm(total=file_size, unit='B', unit_scale=True, 
                                 desc=f"  {filename[:35]}", 
                                 leave=True, ncols=100,
                                 bar_format='{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]' if file_size else '{desc}: {n_fmt} [{elapsed}, {rate_fmt}]') as pbar:
                            def callback(data):
                                f.write(data)
                                pbar.update(len(data))
                            
                            self.ftp.retrbinary(f'RETR {filename}', callback)
                    else:
                        # 无进度条的下载
                        self.ftp.retrbinary(f'RETR {filename}', f.write)
                        
                except ftplib.error_perm as e:
                    if os.path.exists(output_path):
                        os.remove(output_path)  # 删除不完整的文件
                    return False, None, f"文件不存在: {filename}"
            
            # 验证文件大小
            actual_size = os.path.getsize(output_path)
            
            # 检查文件是否为空或异常小（正常文件应该>10MB）
            if actual_size == 0:
                os.remove(output_path)
                return False, None, "下载的文件大小为0"
            
            # Himawari完整文件至少80MB，如果小于10MB可能是异常
            if actual_size < 10 * 1024 * 1024:
                os.remove(output_path)
                return False, None, f"下载的文件异常小 ({actual_size/1024/1024:.2f} MB，正常应>80MB)"
            
            if debug:
                print(f"  ✓ 下载完成: {filename} ({actual_size/1024/1024:.2f} MB)")
            
            return True, output_path, None
            
        except Exception as e:
            return False, None, f"未知错误: {str(e)}"
    
    def check_and_fix_empty_files(self, output_base_dir, min_size_mb=10):
        """
        检查并修复空文件或异常小的文件
        
        Parameters:
        -----------
        output_base_dir: str
            数据根目录
        min_size_mb: float
            最小文件大小（MB），低于此大小的文件将被重新下载
        
        Returns:
        --------
        list: 需要重新下载的文件列表 [(datetime, 路径), ...]
        """
        empty_files = []
        
        print("\n" + "="*70)
        print("检查空文件或异常小的文件...")
        print("="*70)
        
        # 扫描所有时次文件夹
        for folder_name in os.listdir(output_base_dir):
            folder_path = os.path.join(output_base_dir, folder_name)
            
            if not os.path.isdir(folder_path):
                continue
            
            # 解析时间
            try:
                dt = pd.to_datetime(folder_name, format='%Y%m%d_%H%M')
            except:
                continue
            
            # 检查NC文件
            nc_files = [f for f in os.listdir(folder_path) 
                       if f.endswith('.nc') and not f.endswith('.txt')]
            
            for nc_file in nc_files:
                file_path = os.path.join(folder_path, nc_file)
                file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
                
                if file_size_mb < min_size_mb:
                    print(f"  发现异常文件: {folder_name}/{nc_file}")
                    print(f"    大小: {file_size_mb:.2f} MB (正常应>80MB)")
                    empty_files.append((dt, file_path, file_size_mb))
        
        if empty_files:
            print(f"\n发现 {len(empty_files)} 个异常文件需要重新下载")
        else:
            print("\n✓ 所有文件都正常")
        
        print("="*70)
        return empty_files
    
    def batch_download_from_csv(self, csv_path, output_base_dir, 
                                buffer=5.0, save_region_info=True,
                                max_retries=3, retry_delay=5):
        """
        根据台风CSV批量下载Himawari数据（动态区域）
        
        Parameters:
        -----------
        csv_path: str
            台风CSV文件路径
        output_base_dir: str
            输出根目录
        buffer: float
            台风周围缓冲区（度），用于记录目标区域
        save_region_info: bool
            是否保存每个时次的目标区域信息
        max_retries: int
            下载失败时的最大重试次数
        retry_delay: int
            重试间隔（秒）
        """
        # 读取CSV
        df = pd.read_csv(csv_path)
        
        # 解析时间
        df['datetime'] = df.apply(
            lambda row: self.parse_time_format(row['time'], row['year']),
            axis=1
        )
        
        # 过滤2018年
        df = df[df['year'] == 2018].copy()
        
        # 对齐到6小时时次
        df['datetime_6h'] = df['datetime'].apply(
            lambda dt: dt.replace(hour=(dt.hour // 6) * 6, minute=0)
        )
        
        # 获取唯一时间点
        unique_times = sorted(df['datetime_6h'].unique())
        
        print("="*70)
        print("Himawari-8 批量下载配置（FTP方式 - 动态区域）")
        print("="*70)
        print(f"FTP服务器: {self.ftp_host}")
        print(f"时次数量: {len(unique_times)}")
        print(f"时间范围: {unique_times[0]} 至 {unique_times[-1]}")
        print(f"缓冲区: ±{buffer}°")
        print(f"最大重试: {max_retries}次")
        print("="*70 + "\n")
        
        # 连接FTP
        if not self.connect_ftp():
            print("❌ 无法连接到FTP服务器")
            return
        
        # 批量下载
        success_count = 0
        failed_list = []
        
        for dt in tqdm(unique_times, desc="总进度"):
            dt_obj = pd.Timestamp(dt).to_pydatetime()
            hima_time = self.find_closest_himawari_time(dt_obj)
            
            # 获取该时次所有台风位置
            df_time = df[df['datetime_6h'] == dt]
            lats = df_time['lat'].values
            lons = df_time['lon'].values
            typhoon_names = df_time['typhoon_name'].unique()
            
            # 计算目标区域
            region = {
                'lat_min': max(lats.min() - buffer, -90),
                'lat_max': min(lats.max() + buffer, 90),
                'lon_min': max(lons.min() - buffer, -180),
                'lon_max': min(lons.max() + buffer, 180)
            }
            
            # 下载文件（带重试）
            success = False
            error_msg = None
            output_path = None
            
            for attempt in range(max_retries):
                success, output_path, error_msg = self.download_single_file(
                    hima_time, output_base_dir, debug=False, show_progress=True
                )
                
                if success:
                    break
                elif attempt < max_retries - 1:
                    time.sleep(retry_delay)
                    # 重新连接FTP
                    self.disconnect_ftp()
                    self.connect_ftp()
            
            if success:
                success_count += 1
                
                # 保存区域信息
                if save_region_info:
                    time_dir = os.path.join(output_base_dir, hima_time.strftime('%Y%m%d_%H%M'))
                    region_file = os.path.join(time_dir, "target_region.txt")
                    
                    with open(region_file, 'w', encoding='utf-8') as f:
                        f.write(f"目标裁剪区域（基于台风位置±{buffer}°）:\n")
                        f.write(f"  纬度: {region['lat_min']:.2f} ~ {region['lat_max']:.2f}\n")
                        f.write(f"  经度: {region['lon_min']:.2f} ~ {region['lon_max']:.2f}\n")
                        f.write(f"  包含台风: {', '.join(typhoon_names)}\n")
                        f.write(f"  台风位置:\n")
                        for _, row in df_time.iterrows():
                            f.write(f"    {row['typhoon_name']}: Lat {row['lat']}, Lon {row['lon']}\n")
                        f.write(f"\n注意: 下载的是全盘数据（2401×2401像素）\n")
                        f.write(f"建议使用satpy或xarray裁剪到上述区域\n")
                
                print(f"✓ {hima_time.strftime('%Y-%m-%d %H:%M')}: 下载成功 "
                      f"(区域: {region['lat_min']:.1f}~{region['lat_max']:.1f}°N, "
                      f"{region['lon_min']:.1f}~{region['lon_max']:.1f}°E)")
            else:
                failed_list.append((hima_time, error_msg))
                print(f"❌ {hima_time.strftime('%Y-%m-%d %H:%M')}: 下载失败 - {error_msg}")
        
        # 断开FTP连接
        self.disconnect_ftp()
        
        print("\n" + "="*70)
        print(f"✓ 批量下载完成！")
        print(f"  成功: {success_count}/{len(unique_times)}")
        print(f"  失败: {len(failed_list)}/{len(unique_times)}")
        if failed_list:
            print("\n失败列表:")
            for dt, err in failed_list[:10]:  # 只显示前10个
                print(f"  - {dt.strftime('%Y-%m-%d %H:%M')}: {err}")
            if len(failed_list) > 10:
                print(f"  ... 还有 {len(failed_list)-10} 个失败")
        print("="*70)


# ============================================================================
# 使用示例
# ============================================================================

if __name__ == "__main__":
    
    print("="*70)
    print("Himawari-8 卫星数据下载器（JAXA P-Tree FTP）")
    print("="*70 + "\n")
    
    # ========== 配置区域（请修改为您的信息）==========
    FTP_USERNAME = "dc22731_umac.mo"  # ← 替换为您的JAXA P-Tree用户名
    FTP_PASSWORD = "SP+wari8"  # ← 替换为您的JAXA P-Tree密码
    
    TYPHOON_CSV = "D:\\ibtracs\\processed_typhoon_tracks.csv"
    OUTPUT_DIR = "D:\\Himawari\\2020"
    # ================================================
    
    # 检查配置
    if FTP_USERNAME == "your_username" or FTP_PASSWORD == "your_password":
        print("❌ 错误：请先配置您的FTP账户信息！")
        print("\n请修改以下变量:")
        print("  FTP_USERNAME = 'your_username'  # ← 改成您的用户名")
        print("  FTP_PASSWORD = 'your_password'  # ← 改成您的密码")
        print("\n如还没有账户，请访问: https://www.eorc.jaxa.jp/ptree/")
        exit(1)
    
    # 创建下载器
    downloader = Himawari8Downloader(
        ftp_username=FTP_USERNAME,
        ftp_password=FTP_PASSWORD
    )
    
    # 首先检查是否有空文件需要修复
    print("\n【第一步】检查现有文件的完整性...")
    empty_files = downloader.check_and_fix_empty_files(OUTPUT_DIR, min_size_mb=10)
    
    if empty_files:
        print(f"\n发现 {len(empty_files)} 个空文件或异常文件")
        user_input = input("是否删除这些空文件并重新下载？(yes/no): ")
        
        if user_input.lower() == 'yes':
            # 删除空文件
            for dt, file_path, size_mb in empty_files:
                if os.path.exists(file_path):
                    os.remove(file_path)
                    print(f"  已删除: {os.path.basename(file_path)} ({size_mb:.2f} MB)")
            
            # 询问是否立即重新下载
            user_input2 = input("\n是否立即重新下载这些文件？(yes/no): ")
            
            if user_input2.lower() == 'yes':
                if downloader.connect_ftp():
                    print("\n开始重新下载空文件...")
                    for dt, file_path, size_mb in empty_files:
                        print(f"\n重新下载: {dt.strftime('%Y-%m-%d %H:%M')}")
                        success, new_path, error = downloader.download_single_file(
                            dt, OUTPUT_DIR, debug=True, show_progress=True
                        )
                        if success:
                            print(f"✓ 重新下载成功")
                        else:
                            print(f"❌ 重新下载失败: {error}")
                    
                    downloader.disconnect_ftp()
    
    # 测试：下载单个时次
    print("\n【第二步】测试下载功能...\n")
    
    test_time = datetime(2020, 12, 18, 12, 0)
    test_output = os.path.join(OUTPUT_DIR, "test_sample")
    
    print(f"测试时间: {test_time}")
    print(f"测试输出: {test_output}\n")
    
    success, path, error = downloader.download_single_file(test_time, test_output, debug=True, show_progress=True)
    
    if success:
        print(f"\n✓ 测试成功！")
        print(f"  文件路径: {path}")
        print(f"  文件大小: {os.path.getsize(path)/1024/1024:.2f} MB")
        
        # 询问是否批量下载
        user_input = input("\n是否开始批量下载全部数据？(yes/no): ")
        
        if user_input.lower() == 'yes':
            downloader.batch_download_from_csv(
                csv_path=TYPHOON_CSV,
                output_base_dir=OUTPUT_DIR,
                buffer=5.0,
                save_region_info=True,
                max_retries=3
            )
        else:
            print("批量下载已取消")
    else:
        print(f"\n❌ 测试下载失败: {error}")
        print("\n请检查:")
        print("1. FTP账户用户名和密码是否正确")
        print("2. 网络连接是否正常")
        print("3. JAXA P-Tree服务器是否可访问")
        print("4. 该日期的数据是否存在")
    
    # 确保断开连接
    downloader.disconnect_ftp()
    print("\n✓ 程序结束")

