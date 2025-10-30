from pathlib import Path
from typing import List, Dict, Set

import pandas as pd
import cdsapi
from tqdm import tqdm

CDS_URL = "https://cds.climate.copernicus.eu/api"
CDS_KEY = "b6b73026-03c1-48ed-a359-697d6dd754b4"


def ensure_dir(path: Path) -> None:
    if not path.exists():
        path.mkdir(parents=True, exist_ok=True)


def parse_ddmmhh_to_day_month_hour(ddmmhh: str) -> Dict[str, str]:
    # time 列为 ddmmhh，例如 130618 表示 6 月 13 日 18 点
    dd = ddmmhh[0:2]
    mm = ddmmhh[2:4]
    hh = ddmmhh[4:6]
    return {"day": dd, "month": mm, "hour": hh}


def collect_unique_days_2021(csv_path: Path) -> Set[str]:
    df = pd.read_csv(csv_path, dtype={"time": str})
    df = df[df["year"] == 2021]
    df = df.copy()
    # 标准化 time 字段到 6 位字符串
    df["time"] = df["time"].str.zfill(6)

    # 提取满足 6 小时（00/06/12/18）的记录对应的日期集合
    valid_hours = {"00", "06", "12", "18"}

    days: Set[str] = set()
    for t in df["time"].unique():
        if not isinstance(t, str) or len(t) < 6:
            continue
        parts = parse_ddmmhh_to_day_month_hour(t)
        if parts["hour"] in valid_hours:
            days.add(f"2021-{parts['month']}-{parts['day']}")
    return days




def build_pressure_level_request(day: str, area: List[float]) -> Dict:
    # day: YYYY-MM-DD
    year, month, day_only = day.split("-")
    return {
        "product_type": ["reanalysis"],
        "variable": [
            "geopotential",
            "relative_humidity",
            "temperature",
            "u_component_of_wind",
            "v_component_of_wind",
            "vorticity",
        ],
        "pressure_level": ["250", "500", "700", "850"],
        "year": [year],
        "month": [month],
        "day": [day_only],
        "time": ["00:00", "06:00", "12:00", "18:00"],
        "area": area,  # [North, West, South, East]
        "data_format": "netcdf",
    }


def main():
    csv_file = Path("D:\\ibtracs\\real_typhoon_tracks(1).csv")
    out_dir = Path("D:\\ERA5_2021_WP")
    ensure_dir(out_dir)

    days = sorted(collect_unique_days_2021(csv_file))
    if not days:
        print("未在 CSV 中找到 2021 年满足 6 小时步长的日期。")
        return

    client = cdsapi.Client(url=CDS_URL, key=CDS_KEY)
    pl_dataset = "reanalysis-era5-pressure-levels"

    # 修改：使用固定西太平洋区域，不再根据台风位置动态计算区域
    # 这将下载完整的西太平洋区域数据，确保可视化时的完整覆盖
    # area格式: [North, West, South, East]
    wp_area = [60.0, 100.0, 0.0, 180.0]  # 纬度0-60N，经度100-180E
    
    print(f"下载固定区域: 经度 {wp_area[1]}°-{wp_area[3]}°E, 纬度 {wp_area[2]}°-{wp_area[0]}°N")
    
    for day in tqdm(days, desc="按天下载进度", unit="天"):
        ymd = day.replace("-", "")

        # 气压层：位势高度、相对湿度、温度、u/v 风、相对涡度 (NetCDF)
        pl_target = out_dir / f"era5_pl_{ymd}.nc"
        
        if not pl_target.exists():
            request_pl = build_pressure_level_request(day, wp_area)
            tqdm.write(f"下载气压层: {day} -> {pl_target.name} | area={wp_area}")
            client.retrieve(pl_dataset, request_pl, target=str(pl_target))
            tqdm.write(f"完成: {pl_target.name}")
        else:
            tqdm.write(f"已存在，跳过: {pl_target.name}")



if __name__ == "__main__":
    main()


