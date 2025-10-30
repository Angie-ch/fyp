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


def collect_unique_days_2019(csv_path: Path) -> Set[str]:
    df = pd.read_csv(csv_path, dtype={"time": str})
    df = df[df["year"] == 2019]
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
            days.add(f"2019-{parts['month']}-{parts['day']}")
    return days


def normalize_lon_to_180(lon: float) -> float:
    # 归一化经度到 [-180, 180]
    x = ((lon + 180.0) % 360.0) - 180.0
    # 把 -180 规范为 180 的等价边界可不必，保持 -180 即可
    return x


def compute_day_bbox_slices(
    df_day: pd.DataFrame, margin_deg: float = 5.0
):
    # 输入为某一天的记录；返回一个或两个 bbox 列表，供 area 使用：[N, W, S, E]
    if df_day.empty:
        return []

    lats = df_day["lat"].astype(float)
    lons = df_day["lon"].astype(float).map(normalize_lon_to_180)

    lat_min = max(-90.0, lats.min() - margin_deg)
    lat_max = min(90.0, lats.max() + margin_deg)

    # 两种经度跨度：常规跨度 与 经度换算后跨越 180 度经线的“环绕跨度”
    lon_vals = lons.to_numpy()
    lon_min = lon_vals.min()
    lon_max = lon_vals.max()
    span_regular = lon_max - lon_min

    # 计算跨日界线的更小跨度：将经度映射到 [0,360) 后再计算跨度
    lons_360 = ((lon_vals + 360.0) % 360.0)
    span_wrap = lons_360.max() - lons_360.min()

    north = float(lat_max)
    south = float(lat_min)

    if span_wrap < span_regular and span_wrap < 180.0:
        # 说明数据跨越了 180° 经线，选择拆分为两个 bbox（靠近 180° 两侧）
        # 方案：以 [-180, 180] 坐标系下的 lon_min/lon_max 为参考，分割成
        # [W1=-180, E1=lon_min+margin] 与 [W2=lon_max-margin, E2=180]
        # 为了简单与稳健，这里按点集聚类更复杂；采用保守拆分：两块覆盖全范围
        w1, e1 = -180.0, float(lon_min + margin_deg)
        w2, e2 = float(lon_max - margin_deg), 180.0
        # 保证范围合法
        w1 = max(-180.0, w1)
        e1 = min(180.0, e1)
        w2 = max(-180.0, w2)
        e2 = min(180.0, e2)
        return [
            [north, w1, south, e1],
            [north, w2, south, e2],
        ]
    else:
        west = float(max(-180.0, lon_min - margin_deg))
        east = float(min(180.0, lon_max + margin_deg))
        return [[north, west, south, east]]


def build_pressure_level_request(day: str, area: List[float]) -> Dict:
    # day: YYYY-MM-DD
    year, month, day_only = day.split("-")
    return {
        "product_type": ["reanalysis"],
        "variable": [
            "geopotential",
            "relative_humidity",
            "specific_humidity",
            "temperature",
            "u_component_of_wind",
            "v_component_of_wind",
            "vorticity",
        ],
        "pressure_level": ["250", "500", "850", "1000"],
        "year": [year],
        "month": [month],
        "day": [day_only],
        "time": ["00:00", "06:00", "12:00", "18:00"],
        "area": area,  # [North, West, South, East]
        "data_format": "netcdf",
    }


def build_single_level_request(day: str, area: List[float]) -> Dict:
    # day: YYYY-MM-DD
    year, month, day_only = day.split("-")
    return {
        "product_type": ["reanalysis"],
        "variable": [
            "10m_u_component_of_wind",
            "10m_v_component_of_wind",
            "2m_temperature",
            "total_column_water_vapour",
            "surface_pressure",
            "mean_sea_level_pressure",
        ],
        "year": [year],
        "month": [month],
        "day": [day_only],
        "time": ["00:00", "06:00", "12:00", "18:00"],
        "area": area,  # [North, West, South, East]
        "data_format": "netcdf",
    }


def main():
    csv_file = Path("D:\\ibtracs\\processed_typhoon_tracks.csv")  # ✅ 也改成 Path
    out_dir = Path("D:\\ERA5_26data\\ERA5_2019_26data")  # ✅ 改成 Path 对象
    ensure_dir(out_dir)

    days = sorted(collect_unique_days_2019(csv_file))
    if not days:
        print("未在 CSV 中找到 2019 年满足 6 小时步长的日期。")
        return

    client = cdsapi.Client(url=CDS_URL, key=CDS_KEY)
    pl_dataset = "reanalysis-era5-pressure-levels"
    sl_dataset = "reanalysis-era5-single-levels"

    # 读取全表供当日裁剪
    df_all = pd.read_csv(csv_file, dtype={"time": str})
    df_all = df_all[df_all["year"] == 2019].copy()
    df_all["time"] = df_all["time"].str.zfill(6)

    for day in tqdm(days, desc="按天下载进度", unit="天"):
        ymd = day.replace("-", "")

        # 当日记录（任意 00/06/12/18 小时）
        month = ymd[4:6]
        day_only = ymd[6:8]
        # time 为 ddmmhh：前两位为日、3-4位为月
        df_day = df_all[
            (df_all["time"].str[0:2] == day_only)
            & (df_all["time"].str[2:4] == month)
        ]

        # 计算一个或两个 bbox 切片
        area_slices = compute_day_bbox_slices(df_day, margin_deg=5.0)
        if not area_slices:
            print(f"{day} 无轨迹点，跳过。")
            continue

        for idx, area in tqdm(list(enumerate(area_slices, start=1)), total=len(area_slices), desc=f"{day} 区域进度", unit="块", leave=False):
            suffix = "" if len(area_slices) == 1 else f"_part{idx}"

            # 1. 下载气压层数据：位势高度、相对湿度、温度、u/v 风、相对涡度
            pl_target = out_dir / f"era5_pl_{ymd}{suffix}.nc"
            
            if not pl_target.exists():
                request_pl = build_pressure_level_request(day, area)
                tqdm.write(f"下载气压层: {day}{suffix} -> {pl_target.name} | area={area}")
                client.retrieve(pl_dataset, request_pl, target=str(pl_target))
                tqdm.write(f"完成: {pl_target.name}")
            else:
                tqdm.write(f"已存在，跳过: {pl_target.name}")
            
            # 2. 下载单层数据：10m风、2m温度、总水汽柱、海平面气压等
            sl_target = out_dir / f"era5_sl_{ymd}{suffix}.nc"
            
            if not sl_target.exists():
                request_sl = build_single_level_request(day, area)
                tqdm.write(f"下载单层: {day}{suffix} -> {sl_target.name} | area={area}")
                client.retrieve(sl_dataset, request_sl, target=str(sl_target))
                tqdm.write(f"完成: {sl_target.name}")
            else:
                tqdm.write(f"已存在，跳过: {sl_target.name}")



if __name__ == "__main__":
    main()


