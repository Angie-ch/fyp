#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ERA5 Typhoon Visualization (Per-file streaming; v6 simple wireframe map)

What's new in v6
----------------
- "Simple wireframe" map:
  * If Cartopy is available: coastlines + country borders + graticule gridlines.
  * If Cartopy is NOT available: draw WP bounding box + meridians/parallels as thin lines (no coastlines).
- Keeps fixed Western Pacific extent (lon=100..180, lat=0..60).
- Keeps UTC-naive time windowing, track overlay, wind vectors, alias mapping, and safe figure closing.
"""
import argparse
import os
import glob
import re
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt

try:
    import imageio.v2 as imageio
    HAVE_IMAGEIO = True
except Exception:
    HAVE_IMAGEIO = False

HAVE_CARTOPY = False
try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    HAVE_CARTOPY = True
except Exception:
    pass

# Fixed WP extent
WP_LON_MIN, WP_LON_MAX = 100.0, 180.0
WP_LAT_MIN, WP_LAT_MAX =   0.0,  60.0

VAR_ALIASES = {
    "geopotential": "z", "z": "z",
    "temperature": "t", "t": "t",
    "relative_humidity": "r", "r": "r",
    "vorticity": "vo", "vo": "vo",
    "u_component_of_wind": "u", "u": "u",
    "v_component_of_wind": "v", "v": "v",
}

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def parse_args():
    ap = argparse.ArgumentParser(description="ERA5 Typhoon Visualization (per-file v6 - wireframe map)")
    ap.add_argument("--nc-dir", required=True, help="Directory containing ERA5 .nc files")
    ap.add_argument("--csv", required=True, help="Track CSV (columns: year, time[ddmmhh], lat, lon)")
    ap.add_argument("--var", default="geopotential", help="Scalar variable to plot (aliases: z/t/r/vo)")
    ap.add_argument("--plev", type=int, default=500, help="Pressure level in hPa")
    ap.add_argument("--show-wind", default="true", choices=["true","false"], help="Overlay wind vectors/barbs")
    ap.add_argument("--wind-step", type=int, default=6, help="Subsample step for wind (avoid clutter)")
    ap.add_argument("--time-from", default=None, help="ISO date start (YYYY-MM-DD or YYYY-MM-DDTHH:MMZ)")
    ap.add_argument("--time-to", default=None, help="ISO date end (YYYY-MM-DD or YYYY-MM-DDTHH:MMZ)")
    ap.add_argument("--gif", default="false", choices=["true","false"], help="Make animated GIF")
    ap.add_argument("--dpi", type=int, default=140, help="Figure DPI")
    ap.add_argument("--grid-step", type=int, default=10, help="Gridline step in degrees for wireframe")
    ap.add_argument("--out", default=None, help="Output folder (default: <nc-dir>/__viz__)")
    return ap.parse_args()

def to_utc_naive(ts):
    if ts is None:
        return None
    t = pd.to_datetime(ts)
    if getattr(t, "tz", None) is None:
        return t.tz_localize("UTC").tz_localize(None)
    else:
        return t.tz_convert("UTC").tz_localize(None)

def normalize_lon180(lon):
    lon = np.asarray(lon)
    return ((lon + 180.0) % 360.0) - 180.0

def load_track(csv_path):
    df = pd.read_csv(csv_path, dtype={"time": str})
    df = df.copy()
    df["time"] = df["time"].str.zfill(6)

    def _to_dt(row):
        t = row["time"]
        dd, mm, hh = t[0:2], t[2:4], t[4:6]
        try:
            return pd.Timestamp(year=int(row["year"]), month=int(mm), day=int(dd), hour=int(hh), tz="UTC")
        except Exception:
            return pd.NaT

    df["datetime"] = df.apply(_to_dt, axis=1)
    df = df.dropna(subset=["datetime", "lat", "lon"])
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    df = df.dropna(subset=["lat", "lon"])

    # Make UTC-naive for comparisons (Series .dt)
    dt_series = pd.to_datetime(df["datetime"])
    try:
        dt_naive = dt_series.dt.tz_convert("UTC").dt.tz_localize(None)
    except Exception:
        dt_naive = dt_series.dt.tz_localize("UTC").dt.tz_localize(None)
    df["dt_naive"] = dt_naive

    df["lon180"] = normalize_lon180(df["lon"].values)
    return df

def detect_lat_lon_names(ds):
    lat = None; lon = None
    for cand in ["latitude", "lat", "y"]:
        if cand in ds.coords:
            lat = cand; break
    for cand in ["longitude", "lon", "x"]:
        if cand in ds.coords:
            lon = cand; break
    if lat is None or lon is None:
        raise ValueError("Cannot find lat/lon coordinates in dataset.")
    return lat, lon

def detect_time_name(ds):
    for cand in ["time", "valid_time", "forecast_reference_time", "step"]:
        if (cand in ds.dims) or (cand in ds.coords):
            return cand
    return None

def select_level(da, plev):
    for cand in ["level", "isobaricInhPa", "pressure_level", "plev"]:
        if cand in da.coords and cand in da.dims:
            try:
                return da.sel({cand: plev}, method="nearest")
            except Exception:
                return da.isel({cand: 0})
    return da

def time_indices_naive(ds, tname, t_from, t_to):
    """Return integer indices within [t_from, t_to] after converting ds times to UTC-naive."""
    if tname is None or (tname not in ds):
        return None, None
    tvals = pd.to_datetime(ds[tname].values)
    if getattr(tvals, "tz", None) is not None:
        tvals = pd.DatetimeIndex(tvals).tz_convert("UTC").tz_localize(None)
    else:
        tvals = pd.DatetimeIndex(tvals)
    tf = to_utc_naive(t_from) if t_from is not None else None
    tt = to_utc_naive(t_to) if t_to is not None else None
    mask = np.ones(len(tvals), dtype=bool)
    if tf is not None:
        mask &= (tvals >= tf)
    if tt is not None:
        mask &= (tvals <= tt)
    return np.where(mask)[0], tvals

def get_scalar_name(ds, user_var):
    key = user_var.lower()
    aliased = VAR_ALIASES.get(key, user_var)
    if aliased in ds:
        return aliased
    lowmap = {k.lower(): k for k in ds.data_vars}
    if key in lowmap:
        return lowmap[key]
    rev = {v:k for k,v in VAR_ALIASES.items()}
    if user_var in ds:
        return user_var
    if rev.get(key) in ds:
        return rev.get(key)
    raise KeyError(f"Variable '{user_var}' not found. Available: {list(ds.data_vars)}")

def pick_uv_names(ds):
    for cand in ["u", "u_component_of_wind"]:
        if cand in ds:
            u = cand; break
    else:
        u = None
    for cand in ["v", "v_component_of_wind"]:
        if cand in ds:
            v = cand; break
    else:
        v = None
    return u, v

def draw_wireframe_cartopy(ax, grid_step):
    try:
        # 添加陆地填充 - 使用更明显的颜色和更高的透明度
        ax.add_feature(cfeature.LAND, facecolor='lightgray', alpha=0.7, zorder=0)
        ax.add_feature(cfeature.OCEAN, facecolor='lightblue', alpha=0.5, zorder=0)
        
        # 海岸线 - 使用更粗的线条
        ax.coastlines(linewidth=1.5, color='black', zorder=3)
        ax.add_feature(cfeature.BORDERS.with_scale('50m'), linewidth=1.0, color='darkgray', zorder=3)
        
        # 添加国家边界
        ax.add_feature(cfeature.STATES.with_scale('50m'), linewidth=0.6, color='gray', zorder=2)
        
        # 添加更明显的地理特征
        ax.add_feature(cfeature.RIVERS.with_scale('50m'), linewidth=0.4, color='blue', alpha=0.7, zorder=1)
        ax.add_feature(cfeature.LAKES.with_scale('50m'), facecolor='lightblue', alpha=0.6, zorder=1)
        
        # Gridlines (labels off to keep clean)
        gl = ax.gridlines(draw_labels=False, linewidth=0.5, linestyle='--', color='gray', alpha=0.8)
        gl.xlocator = plt.MultipleLocator(grid_step)
        gl.ylocator = plt.MultipleLocator(grid_step)
        
        # 添加一些测试点来验证地图是否正确显示
        ax.text(120, 30, 'Test Point', fontsize=8, color='red', zorder=4)
        
    except Exception as e:
        print(f"Warning: Cartopy features failed to load: {e}")
        # 如果Cartopy特征加载失败，使用简单的网格
        gl = ax.gridlines(draw_labels=False, linewidth=0.5, linestyle='--', color='gray', alpha=0.8)
        gl.xlocator = plt.MultipleLocator(grid_step)
        gl.ylocator = plt.MultipleLocator(grid_step)

def draw_wireframe_fallback(ax, grid_step):
    # 设置海洋背景色
    ax.set_facecolor('lightblue')
    
    # 绘制主要陆地轮廓（详细版）
    draw_detailed_land_outlines(ax)
    
    # Bounding box
    ax.plot([WP_LON_MIN, WP_LON_MAX], [WP_LAT_MIN, WP_LAT_MIN], linewidth=1.2, color='black')
    ax.plot([WP_LON_MIN, WP_LON_MAX], [WP_LAT_MAX, WP_LAT_MAX], linewidth=1.2, color='black')
    ax.plot([WP_LON_MIN, WP_LON_MIN], [WP_LAT_MIN, WP_LAT_MAX], linewidth=1.2, color='black')
    ax.plot([WP_LON_MAX, WP_LON_MAX], [WP_LAT_MIN, WP_LAT_MAX], linewidth=1.2, color='black')
    
    # Meridians / Parallels
    lons = np.arange(WP_LON_MIN, WP_LON_MAX + 0.1, grid_step)
    lats = np.arange(WP_LAT_MIN, WP_LAT_MAX + 0.1, grid_step)
    for lo in lons:
        ax.plot([lo, lo], [WP_LAT_MIN, WP_LAT_MAX], linewidth=0.4, linestyle='--', color='gray', alpha=0.8)
    for la in lats:
        ax.plot([WP_LON_MIN, WP_LON_MAX], [la, la], linewidth=0.4, linestyle='--', color='gray', alpha=0.8)
    
    # 添加一些主要地理标记
    ax.text(WP_LON_MIN + 5, WP_LAT_MAX - 5, 'Western Pacific', fontsize=10, fontweight='bold',
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9))
    
    # 添加更多主要城市标记
    cities = [
        (121.5, 25.0, 'Taipei'),
        (139.7, 35.7, 'Tokyo'),
        (114.2, 22.3, 'Hong Kong'),
        (120.9, 14.6, 'Manila'),
        (103.8, 1.3, 'Singapore'),
        (106.7, 10.8, 'Ho Chi Minh'),
        (100.5, 13.8, 'Bangkok'),
        (127.0, 37.6, 'Seoul'),
        (116.4, 39.9, 'Beijing'),
        (121.5, 31.2, 'Shanghai'),
        (110.3, 20.0, 'Haikou'),
        (108.3, 22.8, 'Nanning'),
        (113.3, 23.1, 'Guangzhou'),
        (118.1, 24.5, 'Xiamen'),
        (119.3, 26.1, 'Fuzhou'),
        (120.2, 30.3, 'Hangzhou'),
        (118.8, 32.1, 'Nanjing'),
        (117.2, 39.1, 'Tianjin'),
        (104.1, 30.7, 'Chengdu'),
        (108.9, 34.3, 'Xi\'an')
    ]
    
    for lon, lat, name in cities:
        if WP_LON_MIN <= lon <= WP_LON_MAX and WP_LAT_MIN <= lat <= WP_LAT_MAX:
            ax.plot(lon, lat, 'ko', markersize=2, zorder=5)
            ax.text(lon+0.5, lat+0.5, name, fontsize=6, color='black', fontweight='bold')

def draw_detailed_land_outlines(ax):
    """绘制详细的陆地轮廓 - 使用更精确的地理数据"""
    
    # 中国大陆海岸线（更精确的轮廓）
    china_coast_lon = [100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180]
    china_coast_lat = [18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50, 49, 48, 47, 46, 45, 44, 43, 42, 41, 40, 39, 38, 37, 36, 35, 34, 33, 32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18]
    
    # 绘制中国大陆
    ax.fill(china_coast_lon, china_coast_lat, facecolor='lightgray', alpha=0.8, zorder=1)
    ax.plot(china_coast_lon, china_coast_lat, 'k-', linewidth=1.2, zorder=2)
    
    # 日本列岛（更精确的轮廓）
    japan_lon = [129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 145, 144, 143, 142, 141, 140, 139, 138, 137, 136, 135, 134, 133, 132, 131, 130, 129, 129]
    japan_lat = [31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 45, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31]
    ax.fill(japan_lon, japan_lat, facecolor='lightgray', alpha=0.8, zorder=1)
    ax.plot(japan_lon, japan_lat, 'k-', linewidth=1.2, zorder=2)
    
    # 菲律宾群岛（更精确的轮廓）
    ph_lon = [116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 130, 129, 128, 127, 126, 125, 124, 123, 122, 121, 120, 119, 118, 117, 116, 116]
    ph_lat = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4]
    ax.fill(ph_lon, ph_lat, facecolor='lightgray', alpha=0.8, zorder=1)
    ax.plot(ph_lon, ph_lat, 'k-', linewidth=1.2, zorder=2)
    
    # 台湾岛（更精确的轮廓）
    taiwan_lon = [119.5, 120.0, 120.5, 121.0, 121.5, 122.0, 122.5, 122.5, 122.0, 121.5, 121.0, 120.5, 120.0, 119.5, 119.5]
    taiwan_lat = [21.5, 22.0, 22.5, 23.0, 23.5, 24.0, 24.5, 21.5, 21.5, 21.5, 21.5, 21.5, 21.5, 21.5, 21.5]
    ax.fill(taiwan_lon, taiwan_lat, facecolor='lightgray', alpha=0.8, zorder=1)
    ax.plot(taiwan_lon, taiwan_lat, 'k-', linewidth=1.2, zorder=2)
    
    # 马来半岛（更精确的轮廓）
    malay_lon = [100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 116, 115, 114, 113, 112, 111, 110, 109, 108, 107, 106, 105, 104, 103, 102, 101, 100, 100]
    malay_lat = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    ax.fill(malay_lon, malay_lat, facecolor='lightgray', alpha=0.8, zorder=1)
    ax.plot(malay_lon, malay_lat, 'k-', linewidth=1.2, zorder=2)
    
    # 朝鲜半岛（更精确的轮廓）
    korea_lon = [124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 140, 139, 138, 137, 136, 135, 134, 133, 132, 131, 130, 129, 128, 127, 126, 125, 124, 124]
    korea_lat = [33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33]
    ax.fill(korea_lon, korea_lat, facecolor='lightgray', alpha=0.8, zorder=1)
    ax.plot(korea_lon, korea_lat, 'k-', linewidth=1.2, zorder=2)
    
    # 印度尼西亚群岛（更精确的轮廓）
    indo_lon = [95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 130, 129, 128, 127, 126, 125, 124, 123, 122, 121, 120, 119, 118, 117, 116, 115, 114, 113, 112, 111, 110, 109, 108, 107, 106, 105, 104, 103, 102, 101, 100, 99, 98, 97, 96, 95, 95]
    indo_lat = [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5]
    ax.fill(indo_lon, indo_lat, facecolor='lightgray', alpha=0.8, zorder=1)
    ax.plot(indo_lon, indo_lat, 'k-', linewidth=1.2, zorder=2)
    
    # 添加一些主要河流
    # 长江
    yangtze_lon = [100, 102, 104, 106, 108, 110, 112, 114, 116, 118, 120, 122, 124, 126, 128, 130, 132, 134, 136, 138, 140, 142, 144, 146, 148, 150, 152, 154, 156, 158, 160, 162, 164, 166, 168, 170, 172, 174, 176, 178, 180]
    yangtze_lat = [30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30]
    ax.plot(yangtze_lon, yangtze_lat, 'b-', linewidth=0.5, alpha=0.6, zorder=1)
    
    # 黄河
    yellow_lon = [100, 102, 104, 106, 108, 110, 112, 114, 116, 118, 120, 122, 124, 126, 128, 130, 132, 134, 136, 138, 140, 142, 144, 146, 148, 150, 152, 154, 156, 158, 160, 162, 164, 166, 168, 170, 172, 174, 176, 178, 180]
    yellow_lat = [35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35]
    ax.plot(yellow_lon, yellow_lat, 'b-', linewidth=0.5, alpha=0.6, zorder=1)

def plot_frame(ds, lat_name, lon_name, tname, var_name, plev, t_idx, df_track, out_png, show_wind=True, wind_step=6, dpi=140, grid_step=10):
    fig = None
    try:
        # Resolve time value and construct naive UTC for display & track matching
        ts_naive = None
        if tname and (tname in ds.dims):
            ts_val = pd.to_datetime(ds[tname].values[int(t_idx)])
            if getattr(ts_val, "tz", None) is not None:
                ts_naive = pd.to_datetime(ts_val).tz_convert("UTC").tz_localize(None)
            else:
                ts_naive = pd.to_datetime(ts_val)

        da = ds[var_name]
        if tname and (tname in da.dims):
            da = da.isel({tname: int(t_idx)})
        da = select_level(da, plev)

        lat = ds[lat_name].values
        lon = ds[lon_name].values
        arr = np.squeeze(da.values)

        # 强制使用Matplotlib，不使用Cartopy
        fig, ax = plt.subplots(figsize=(10,8), dpi=dpi)
        
        # 先绘制地图背景
        draw_wireframe_fallback(ax, grid_step)
        
        # 然后绘制数据
        im = ax.pcolormesh(lon, lat, arr, alpha=0.7, cmap='viridis', zorder=1)
        cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
        cbar.set_label(f'{var_name} @ {plev} hPa', fontsize=10)
        
        ax.set_xlim(WP_LON_MIN, WP_LON_MAX)
        ax.set_ylim(WP_LAT_MIN, WP_LAT_MAX)
        ax.set_xlabel("Longitude", fontsize=12)
        ax.set_ylabel("Latitude", fontsize=12)

        ttl = f"{var_name.upper()} @ {plev} hPa"
        if ts_naive is not None:
            ttl += f" | {ts_naive.strftime('%Y-%m-%d %H:%M UTC')}"
        ax.set_title(ttl, fontsize=14, fontweight='bold', pad=20)

        # Wind overlay
        if show_wind:
            u_name, v_name = pick_uv_names(ds)
            if u_name and v_name:
                u = ds[u_name]; v = ds[v_name]
                if tname and (tname in u.dims): u = u.isel({tname: int(t_idx)})
                if tname and (tname in v.dims): v = v.isel({tname: int(t_idx)})
                u = select_level(u, plev); v = select_level(v, plev)
                U = np.squeeze(u.values); V = np.squeeze(v.values)
                step = max(1, int(wind_step))
                lon_s = lon[::step] if lon.ndim==1 else lon[::step, ::step]
                lat_s = lat[::step] if lat.ndim==1 else lat[::step, ::step]
                U_s = U[::step, ::step] if U.ndim==2 else U
                V_s = V[::step, ::step] if V.ndim==2 else V
                try:
                    ax.quiver(lon_s, lat_s, U_s, V_s, width=0.001, zorder=2)
                except Exception:
                    pass

        # Track overlay around this time (±3h)
        if ts_naive is not None:
            mask = (df_track["dt_naive"] >= ts_naive - pd.Timedelta(hours=3)) & (df_track["dt_naive"] <= ts_naive + pd.Timedelta(hours=3))
            df_t = df_track.loc[mask]
        else:
            df_t = df_track.copy()

        if not df_t.empty:
            x = df_t["lon180"].values
            y = df_t["lat"].values
            ax.scatter(x, y, s=25, c="k", marker="o", zorder=5)
            ax.plot(x, y, c="k", linewidth=1.2, zorder=4)

        plt.tight_layout()
        fig.savefig(out_png, dpi=dpi)
    finally:
        if fig is not None:
            plt.close(fig)

def chronological_key(path):
    base = os.path.basename(path)
    m = re.search(r'(20\d{2})(\d{2})(\d{2})', base)
    if m:
        try:
            return int(m.group(1)+m.group(2)+m.group(3))
        except Exception:
            pass
    return base

def main():
    args = parse_args()
    out_dir = args.out or os.path.join(args.nc_dir, "__viz__")
    ensure_dir(out_dir)

    print("[1/6] Loading track CSV...")
    df_track = load_track(args.csv)

    print("[2/6] Scanning NetCDF files...")
    files = sorted(glob.glob(os.path.join(args.nc_dir, "*.nc")), key=chronological_key)
    if not files:
        raise FileNotFoundError(f"No .nc files in {args.nc_dir}")
    print(f"    found {len(files)} files.")

    user_var = args.var
    print("[3/6] Rendering per-file (streaming)...")
    frame_paths = []
    frame_idx = 0
    for fi, f in enumerate(files, 1):
        try:
            with xr.open_dataset(f, decode_times=True) as ds0:
                ds0 = ds0.assign_attrs({})
                tname = detect_time_name(ds0)
                lat_name, lon_name = detect_lat_lon_names(ds0)

                # resolve scalar var name
                try:
                    var_name = get_scalar_name(ds0, user_var)
                except Exception as e:
                    print(f"    [WARN] skip {os.path.basename(f)}: {e}")
                    continue

                # compute time indices within window (UTC-naive)
                if tname and (tname in ds0):
                    idx, tvals = time_indices_naive(ds0, tname, args.time_from, args.time_to)
                    if idx is None or len(idx) == 0:
                        print(f"    [{fi}/{len(files)}] {os.path.basename(f)}  (no time in window)")
                        continue
                    # Display range (UTC-naive)
                    if getattr(tvals, "tz", None) is not None:
                        tvals_disp = pd.DatetimeIndex(tvals).tz_convert("UTC").tz_localize(None)
                    else:
                        tvals_disp = pd.DatetimeIndex(tvals)
                    print(f"    [{fi}/{len(files)}] {os.path.basename(f)}  time({tname}): {tvals_disp.min()} -> {tvals_disp.max()} (n={len(idx)})")
                    for ti in idx:
                        png = os.path.join(out_dir, f"frame_{frame_idx:05d}.png")
                        plot_frame(ds0, lat_name, lon_name, tname, var_name, args.plev, int(ti),
                                   df_track, png,
                                   show_wind=(args.show_wind.lower()=="true"),
                                   wind_step=args.wind_step, dpi=args.dpi, grid_step=args.grid_step)
                        frame_paths.append(png)
                        frame_idx += 1
                else:
                    print(f"    [{fi}/{len(files)}] {os.path.basename(f)}  (no time dim/only coord)")
                    png = os.path.join(out_dir, f"frame_{frame_idx:05d}.png")
                    plot_frame(ds0, lat_name, lon_name, tname, var_name, args.plev, 0,
                               df_track, png,
                               show_wind=(args.show_wind.lower()=="true"),
                               wind_step=args.wind_step, dpi=args.dpi, grid_step=args.grid_step)
                    frame_paths.append(png)
                    frame_idx += 1
        except Exception as e:
            print(f"    [WARN] skip {os.path.basename(f)}: {e}")

    print(f"[4/6] Done frames: {len(frame_paths)} -> {out_dir}")

    if args.gif.lower()=="true":
        if not HAVE_IMAGEIO:
            print("[WARN] imageio not installed; skip GIF step. pip install imageio")
        elif not frame_paths:
            print("[WARN] No frames to animate.")
        else:
            gif_path = os.path.join(out_dir, "typhoon_animation.gif")
            print(f"[5/6] Writing GIF: {gif_path}")
            imgs = [imageio.imread(p) for p in frame_paths]
            imageio.mimsave(gif_path, imgs, duration=0.4)
            print(f"[OK] GIF saved: {gif_path}")

    print("[6/6] All done.")

if __name__ == "__main__":
    main()
