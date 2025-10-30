import xarray as xr
import netCDF4 as nc

# 检查原始HRRR输出
print("=== Raw HRRR Output Analysis ===")

# 检查组结构
with nc.Dataset('generated_hrrr_output.nc', 'r') as f:
    groups = list(f.groups.keys())
    print(f"Groups: {groups}")

# 检查每个组的数据
for g in groups:
    print(f"\nGroup '{g}':")
    group_ds = xr.open_dataset('generated_hrrr_output.nc', group=g)
    print(f"  Variables: {list(group_ds.data_vars.keys())}")
    
    if '10u' in group_ds.data_vars:
        u_wind = group_ds['10u']
        print(f"  10u range: {u_wind.min().values:.3f} to {u_wind.max().values:.3f}")
        print(f"  10u shape: {u_wind.shape}")
    
    group_ds.close()

print("\n=== Comparison with HRRR-mini stats ===")
import json
with open('datasets/hrrr_mini/stats.json', 'r') as f:
    stats = json.load(f)

print(f"HRRR-mini output 10u stats:")
print(f"  Mean: {stats['output']['10u']['mean']}")
print(f"  Std: {stats['output']['10u']['std']}")

print(f"\nExpected physical range (mean ± 3*std):")
mean = stats['output']['10u']['mean']
std = stats['output']['10u']['std']
print(f"  {mean - 3*std:.3f} to {mean + 3*std:.3f} m/s")

