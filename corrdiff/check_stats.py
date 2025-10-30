import json

# 加载统计信息
with open('datasets/hrrr_mini/stats.json', 'r') as f:
    stats = json.load(f)

print("=== HRRR-mini Dataset Statistics ===")
print("\nInput stats for u10m:")
print(f"  Mean: {stats['input']['u10m']['mean']}")
print(f"  Std: {stats['input']['u10m']['std']}")

print("\nOutput stats for 10u:")
print(f"  Mean: {stats['output']['10u']['mean']}")
print(f"  Std: {stats['output']['10u']['std']}")

print("\nInput stats for v10m:")
print(f"  Mean: {stats['input']['v10m']['mean']}")
print(f"  Std: {stats['input']['v10m']['std']}")

print("\nOutput stats for 10v:")
print(f"  Mean: {stats['output']['10v']['mean']}")
print(f"  Std: {stats['output']['10v']['std']}")


