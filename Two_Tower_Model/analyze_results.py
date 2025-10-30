import json

with open('./outputs/training_history.json', 'r') as f:
    data = json.load(f)

train_acc = data['train']['accuracy_top1']
val_acc = data['val']['accuracy_top1']
train_loss = data['train']['loss']
val_loss = data['val']['loss']
train_top5 = data['train']['accuracy_top5']
val_top5 = data['val']['accuracy_top5']

print("="*80)
print("RANDOM SPLIT TRAINING RESULTS")
print("="*80)

print("\nFINAL RESULTS:")
print(f"  Train Acc@1: {train_acc[-1]:.2%}")
print(f"  Val Acc@1:   {val_acc[-1]:.2%}")
print(f"  Train Acc@5: {train_top5[-1]:.2%}")
print(f"  Val Acc@5:   {val_top5[-1]:.2%}")
print(f"  Train Loss:  {train_loss[-1]:.4f}")
print(f"  Val Loss:    {val_loss[-1]:.4f}")

best_val_acc = max(val_acc)
best_epoch = val_acc.index(best_val_acc) + 1

print(f"\nBEST VALIDATION:")
print(f"  Best Val Acc@1: {best_val_acc:.2%} (Epoch {best_epoch})")

gap = (train_acc[-1] - val_acc[-1]) * 100

print(f"\nOVERFITTING:")
print(f"  Gap: {gap:.2f}%")

print("\n" + "="*80)
print("COMPARISON WITH YEAR-BASED SPLIT")
print("="*80)
print("\nYear-based split (2018-2020 train, 2021 test):")
print("  Train: 97.63%  vs  Val: 10.55%  -->  Gap: 87%")
print("\nRandom split (80/20 mixed):")
print(f"  Train: {train_acc[-1]:.2%}  vs  Val: {val_acc[-1]:.2%}  -->  Gap: {gap:.1f}%")

improvement = val_acc[-1] - 0.1055
print(f"\nVALIDATION IMPROVEMENT: {improvement:+.2%}")

if val_acc[-1] > 0.5:
    print("\n*** SUCCESS! Model works well with proper data split ***")
elif val_acc[-1] > 0.3:
    print("\n*** GOOD! Model shows decent performance ***")
elif val_acc[-1] > 0.15:
    print("\n*** IMPROVED but still needs work ***")
else:
    print("\n*** STILL POOR - fundamental model issues ***")

print("="*80)

