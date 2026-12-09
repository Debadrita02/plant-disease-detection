import json
import os
import matplotlib.pyplot as plt

os.makedirs("outputs", exist_ok=True)

with open("models/history.json", "r") as f:
    history = json.load(f)

with open("models/class_names.json", "r") as f:
    class_names = json.load(f)

cnn_hist = history["cnn"]
mb_acc = history["mb_acc"]
mb_val_acc = history["mb_val_acc"]
mb_loss = history["mb_loss"]
mb_val_loss = history["mb_val_loss"]

epochs_cnn = range(1, len(cnn_hist["accuracy"]) + 1)
epochs_mb = range(1, len(mb_acc) + 1)

# 1. Accuracy & Loss Curves
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].plot(epochs_cnn, cnn_hist["accuracy"], "o--", label="Custom CNN Train Acc")
axes[0].plot(epochs_cnn, cnn_hist["val_accuracy"], "s--", label="Custom CNN Val Acc")
axes[0].plot(epochs_mb, mb_acc, "o-", linewidth=2, label="MobileNetV2 Train Acc")
axes[0].plot(epochs_mb, mb_val_acc, "s-", linewidth=2, label="MobileNetV2 Val Acc")
axes[0].set_title("Model Accuracy Comparison")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(epochs_cnn, cnn_hist["loss"], "o--", label="Custom CNN Train Loss")
axes[1].plot(epochs_cnn, cnn_hist["val_loss"], "s--", label="Custom CNN Val Loss")
axes[1].plot(epochs_mb, mb_loss, "o-", linewidth=2, label="MobileNetV2 Train Loss")
axes[1].plot(epochs_mb, mb_val_loss, "s-", linewidth=2, label="MobileNetV2 Val Loss")
axes[1].set_title("Model Loss Comparison")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("outputs/training_curves.png", dpi=200)
plt.close()

# 2. Final Validation Accuracy Bar Chart
models_list = ["Custom CNN", "MobileNetV2"]
final_val_acc = [cnn_hist["val_accuracy"][-1] * 100, mb_val_acc[-1] * 100]

plt.figure(figsize=(6, 4.5))
bars = plt.bar(models_list, final_val_acc, color=["#5B8FF9", "#5AD8A6"], width=0.45)
plt.ylim(0, 105)
plt.ylabel("Validation Accuracy (%)")
plt.title(f"Final Validation Accuracy ({len(class_names)} Plant Classes)")
for bar, val in zip(bars, final_val_acc):
    plt.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.2f}%", ha="center", fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/model_comparison.png", dpi=200)
plt.close()

print("=== EVALUATION SUMMARY ===")
print(f"Total Classes: {len(class_names)}")
print(f"Custom CNN Final Val Accuracy:  {final_val_acc[0]:.2f}% (Loss: {cnn_hist['val_loss'][-1]:.4f})")
print(f"MobileNetV2 Final Val Accuracy: {final_val_acc[1]:.2f}% (Loss: {mb_val_loss[-1]:.4f})")
print("Saved charts to outputs/training_curves.png and outputs/model_comparison.png")
