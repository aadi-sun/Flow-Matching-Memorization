
import json
import matplotlib.pyplot as plt

with open("results/baseline_unet_history.json", "r") as f:
    history = json.load(f)

plt.figure(figsize=(8, 5))
plt.plot(history["train_loss"], label="Training loss")
plt.plot(history["val_loss"], label="Validation loss")
plt.xlabel("Epoch")
plt.ylabel("Flow Matching MSE")
plt.title("Baseline Flow Matching Training")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("results/baseline_unet_loss.png", dpi=150)
plt.show()
