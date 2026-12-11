"""Step 6: figures for the README and reports (saved to figures/)."""
import glob, json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from common import CLASSES

plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
FIG, R, D = "figures", "results", "data"
os.makedirs(FIG, exist_ok=True)
SHORT = ["Bact. blight", "Curl virus", "Healthy", "Herbicide dmg", "Leaf hopper", "Leaf redding", "Variegation"]


def class_distribution():
    df = pd.read_csv(os.path.join(D, "splits.csv"))
    ct = pd.crosstab(df.label, df.split).reindex(CLASSES)[["train", "val", "test"]]
    ax = ct.plot.bar(stacked=True, figsize=(7.5, 3.8), color=["#3b6ea5", "#e0a03a", "#5a9e57"])
    ax.set_xticklabels(SHORT, rotation=30, ha="right")
    ax.set_ylabel("Images"); ax.set_xlabel("")
    ax.set_title("Images per class and split (leaf-grouped split, n = %d)" % len(df))
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "class_distribution.png"), dpi=200); plt.close()


def samples():
    df = pd.read_csv(os.path.join(D, "splits.csv"))
    fig, axs = plt.subplots(1, 7, figsize=(12, 2.3))
    for ax, c, s in zip(axs, CLASSES, SHORT):
        p = df[(df.label == c) & (df.split == "train")].sort_values("path").path.iloc[0]
        ax.imshow(Image.open(os.path.join(D, p)).resize((200, 200))); ax.set_title(s, fontsize=9); ax.axis("off")
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "sample_images.png"), dpi=200); plt.close()


def same_leaf_examples():
    """Repeat photos of one leaf found by ORB matching (why a grouped split is needed)."""
    df = pd.read_csv(os.path.join(D, "splits.csv"))
    big = df.group.value_counts()
    groups = [g for g in big.index if big[g] >= 4][:4]
    fig, axs = plt.subplots(len(groups), 4, figsize=(7, 1.9 * len(groups)))
    for r, g in enumerate(groups):
        ps = df[df.group == g].sort_values("path").path.iloc[:4]
        for c, p in enumerate(ps):
            axs[r, c].imshow(Image.open(os.path.join(D, p)).resize((160, 160))); axs[r, c].axis("off")
    fig.suptitle("Examples of same-leaf groups (each row = one group)", fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "same_leaf_groups.png"), dpi=200); plt.close()


def confusion(run_name, title):
    d = json.load(open(os.path.join(R, run_name + ".json")))
    cm = np.array(d["test"]["confusion_matrix"])
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(7):
        for j in range(7):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cmn[i, j] > 0.6 else "black", fontsize=9)
    ax.set_xticks(range(7)); ax.set_xticklabels(SHORT, rotation=40, ha="right")
    ax.set_yticks(range(7)); ax.set_yticklabels(SHORT)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class"); ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, label="Row-normalised share")
    plt.tight_layout(); plt.savefig(os.path.join(FIG, f"confusion_{run_name}.png"), dpi=200); plt.close()


def curves():
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    for p in sorted(glob.glob(os.path.join(R, "*seed42.json"))):
        d = json.load(open(p))
        if "history" not in d or "naive" in p:
            continue
        h = d["history"]
        e = [x["epoch"] for x in h]
        axs[0].plot(e, [x["train_loss"] for x in h], label=d["arch"])
        axs[1].plot(e, [100 * x["val_accuracy"] for x in h], label=d["arch"])
    axs[0].set_title("Training loss (seed 42)"); axs[0].set_xlabel("Epoch"); axs[0].set_ylabel("Cross-entropy (label smoothing 0.1)")
    axs[1].set_title("Validation accuracy (seed 42)"); axs[1].set_xlabel("Epoch"); axs[1].set_ylabel("Accuracy (%)")
    for a in axs:
        a.legend(fontsize=8); a.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "training_curves.png"), dpi=200); plt.close()


def comparison():
    s = json.load(open(os.path.join(R, "summary.json")))
    rows = [r for r in s["rows"] if r["split"] == "group"]
    order = ["svm", "random_forest", "scratch_cnn", "efficientnet_b0", "convnext_tiny"]
    rows = sorted(rows, key=lambda r: order.index(r["model"]) if r["model"] in order else 99)
    names = [r["model"].replace("_", " ") for r in rows]
    m = [100 * r["test_accuracy_mean"] for r in rows]
    sd = [100 * (r["test_accuracy_std"] or 0) for r in rows]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    b = ax.bar(names, m, yerr=sd, capsize=4, color="#3b6ea5")
    for bar, v in zip(b, m):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", fontsize=9)
    ax.set_ylim(0, 100); ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Test accuracy on the leaf-grouped split (error bar = SD over seeds)", fontsize=10)
    plt.xticks(rotation=15); plt.tight_layout(); plt.savefig(os.path.join(FIG, "model_comparison.png"), dpi=200); plt.close()


if __name__ == "__main__":
    class_distribution(); samples(); same_leaf_examples(); curves(); comparison()
    s = json.load(open(os.path.join(R, "summary.json")))
    final = s["final_model"]
    confusion(f"{final}_seed42", f"Confusion matrix, {final} (seed 42), test set")
    confusion("random_forest", "Confusion matrix, Random Forest, test set")
    print("figures written to", FIG)
