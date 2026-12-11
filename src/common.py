"""Shared helpers: class list, cached image loading, metrics."""
import json, os
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix

CLASSES = ["Bacterial Blight", "Curl Virus", "Healthy Leaf", "Herbicide Growth Damage",
           "Leaf Hopper Jassids", "Leaf Redding", "Leaf Variegation"]
CACHE_SIZE = 256  # images are cached once at 256x256 (originals are 800x800)


def load_split(data_dir, split, size=CACHE_SIZE, splits="splits.csv"):
    """Return uint8 array (N,H,W,3), int labels, paths for one split (cached to .npz)."""
    tag = "" if splits == "splits.csv" else "_" + os.path.splitext(splits)[0]
    cache = os.path.join(data_dir, f"cache{tag}_{split}_{size}.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=False)
        return z["x"], z["y"], list(z["paths"])
    df = pd.read_csv(os.path.join(data_dir, splits))
    df = df[df.split == split].sort_values("path").reset_index(drop=True)
    xs = [np.asarray(Image.open(os.path.join(data_dir, p)).convert("RGB").resize((size, size), Image.BICUBIC))
          for p in df.path]
    x = np.stack(xs)
    y = np.array([CLASSES.index(c) for c in df.label])
    np.savez(cache, x=x, y=y, paths=np.array(df.path, dtype=str))
    return x, y, list(df.path)


def metrics(y_true, y_pred, n_boot=1000, seed=0):
    acc = accuracy_score(y_true, y_pred)
    mf1 = f1_score(y_true, y_pred, average="macro")
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=range(len(CLASSES)), zero_division=0)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    boots = []
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        boots.append((yt[idx] == yp[idx]).mean())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "accuracy": float(acc), "accuracy_95ci": [float(lo), float(hi)],
        "macro_f1": float(mf1),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                      for i, c in enumerate(CLASSES)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=range(len(CLASSES))).tolist(),
    }


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
