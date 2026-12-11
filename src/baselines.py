"""Step 2: classical baselines (SVM, Random Forest) on hand-crafted features.
Features (1,888-d, same as the rice protocol): HSV colour histograms + two LBP texture
histograms + HOG shape descriptor, computed on a 128x128 copy.
Hyper-parameters are chosen on the validation split only; the test split is
scored once with the chosen setting.

Usage: python src/baselines.py --data data --out results
"""
import argparse, itertools, os, sys, time
import numpy as np
from PIL import Image
from skimage.feature import hog, local_binary_pattern
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, os.path.dirname(__file__))
from common import load_split, metrics, save_json, CLASSES


def features(img):
    im = Image.fromarray(img).resize((128, 128), Image.BILINEAR)
    hsv = np.asarray(im.convert("HSV"))
    color = np.concatenate([np.histogram(hsv[..., c], bins=32, range=(0, 256), density=True)[0] for c in range(3)])
    gray = np.asarray(im.convert("L"))
    lbp1 = local_binary_pattern(gray, P=8, R=1, method="uniform")
    lbp2 = local_binary_pattern(gray, P=16, R=2, method="uniform")
    lbp_h = np.concatenate([np.histogram(lbp1, bins=10, range=(0, 10), density=True)[0],
                            np.histogram(lbp2, bins=18, range=(0, 18), density=True)[0]])
    h = hog(gray, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), feature_vector=True)
    return np.concatenate([color, lbp_h, h]).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--splits", default="splits.csv")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    F = {}
    for s in ["train", "val", "test"]:
        x, y, paths = load_split(a.data, s, splits=a.splits)
        F[s] = (np.stack([features(i) for i in x]), y)
        if s == "test":
            test_paths = paths
    print("feature length:", F["train"][0].shape[1])

    grids = {
        "svm": [dict(C=C, gamma="scale") for C in [1, 10, 100]],
        "random_forest": [dict(max_features=m) for m in ["sqrt", 0.05]],
    }
    for name, grid in grids.items():
        best, best_cfg, log = -1, None, []
        for cfg in grid:
            if name == "svm":
                model = make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced", **cfg))
            else:
                model = RandomForestClassifier(n_estimators=500, class_weight="balanced", n_jobs=-1, random_state=42, **cfg)
            t = time.time()
            model.fit(*F["train"])
            va = (model.predict(F["val"][0]) == F["val"][1]).mean()
            log.append({"params": cfg, "val_accuracy": float(va), "fit_seconds": round(time.time() - t, 1)})
            print(name, cfg, "val", round(va, 4))
            if va > best:
                best, best_cfg, best_model = va, cfg, model
        pred = best_model.predict(F["test"][0])
        res = {"model": name, "features": "HSV hist 3x32 (96) + uniform LBP P8R1 (10) + P16R2 (18) + HOG (1764) = 1888-d", "chosen_params": best_cfg,
               "val_accuracy": float(best), "search_log": log, "splits_file": a.splits, "test": metrics(F["test"][1], pred),
               "test_predictions": [{"path": p, "true": CLASSES[t], "pred": CLASSES[q]}
                                    for p, t, q in zip(test_paths, F["test"][1].tolist(), pred.tolist())]}
        save_json(res, os.path.join(a.out, f"{name}{a.tag}.json"))
        print(name, "TEST acc", round(res["test"]["accuracy"], 4), "macro-F1", round(res["test"]["macro_f1"], 4))


if __name__ == "__main__":
    main()
