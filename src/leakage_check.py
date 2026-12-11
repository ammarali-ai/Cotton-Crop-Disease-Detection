"""Step 4: train/test overlap audit. For every validation and test image, find the
closest training image by perceptual hash (pHash, 64 bits) and by SHA-256.
Counts are reported at several Hamming-distance thresholds.

Usage: python src/leakage_check.py --data data --out results
"""
import argparse, hashlib, os, sys
import imagehash
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from common import save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    df = pd.read_csv(os.path.join(a.data, "splits.csv"))
    df["sha"] = [hashlib.sha256(open(os.path.join(a.data, p), "rb").read()).hexdigest() for p in df.path]
    bits = np.array([imagehash.hex_to_hash(h).hash.flatten() for h in df.phash])
    tr = df.split.values == "train"
    z = np.load(os.path.join(a.data, "embeddings.npz"))
    assert list(z["paths"]) == list(df.path)
    emb = z["f"]
    out = {"method": "SHA-256 (byte-identical), pHash (64-bit, imagehash 4.3) Hamming distance, ImageNet EfficientNet-B0 embedding cosine, and ORB+RANSAC inliers against the 100 most similar TRAIN images"}
    for s in ["val", "test"]:
        idx = np.where(df.split.values == s)[0]
        mind = np.array([(bits[tr] != bits[i]).sum(axis=1).min() for i in idx])
        exact = int(df.sha[idx].isin(set(df.sha[tr])).sum())
        nearest = [int(np.where(tr)[0][(bits[tr] != bits[i]).sum(axis=1).argmin()]) for i in idx]
        close = [{"path": df.path[i], "nearest_train": df.path[j], "distance": int(d)}
                 for i, j, d in zip(idx, nearest, mind) if d <= 12]
        out[s + "_close_pairs_le_12"] = sorted(close, key=lambda c: c["distance"])
        cos = (emb[idx] @ emb[tr].T).max(axis=1)
        out[s + "_top_cosine_pairs"] = [{"path": df.path[i], "nearest_train": df.path[np.where(tr)[0][(emb[tr] @ emb[i]).argmax()]],
                                        "cosine": round(float(c), 4)} for i, c in sorted(zip(idx, cos), key=lambda t: -t[1])[:16]]
        out[s] = {"n": int(len(idx)), "byte_identical_to_train": exact,
                  "max_embedding_cosine_to_train": round(float(cos.max()), 4),
                  "embedding_cosine_ge_0.92": int((cos >= 0.92).sum()),
                  **{f"phash_distance_le_{t}": int((mind <= t).sum()) for t in (0, 4, 8, 12)},
                  "min_distance": int(mind.min()), "median_distance": float(np.median(mind))}
    # ORB + RANSAC audit: each val/test image against its 100 most similar TRAIN images
    from same_leaf import keypoints, inlier_counts, ORB_SIZE
    K = keypoints([os.path.join(a.data, p) for p in df.path])
    tri = np.where(tr)[0]
    for s in ["val", "test"]:
        idx = np.where(df.split.values == s)[0]
        pairs = [(int(i), int(tri[j])) for i in idx for j in np.argsort(-(emb[tri] @ emb[i]))[:100]]
        inl = inlier_counts(K, pairs).reshape(len(idx), 100).max(axis=1)
        out[s].update({"orb_pairs_checked": len(pairs), "orb_max_inliers_to_train": int(inl.max()),
                       "orb_inliers_ge_20": int((inl >= 20).sum()), "orb_inliers_ge_15": int((inl >= 15).sum()),
                       "orb_median_of_max_inliers": float(np.median(inl))})
        out[s + "_flagged_orb_ge_15"] = [df.path[i] for i, k in zip(idx, inl) if k >= 15]
        out[s + "_flagged_orb_ge_20"] = [df.path[i] for i, k in zip(idx, inl) if k >= 20]
    out["group_overlap_between_splits"] = int((df.groupby("group").split.nunique() > 1).sum())
    save_json(out, os.path.join(a.out, "leakage_check.json"))
    print({k: v for k, v in out.items() if 'pairs' not in k and 'flagged' not in k})


if __name__ == "__main__":
    main()
