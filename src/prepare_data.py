"""Step 1: extract SAR-CLD-2024 raw images, remove exact duplicates, group
near-duplicates (perceptual hash), and make a stratified, group-aware
70/15/15 train/validation/test split with a fixed seed.

Usage: python src/prepare_data.py --parquet <raw parquet> --out data
"""
import argparse, hashlib, io, json, os, sys
from collections import Counter, defaultdict

import imagehash
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

CLASSES = ["Bacterial Blight", "Curl Virus", "Healthy Leaf", "Herbicide Growth Damage",
           "Leaf Hopper Jassids", "Leaf Redding", "Leaf Variegation"]
SEED = 42
NEAR_DUP_HAMMING = 4   # pHash distance at/below which two images are near-duplicates (cross-label ones are dropped)
SAME_LEAF_HAMMING = 12   # rule 1: pHash distance at/below which two photos are treated as the same leaf
SAME_LEAF_COSINE = 0.95  # rule 2: cosine similarity of ImageNet EfficientNet-B0 embeddings
SAME_LEAF_INLIERS = 20   # rule 3: ORB + RANSAC inlier matches (checked against each image's 100 most similar images)
CANDIDATES = 100
# The rules were set after visual inspection showed many repeat photos of the same leaf
# (re-shot, shifted or cropped). They are deliberately conservative: over-grouping only
# makes the split stricter, never easier.


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    np.random.seed(SEED)

    table = pq.read_table(args.parquet).to_pandas()
    print("rows in parquet:", len(table))
    img_dir = os.path.join(args.out, "images")
    records, seen_sha = [], {}
    exact_dups = []
    # first pass: find byte-identical files and whether their labels agree
    sha_labels = defaultdict(set)
    for i, row in table.iterrows():
        sha_labels[hashlib.sha256(row["image"]["bytes"]).hexdigest()].add(int(row["label"]))
    conflicting_sha = {s for s, labs in sha_labels.items() if len(labs) > 1}
    conflict_removed = []
    for i, row in table.iterrows():
        raw = row["image"]["bytes"]
        label = CLASSES[int(row["label"])]
        sha = hashlib.sha256(raw).hexdigest()
        if sha in conflicting_sha:  # same file carries two different labels: label is unreliable, drop every copy
            conflict_removed.append((int(i), label))
            continue
        if sha in seen_sha:
            exact_dups.append((i, seen_sha[sha], label))
            continue
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        fname = f"{label.replace(' ', '_')}_{i:05d}.jpg"
        d = os.path.join(img_dir, label.replace(" ", "_"))
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, fname)
        with open(path, "wb") as f:  # keep original bytes, no re-encoding
            f.write(raw)
        seen_sha[sha] = i
        records.append({"idx": i, "path": os.path.relpath(path, args.out), "label": label,
                        "width": im.width, "height": im.height,
                        "phash": str(imagehash.phash(im))})
    df = pd.DataFrame(records)
    print("exact duplicates removed:", len(exact_dups),
          "| images dropped because identical files had conflicting labels:", len(conflict_removed))

    # near-duplicate grouping with pHash
    hashes = np.array([imagehash.hex_to_hash(h).hash.flatten() for h in df.phash])
    n = len(df)
    uf = UnionFind(n)
    near_pairs, cross_label_pairs = 0, []
    for a in range(n):
        dist = (hashes[a + 1:] != hashes[a]).sum(axis=1)
        for off in np.where(dist <= NEAR_DUP_HAMMING)[0]:
            b = a + 1 + off
            uf.union(a, b)
            near_pairs += 1
            if df.label[a] != df.label[b]:
                cross_label_pairs.append((df.path[a], df.path[b], int(dist[off])))
    df["group"] = [uf.find(k) for k in range(n)]
    # near-duplicates with different labels: label is unreliable, drop both images
    bad_paths = {p for a, b, _ in cross_label_pairs for p in (a, b)}
    for p in bad_paths:
        os.remove(os.path.join(args.out, p))
    df = df[~df.path.isin(bad_paths)].reset_index(drop=True)
    n = len(df)
    hashes = np.array([imagehash.hex_to_hash(h).hash.flatten() for h in df.phash])

    # same-leaf grouping: pHash <= SAME_LEAF_HAMMING  OR  embedding cosine >= SAME_LEAF_COSINE
    from embed import embed_paths
    emb = embed_paths([os.path.join(args.out, p) for p in df.path])
    np.savez(os.path.join(args.out, "embeddings.npz"), f=emb, paths=np.array(df.path, dtype=str))
    sim = emb @ emb.T
    np.fill_diagonal(sim, -1)
    from same_leaf import keypoints, inlier_counts
    cand = sorted({(min(i, j), max(i, j)) for i in range(n) for j in np.argsort(-sim[i])[:CANDIDATES]})
    K = keypoints([os.path.join(args.out, p) for p in df.path])
    inl = inlier_counts(K, cand)
    uf = UnionFind(n)
    links = Counter()
    for (a, b), k in zip(cand, inl):
        if k >= SAME_LEAF_INLIERS:
            uf.union(a, b); links["orb_inliers"] += 1
    for a in range(n):
        dist = (hashes[a + 1:] != hashes[a]).sum(axis=1)
        for off in np.where(dist <= SAME_LEAF_HAMMING)[0]:
            uf.union(a, a + 1 + off); links["phash"] += 1
        for off in np.where(sim[a, a + 1:] >= SAME_LEAF_COSINE)[0]:
            uf.union(a, a + 1 + off); links["cosine"] += 1
    same_leaf_links = sum(links.values())
    df["group"] = [uf.find(k) for k in range(n)]
    group_sizes = Counter(df.group)
    print("same-leaf links:", same_leaf_links, "| groups:", len(group_sizes),
          "| multi-image groups:", sum(1 for v in group_sizes.values() if v > 1),
          "| largest group:", max(group_sizes.values()))
    group_sizes = Counter(df.group)
    print("near-duplicate pairs:", near_pairs, "| groups with >1 image:",
          sum(1 for v in group_sizes.values() if v > 1),
          "| cross-label near-duplicate pairs:", len(cross_label_pairs))

    # stratified group split: 70 / 15 / 15
    y = df.label.values
    g = df.group.values
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEED)
    fold_of = np.empty(n, dtype=int)
    for k, (_, te) in enumerate(sgkf.split(np.zeros(n), y, g)):
        fold_of[te] = k
    split = np.where(fold_of < 14, "train", np.where(fold_of < 17, "val", "test"))
    df["split"] = split
    df.to_csv(os.path.join(args.out, "splits.csv"), index=False)
    # comparison only: a NAIVE image-level stratified split that ignores same-leaf groups
    from sklearn.model_selection import train_test_split
    tr_i, rest = train_test_split(np.arange(n), test_size=0.30, stratify=y, random_state=SEED)
    va_i, te_i = train_test_split(rest, test_size=0.50, stratify=y[rest], random_state=SEED)
    naive = df.copy()
    naive.loc[tr_i, "split"], naive.loc[va_i, "split"], naive.loc[te_i, "split"] = "train", "val", "test"
    naive.to_csv(os.path.join(args.out, "splits_naive.csv"), index=False)

    # leakage check: no group may appear in two splits
    leak = df.groupby("group").split.nunique()
    assert (leak == 1).all(), "group leakage between splits"
    summary = {
        "source": "SAR-CLD-2024 raw (Bishshash et al., Data in Brief 57:110913, 2024), CC BY 4.0, via Hugging Face Project-AgML/cotton_leaf_disease_classification_bangladesh_2 (raw config)",
        "rows_in_source": int(len(table)),
        "exact_duplicates_removed_same_label": len(exact_dups),
        "conflicting_label_identical_files_removed": [{"row": r, "label": l} for r, l in conflict_removed],
        "cross_label_near_duplicates_removed": len(bad_paths),
        "images_used": int(n),
        "near_duplicate_threshold_phash_bits": NEAR_DUP_HAMMING,
        "near_duplicate_pairs": int(near_pairs),
        "same_leaf_rule": (f"same group if pHash distance <= {SAME_LEAF_HAMMING}, OR ImageNet EfficientNet-B0 cosine >= "
                           f"{SAME_LEAF_COSINE}, OR >= {SAME_LEAF_INLIERS} ORB+RANSAC inliers (checked among each image's "
                           f"{CANDIDATES} most similar images); groups are transitive (connected components)"),
        "same_leaf_links": {k: int(v) for k, v in links.items()},
        "candidate_pairs_checked_with_orb": int(len(cand)),
        "groups": int(len(group_sizes)),
        "multi_image_groups": int(sum(1 for v in group_sizes.values() if v > 1)),
        "images_in_multi_image_groups": int(sum(v for v in group_sizes.values() if v > 1)),
        "largest_group": int(max(group_sizes.values())),
        "cross_label_near_duplicate_pairs": [list(p) for p in cross_label_pairs],
        "image_size_counts": {f"{w}x{h}": int(c) for (w, h), c in Counter(zip(df.width, df.height)).most_common(10)},
        "split_counts": {s: {c: int(((df.split == s) & (df.label == c)).sum()) for c in CLASSES} for s in ["train", "val", "test"]},
        "split_totals": {s: int((df.split == s).sum()) for s in ["train", "val", "test"]},
        "group_leakage_between_splits": 0,
        "seed": SEED,
    }
    with open(os.path.join(args.out, "data_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "cross_label_near_duplicate_pairs"}, indent=2))


if __name__ == "__main__":
    main()
