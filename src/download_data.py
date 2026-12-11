"""Step 0: download the SAR-CLD-2024 raw images (CC BY 4.0) from the Hugging Face
mirror maintained by Project AgML, and verify the file hash.

Original dataset: Bishshash et al., "SAR-CLD-2024: A Comprehensive Dataset for Cotton
Leaf Disease Detection", Mendeley Data, V2, doi:10.17632/b3jy2p6k8w.2 (CC BY 4.0).
Only the RAW config is used. The 'augmented' config is deliberately NOT used,
because augmented copies of one photo could land in both train and test.

Usage: python src/download_data.py --out data_raw
"""
import argparse, hashlib, os, urllib.request

URL = ("https://huggingface.co/datasets/Project-AgML/cotton_leaf_disease_classification_bangladesh_2/"
       "resolve/main/raw/train-00000-of-00001.parquet")
SHA256 = "ab43f76965bd7e4e437ebc52d7dff0c2f04175ecf778e5a971d62742308569a3"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_raw")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "sar_cld_raw.parquet")
    if not os.path.exists(path):
        print("downloading", URL)
        urllib.request.urlretrieve(URL, path)
    got = sha256(path)
    if got != SHA256:
        raise SystemExit(f"hash mismatch: expected {SHA256}, got {got}. Delete the file and retry.")
    print("OK", path, got)


if __name__ == "__main__":
    main()
