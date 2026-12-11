"""Group-level bootstrap for the leaf-grouped test set (same method as the rice study).
Photos in one same-leaf group are not independent, so the image-level bootstrap
understates uncertainty. Whole groups are resampled 1,000 times (seed 42)."""
import glob, json, os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
df = pd.read_csv(os.path.join(ROOT, "data", "splits.csv"))
te = df[df.split == "test"]
group_of = dict(zip(te.path, te.group))
ug = np.array(sorted(set(te.group)))
rng = np.random.default_rng(42)
draws = [rng.choice(ug, len(ug), replace=True) for _ in range(1000)]
out = {"n_test": int(len(te)), "n_test_groups": int(len(ug)), "runs": {}}
for p in sorted(glob.glob(os.path.join(ROOT, "results", "*.json"))):
    d = json.load(open(p))
    if "test_predictions" not in d or d.get("splits_file", "splits.csv") != "splits.csv":
        continue
    per = pd.DataFrame(d["test_predictions"])
    per["ok"] = (per.true == per.pred).astype(float)
    per["group"] = per.path.map(group_of)
    gsum = per.groupby("group").ok.agg(["sum", "count"])
    accs = [gsum.loc[g, "sum"].sum() / gsum.loc[g, "count"].sum() for g in draws]
    out["runs"][os.path.basename(p)[:-5]] = {"accuracy": float(per.ok.mean()),
                                              "group_ci95": [float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))]}
json.dump(out, open(os.path.join(ROOT, "results", "group_bootstrap.json"), "w"), indent=2)
print(json.dumps(out, indent=1))
