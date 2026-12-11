"""Step 5: collect every saved result into results/summary.json and results/summary.md.
Rules fixed before looking at test numbers:
  * the headline ("final") model is the architecture with the highest MEAN VALIDATION accuracy
    on the leaf-grouped split; test accuracy plays no part in the choice;
  * mean +- sample standard deviation over seeds where more than one seed was run;
  * sensitivity check: test accuracy recomputed without test images that have >= 20 or >= 15
    ORB+RANSAC inliers to any training image (results/leakage_check.json).
Percentages are rounded to 1 decimal place; proportions in JSON are unrounded.
"""
import glob, json, os, re, statistics as st
import numpy as np

R = "results"


def load(path):
    with open(path) as f:
        return json.load(f)


def sens(run, flagged):
    preds = run.get("test_predictions")
    if not preds:
        return None
    keep = [p for p in preds if p["path"] not in flagged]
    return {"n": len(keep), "accuracy": sum(p["true"] == p["pred"] for p in keep) / len(keep)}


def main():
    leak = load(os.path.join(R, "leakage_check.json"))
    f20, f15 = set(leak["test_flagged_orb_ge_20"]), set(leak["test_flagged_orb_ge_15"])
    runs = {}
    for p in sorted(glob.glob(os.path.join(R, "*.json"))):
        name = os.path.basename(p)[:-5]
        if name in ("leakage_check", "summary", "environment", "group_bootstrap"):
            continue
        d = load(p)
        split = "naive" if "naive" in name else "group"
        arch = re.sub(r"(_naive)?(_seed\d+)?$", "", name.replace("_naive_", "_"))
        runs.setdefault((split, arch), []).append((name, d))
    rows = []
    for (split, arch), lst in sorted(runs.items()):
        acc = [d["test"]["accuracy"] for _, d in lst]
        f1 = [d["test"]["macro_f1"] for _, d in lst]
        va = [d.get("val_accuracy_at_best", d.get("val_accuracy")) for _, d in lst]
        # the ORB flags refer to the grouped split's test set, so the check only applies there
        s20 = [sens(d, f20) if split == "group" else None for _, d in lst]
        s15 = [sens(d, f15) if split == "group" else None for _, d in lst]
        rows.append({
            "split": split, "model": arch, "runs": [n for n, _ in lst], "n_seeds": len(lst),
            "val_accuracy_mean": st.mean(va),
            "test_accuracy_mean": st.mean(acc), "test_accuracy_std": st.stdev(acc) if len(acc) > 1 else None,
            "test_macro_f1_mean": st.mean(f1), "test_macro_f1_std": st.stdev(f1) if len(f1) > 1 else None,
            "test_accuracy_95ci_first_run": lst[0][1]["test"]["accuracy_95ci"],
            "test_accuracy_per_run": acc,
            "test_accuracy_without_orb_ge_20": (st.mean([x["accuracy"] for x in s20]) if all(s20) else None),
            "test_accuracy_without_orb_ge_15": (st.mean([x["accuracy"] for x in s15]) if all(s15) else None),
            "n_test_without_orb_ge_20": (s20[0]["n"] if s20[0] else None),
            "n_test_without_orb_ge_15": (s15[0]["n"] if s15[0] else None),
        })
    deep = [r for r in rows if r["split"] == "group" and r["model"] not in ("svm", "random_forest")]
    final = max(deep, key=lambda r: r["val_accuracy_mean"]) if deep else None
    out = {"selection_rule": "final model = highest mean validation accuracy on the leaf-grouped split",
           "final_model": final["model"] if final else None, "rows": rows}
    with open(os.path.join(R, "summary.json"), "w") as f:
        json.dump(out, f, indent=2)

    pct = lambda v: "n/a" if v is None else f"{100 * v:.1f}"
    lines = ["| Split | Model | Seeds | Val acc % (mean) | Test acc % (mean ± SD) | Test macro-F1 % (mean ± SD) | Test acc % without ORB≥20 | Test acc % without ORB≥15 |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        sd = lambda v: "" if v is None else f" ± {100 * v:.1f}"
        lines.append(f"| {r['split']} | {r['model']} | {r['n_seeds']} | {pct(r['val_accuracy_mean'])} | "
                     f"{pct(r['test_accuracy_mean'])}{sd(r['test_accuracy_std'])} | {pct(r['test_macro_f1_mean'])}{sd(r['test_macro_f1_std'])} | "
                     f"{pct(r['test_accuracy_without_orb_ge_20'])} | {pct(r['test_accuracy_without_orb_ge_15'])} |")
    lines.append("")
    lines.append(f"Final model (chosen on validation only): **{out['final_model']}**")
    with open(os.path.join(R, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
