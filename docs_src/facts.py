"""Load every number used in the documents from the saved results files (no hand-typed numbers)."""
import json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J = lambda *p: json.load(open(os.path.join(ROOT, *p)))

CLASSES = ["Bacterial Blight", "Curl Virus", "Healthy Leaf", "Herbicide Growth Damage",
           "Leaf Hopper Jassids", "Leaf Redding", "Leaf Variegation"]
NICE = {"svm": "SVM (RBF)", "random_forest": "Random Forest", "scratch_cnn": "CNN from scratch",
        "efficientnet_b0": "EfficientNet-B0 (transfer)", "convnext_tiny": "ConvNeXt-Tiny (transfer)"}
ORDER = ["svm", "random_forest", "scratch_cnn", "efficientnet_b0", "convnext_tiny"]


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def pnum(x, d=1):
    return f"{100 * x:.{d}f}"


class Facts:
    def __init__(self):
        self.D = J("data", "data_summary.json")
        self.L = J("results", "leakage_check.json")
        self.S = J("results", "summary.json")
        self.E = J("results", "environment.json")
        self.GB = J("results", "group_bootstrap.json")
        self.rows = {(r["split"], r["model"]): r for r in self.S["rows"]}
        self.final = self.S["final_model"]
        self.runs = {}
        for r in self.S["rows"]:
            for name in r["runs"]:
                self.runs[name] = J("results", name + ".json")

    def row(self, model, split="group"):
        return self.rows[(split, model)]

    def acc(self, model, split="group"):
        r = self.row(model, split)
        s = pct(r["test_accuracy_mean"])
        if r["test_accuracy_std"] is not None:
            s = f"{pnum(r['test_accuracy_mean'])} ± {pnum(r['test_accuracy_std'])}%"
        return s

    def f1(self, model, split="group"):
        r = self.row(model, split)
        s = pct(r["test_macro_f1_mean"])
        if r["test_macro_f1_std"] is not None:
            s = f"{pnum(r['test_macro_f1_mean'])} ± {pnum(r['test_macro_f1_std'])}%"
        return s

    def main_table(self):
        rows = [["Model", "Input", "Seeds", "Val. acc. (mean)", "Test acc. (mean ± SD)", "Test macro-F1 (mean ± SD)",
                 "95% CI, image bootstrap (seed 42)", "95% CI, group bootstrap (seed 42)"]]
        inputs = {"svm": "1,888 features", "random_forest": "1,888 features", "scratch_cnn": "128 px",
                  "efficientnet_b0": "224 px", "convnext_tiny": "224 px"}
        for m in ORDER:
            if ("group", m) not in self.rows:
                continue
            r = self.row(m)
            r42 = [n for n in r["runs"] if n.endswith("seed42")] or r["runs"][:1]
            ci = self.runs[r42[0]]["test"]["accuracy_95ci"]
            gci = self.GB["runs"][r42[0]]["group_ci95"]
            rows.append([NICE[m], inputs[m], r["n_seeds"], pct(r["val_accuracy_mean"]), self.acc(m), self.f1(m),
                         f"{pnum(ci[0])}–{pnum(ci[1])}%", f"{pnum(gci[0])}–{pnum(gci[1])}%"])
        return rows

    def per_class(self, run):
        pc = self.runs[run]["test"]["per_class"]
        rows = [["Class", "Test images", "Precision", "Recall", "F1"]]
        for c in CLASSES:
            v = pc[c]
            rows.append([c, v["support"], pct(v["precision"]), pct(v["recall"]), pct(v["f1"])])
        return rows

    def split_table(self):
        sc = self.D["split_counts"]
        rows = [["Class", "Train", "Validation", "Test", "Total"]]
        for c in CLASSES:
            t = [sc[s][c] for s in ("train", "val", "test")]
            rows.append([c] + t + [sum(t)])
        tot = [self.D["split_totals"][s] for s in ("train", "val", "test")]
        rows.append(["Total"] + tot + [sum(tot)])
        return rows

    def naive_vs_group(self):
        rows = [["Model", "Naive image-level split", "Leaf-grouped split", "Difference (points)"]]
        for m in ["svm", "random_forest", "efficientnet_b0"]:
            if ("naive", m) in self.rows and ("group", m) in self.rows:
                n = self.rows[("naive", m)]; g = self.rows[("group", m)]
                gacc = [x for x in g["test_accuracy_per_run"]]
                r42 = [n for n in g["runs"] if n.endswith("seed42")] or g["runs"][:1]
                g42 = self.runs[r42[0]]["test"]["accuracy"]  # seed-42 run (same seed as the naive run)
                rows.append([NICE[m], pct(n["test_accuracy_mean"]), pct(g42),
                             f"{100 * (n['test_accuracy_mean'] - g42):+.1f}"])
        return rows

    def sensitivity(self):
        r20 = self.L["test"]["orb_inliers_ge_20"]; r15 = self.L["test"]["orb_inliers_ge_15"]
        rows = [["Model", "All test images (n = %d)" % self.D["split_totals"]["test"],
                 f"Without ORB ≥ 20 (n = {self.D['split_totals']['test'] - r20})",
                 f"Without ORB ≥ 15 (n = {self.D['split_totals']['test'] - r15})"]]
        for m in ORDER:
            if ("group", m) not in self.rows:
                continue
            r = self.row(m)
            rows.append([NICE[m], pct(r["test_accuracy_mean"]), pct(r["test_accuracy_without_orb_ge_20"]),
                         pct(r["test_accuracy_without_orb_ge_15"])])
        return rows

    def per_run_table(self):
        rows = [["Run", "Split", "Best epoch (val)", "Val. acc.", "TTA on test", "Test acc.", "Test macro-F1", "Train time (min)"]]
        for name, d in sorted(self.runs.items()):
            rows.append([name, "naive" if "naive" in name else "grouped", d.get("best_epoch_by_val", "–"),
                         pct(d.get("val_accuracy_at_best", d.get("val_accuracy"))),
                         {True: "yes", False: "no"}.get(d.get("tta_used_on_test"), "–"),
                         pct(d["test"]["accuracy"]), pct(d["test"]["macro_f1"]), d.get("train_minutes", "–")])
        return rows
