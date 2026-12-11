# Cotton Leaf Disease Classification (SAR-CLD-2024)

Seven-class cotton leaf disease classification with a **leakage-controlled evaluation**: classical baselines (SVM, Random Forest), a CNN trained from scratch, and transfer learning (EfficientNet-B0, ConvNeXt-Tiny).

Author: **Muhammad Ammar Ali**. This is a December 2026 rebuild of an October 2023 semester project whose original data, code and model were not kept. It was built with substantial AI assistance (see [Use of AI tools](#use-of-ai-tools)).

## Summary

The public SAR-CLD-2024 dataset has 2,137 smartphone photos of cotton leaves in seven classes. An audit showed that **most leaves were photographed several times** (re-shot, shifted, zoomed or cropped). A random split therefore puts photos of the same leaf in both training and test sets. This project groups photos of the same leaf (702 groups) and splits by group, so the test set contains only leaves the models have never seen.

On that test set (310 photos), the final model, **ConvNeXt-Tiny (transfer)**, chosen on validation accuracy alone, reaches **93.5 ± 2.5% accuracy** and **93.9 ± 2.4% macro-F1** (mean ± SD over 3 seeds).

## Results

Leaf-grouped split, test set of 310 images. Numbers come from `results/summary.json`, rounded to 1 decimal place.

| Model | Input | Seeds | Val. acc. (mean) | Test acc. (mean ± SD) | Test macro-F1 (mean ± SD) | 95% CI, image bootstrap (seed 42) | 95% CI, group bootstrap (seed 42) |
|---|---|---|---|---|---|---|---|
| SVM (RBF) | 1,888 features | 1 | 60.7% | 61.0% | 53.3% | 55.2–65.8% | 50.2–71.6% |
| Random Forest | 1,888 features | 1 | 73.2% | 65.5% | 64.2% | 60.0–70.3% | 55.8–76.6% |
| CNN from scratch | 128 px | 1 | 71.3% | 70.0% | 67.0% | 64.2–74.8% | 58.2–80.3% |
| EfficientNet-B0 (transfer) | 224 px | 3 | 91.4% | 87.8 ± 2.1% | 86.4 ± 2.7% | 81.6–89.4% | 74.2–95.1% |
| ConvNeXt-Tiny (transfer) | 224 px | 3 | 92.7% | 93.5 ± 2.5% | 93.9 ± 2.4% | 92.9–97.4% | 91.6–98.3% |

Naive image-level split versus leaf-grouped split (same models, seed 42). The naive split overstates accuracy:

| Model | Naive image-level split | Leaf-grouped split | Difference (points) |
|---|---|---|---|
| SVM (RBF) | 71.8% | 61.0% | +10.8 |
| Random Forest | 84.6% | 65.5% | +19.2 |
| EfficientNet-B0 (transfer) | 98.4% | 85.5% | +12.9 |

The overlap audit (`results/leakage_check.json`) found no byte-identical or pHash-near test/train pairs. 4 test images (1.3%) still have ≥ 20 ORB keypoint matches to a training image. Removing them changes the results only slightly:

| Model | All test images (n = 310) | Without ORB ≥ 20 (n = 306) | Without ORB ≥ 15 (n = 275) |
|---|---|---|---|
| SVM (RBF) | 61.0% | 61.1% | 58.9% |
| Random Forest | 65.5% | 65.4% | 64.4% |
| CNN from scratch | 70.0% | 69.6% | 69.1% |
| EfficientNet-B0 (transfer) | 87.8% | 87.7% | 87.3% |
| ConvNeXt-Tiny (transfer) | 93.5% | 93.5% | 93.6% |

![Model comparison](figures/model_comparison.png)
![Confusion matrix](figures/confusion_convnext_tiny_seed42.png)

**About the demo model:** `src/predict.py` uses one trained checkpoint (seed 42). Its test accuracy is 95.2%, the best of the three seeds. The accuracy to expect on new leaves is closer to the 3-seed mean (93.5%).

**Order of experiments:** ConvNeXt-Tiny and its settings were planned before any deep-model test result existed. It was trained after the EfficientNet-B0 and baseline test results had been printed, and it was chosen on validation accuracy only. See the "Evaluation and model selection" section of the reports.

### Compared with the old CV line

The CV said: *"CNN-based ... 89% accuracy across 5+ crop disease categories"* (Oct 2023). That number cannot be checked, because the original data and code are lost, and the original work used a different dataset. Suggested honest CV line:

> Cotton leaf disease classification (7 classes, public SAR-CLD-2024 data, rebuilt Dec 2026): ConvNeXt-Tiny (transfer) reached 93.5 ± 2.5% test accuracy on unseen leaves, using a leakage-controlled split that groups repeat photos of the same leaf; showed that a random split overstates accuracy.

## How to run

The trained weights are not included in the repository (they are large). Running the pipeline recreates them. Everything runs on CPU: about 3 hours on the 4-core machine used here, and roughly 3 to 6 hours on a typical laptop.

### Windows (step by step)

1. Install the free **"Python Install Manager"** from the Microsoft Store (search "Python Install Manager") or from https://www.python.org/downloads/ . If it asks whether to add Python to PATH, answer **yes**. If you already have Python 3.11 or newer, skip this.
2. Make a folder such as `C:\AdlNexa`, right-click the zip, choose **Extract All**, and extract it there. Avoid Documents or Desktop if they sync to OneDrive.
3. Open the extracted folder (the one that contains `run_all.bat`) and double-click **`run_all.bat`**. If Windows shows a blue "Windows protected your PC" box, click **More info**, then **Run anyway**.
   - Time: on a typical 4- to 8-core laptop without a GPU, expect roughly **3 to 6 hours** in total. It took about 3 hours of compute on the 4-core machine used here. The ConvNeXt-Tiny runs take the longest. You can leave it running and come back; if it stops, run it again and it continues where it left off.
4. The script creates a virtual environment, installs the packages, downloads the data (and checks its hash), trains every model, and writes `results/`, `figures/` and the test report.
5. To classify one photo after training:
   ```
   .venv\Scripts\activate
   python src\predict.py --image my_leaf.jpg --arch convnext_tiny --weights models\convnext_tiny_seed42.pt
   ```

### Any OS (Linux / macOS)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./run_all.sh
python3 src/predict.py --image my_leaf.jpg --arch convnext_tiny --weights models/convnext_tiny_seed42.pt
```

`run_queue.sh` skips any run whose results file already exists, so an interrupted run can be resumed.

## Method in brief

1. **Clean:** 10 byte-identical files that carried two different labels and 2 near-duplicates with conflicting labels were removed, leaving 2,125 images.
2. **Group repeat photos of the same leaf:** pHash distance ≤ 12, or ImageNet-embedding cosine ≥ 0.95, or ≥ 20 ORB + RANSAC keypoint matches. This gives 702 groups (largest: 78).
3. **Split by group:** StratifiedGroupKFold (20 folds, seed 42) into train/val/test = 1487/328/310.
4. **Models:** SVM and Random Forest on 1,888 hand-crafted features (HSV histograms, LBP, HOG); a 5-block CNN from scratch (128 px); EfficientNet-B0 and ConvNeXt-Tiny fine-tuned from ImageNet weights (224 px), with AdamW, a one-cycle schedule, label smoothing and augmentation.
5. **Selection and testing:** hyperparameters, best epoch, test-time flip and final architecture are all chosen on **validation** data. The test set is used once.

This follows the same protocol as the companion rice leaf disease study.

## Project structure

```
src/download_data.py   download + SHA-256 check
src/prepare_data.py    cleaning, same-leaf grouping, splits
src/embed.py           ImageNet embeddings (grouping only)
src/same_leaf.py       ORB + RANSAC same-leaf matching
src/leakage_check.py   train/test overlap audit
src/baselines.py       SVM, Random Forest
src/train.py           CNN from scratch, EfficientNet-B0, ConvNeXt-Tiny
src/compare.py         summary tables
src/make_figures.py    figures
src/predict.py         classify one photo
tests/                 automatic checks (pytest)
data/splits.csv        the exact split used (authoritative)
results/               every metric, per-image test predictions, run logs, environment
figures/               figures used in the reports
docs/                  project report (PDF)
docs_src/              scripts that build the reports and this README from results/
```

## Dataset and licence

- **SAR-CLD-2024**: P. Bishshash et al., *Data in Brief* 57 (2024) 110913, doi:10.1016/j.dib.2024.110913. Data: Mendeley Data V2, doi:10.17632/b3jy2p6k8w.2. Licence: **CC BY 4.0**, so reuse (including commercial) is allowed with attribution.
- The copy used is the raw configuration of the Hugging Face mirror `Project-AgML/cotton_leaf_disease_classification_bangladesh_2` (800 × 800 px files). The augmented configuration is deliberately not used.
- Classes: Bacterial Blight, Curl Virus, Healthy Leaf, Herbicide Growth Damage, Leaf Hopper Jassids, Leaf Redding, Leaf Variegation.

## How to cite

```
M. A. Ali, "Cotton leaf disease classification with leakage-controlled evaluation on SAR-CLD-2024," GitHub repository, Dec. 2026.
```
Please also cite the dataset article (Bishshash et al., 2024).

## Use of AI tools

This rebuild was done with substantial help from an AI assistant (Claude, by Anthropic). The AI chose the dataset, wrote all the code, designed the same-leaf audit, ran every experiment, and drafted this README and the reports. Every number is read from saved results files. Muhammad Ammar Ali set the goal and the rules (real results only, no test-set tuning, honest reporting). **As of 11 December 2026 he has not yet re-run the code or checked the results himself;** this line will be updated when he has. This is portfolio and research-preparation work. It must not be submitted to a university or examiner as unaided own work.

## Limitations

The data come from one field and one phone, and the test set is small (11 to 87 images per class). The same-leaf grouping is automatic and may be imperfect. The models are research prototypes, not agronomic tools.

## Documents and earlier version

The full project report is in [`docs/Cotton_Project_Report.pdf`](docs/Cotton_Project_Report.pdf). The repository's first version (a 2024 README describing the original project) is kept unchanged at the git tag [`v1-original`](../../tree/v1-original).

## Licence

Code: MIT. Dataset: CC BY 4.0 (by the dataset authors).
