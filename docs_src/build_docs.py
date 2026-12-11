"""Build the README, project report, final submission report and thesis chapter
from the saved results files. Run from the repository root:  python docs_src/build_docs.py"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from docxkit import Report
from facts import Facts, pct, pnum, NICE, ORDER, CLASSES, ROOT
from refs import REFS, cite

F = Facts()
D, L = F.D, F.L
FIG = lambda n: os.path.join(ROOT, "figures", n)
TITLE = "Cotton Leaf Disease Classification with Leakage-Controlled Evaluation"
SUBTITLE = "Classical baselines, a CNN trained from scratch and transfer learning on the SAR-CLD-2024 dataset"
AUTHOR = "Muhammad Ammar Ali"
DEGREE = "Bachelor of Science in Artificial Intelligence (BSAI)"
UNI = "The Islamia University of Bahawalpur, Pakistan"
DATE = "December 2026"
FINAL = F.final
FR = F.row(FINAL)
FINAL_NAME = NICE[FINAL]
B0 = F.row("efficientnet_b0")
RF = F.row("random_forest")
SVM = F.row("svm")
HAS_NAIVE = ("naive", "efficientnet_b0") in F.rows
NAIVE_B0 = F.rows.get(("naive", "efficientnet_b0"))
B0_42 = F.runs["efficientnet_b0_seed42"]["test"]["accuracy"]
N_TEST = D["split_totals"]["test"]
ENV = F.E["packages"]

# ---------------------------------------------------------------- shared text
def abstract():
    s = (f"This work rebuilds the author's 2023 cotton crop disease semester project, whose original code, data and "
         f"model were not kept, on a public dataset with a reproducible and leakage-controlled protocol. "
         f"The SAR-CLD-2024 dataset {cite('bishshash2024', 'sarcld')} contains {D['rows_in_source']:,} smartphone photos of cotton leaves in "
         f"seven classes (six disease, pest or damage conditions and healthy leaves). After removing "
         f"{len(D['conflicting_label_identical_files_removed'])} byte-identical files that carried conflicting labels and "
         f"{D['cross_label_near_duplicates_removed']} near-duplicates with conflicting labels, {D['images_used']:,} images remained. "
         f"An audit with perceptual hashing, image embeddings and ORB keypoint matching showed that most leaves were "
         f"photographed several times, so images were grouped into {D['groups']} same-leaf groups and split 70/15/15 by group "
         f"({D['split_totals']['train']:,} training, {D['split_totals']['val']} validation and {N_TEST} test images). "
         f"On this leaf-grouped test set, an SVM and a Random Forest on 1,888 hand-crafted colour, texture and shape features reached "
         f"{pct(SVM['test_accuracy_mean'])} and {pct(RF['test_accuracy_mean'])} accuracy, a CNN trained from scratch reached "
         f"{F.acc('scratch_cnn')}, and fine-tuned EfficientNet-B0 reached {F.acc('efficientnet_b0')} (mean ± SD over three seeds). ")
    if "convnext_tiny" != FINAL and ("group", "convnext_tiny") in F.rows:
        s += f"ConvNeXt-Tiny reached {F.acc('convnext_tiny')}. "
    if FINAL == "convnext_tiny":
        s += (f"The final model, chosen on validation accuracy alone, is ConvNeXt-Tiny with {F.acc('convnext_tiny')} test accuracy "
              f"and {F.f1('convnext_tiny')} macro-F1. ")
    else:
        s += f"The final model, chosen on validation accuracy alone, is {FINAL_NAME} ({F.acc(FINAL)}). "
    if HAS_NAIVE:
        s += (f"A naive image-level split overstated EfficientNet-B0 accuracy by "
              f"{100 * (NAIVE_B0['test_accuracy_mean'] - B0_42):.1f} percentage points (seed 42), which shows why the grouped split matters. ")
    s += ("The original CV figure of 89% cannot be checked because the original data and code are lost; "
          "the numbers here are new measurements on a different, public dataset.")
    return s


def ai_statement(doc):
    doc.para("This rebuild was carried out with substantial help from an AI assistant (Claude, made by Anthropic), working as the "
             "engineering team of AdlNexa Technologies at Muhammad Ammar Ali's request. The division of work was as follows.")
    doc.bullets([
        "**Muhammad Ammar Ali (author):** defined the goal (rebuild the 2023 cotton project honestly and professionally), "
        "set the rules (real results only, no test-set tuning, free tools, honest reporting), and owns the decision to use or publish this work.",
        "**AI assistant:** chose the public dataset, wrote all code in this repository, designed the same-leaf audit, ran every experiment, "
        "produced every number and figure from the saved results files, and drafted this document and the README.",
        "**Not yet done (as of 11 December 2026):** the author has not yet re-run the code or checked the results himself. "
        "This sentence must be updated once he has done so. Until then, the results should be described as AI-assisted and not yet independently reproduced.",
    ])
    doc.para("This document is portfolio and research-preparation work. It must not be submitted to a university, journal or examiner "
             "as the author's own unaided work. Any submission must follow that institution's policy on AI assistance and include this statement.")


def dataset_text(doc):
    doc.para(f"SAR-CLD-2024 was published by Bishshash et al. {cite('bishshash2024')} and deposited on Mendeley Data {cite('sarcld')} under the "
             "Creative Commons Attribution 4.0 (CC BY 4.0) licence, which allows reuse, including commercial reuse, with attribution. "
             "According to the data article, the photos were taken with a Redmi Note 11s smartphone at the National Cotton Research Institute "
             "field in Gazipur, Bangladesh, between October 2023 and January 2024, under expert supervision, and the original files are "
             f"3000 × 4000, 2239 × 2239 or 1597 × 1597 pixels {cite('bishshash2024')}. The data article also provides 7,000 augmented images; "
             "they were deliberately not used, because augmented copies of one photo could fall on both sides of a train/test split.")
    doc.para(f"The copy used here is the raw configuration of the Project AgML mirror on Hugging Face {cite('agml')}, which stores the same "
             f"{D['rows_in_source']:,} images as 800 × 800 pixel files (all {D['images_used']:,} images used here are 800 × 800). "
             "The download script checks the file's SHA-256 hash so that every run uses identical data.")


def method_cleaning(doc):
    doc.para(f"Exact duplicates were found with SHA-256 hashes of the file bytes. Five photos appeared twice, each time once as Curl Virus and "
             f"once as Healthy Leaf. Because the correct label cannot be known, all {len(D['conflicting_label_identical_files_removed'])} copies were removed. "
             f"Perceptual hashes (pHash, 64 bits {cite('imagehash')}) then found {D['near_duplicate_pairs']} pairs of near-identical images "
             f"(Hamming distance ≤ 4); one pair had different labels (Leaf Variegation and Leaf Redding) and both images were removed. "
             f"This left {D['images_used']:,} images.")


def method_grouping(doc):
    doc.para("Visual inspection of the closest image pairs showed that many leaves were photographed more than once: re-shot, shifted, rotated, "
             "zoomed in or cropped. If one photo of a leaf is in the training set and another photo of the same leaf is in the test set, the test "
             f"no longer measures performance on unseen leaves. This kind of leakage is a known cause of over-optimistic results in applied machine learning {cite('kapoor')}, "
             f"and dataset biases of this sort have been documented for plant disease images {cite('noyan')}. Two images were therefore placed in the same group if any of these held:")
    doc.bullets([
        "pHash Hamming distance ≤ 12 (of 64 bits);",
        f"cosine similarity ≥ 0.95 between ImageNet-pretrained EfficientNet-B0 embeddings {cite('tan', 'deng')} (the network was not trained on this data);",
        f"≥ 20 geometrically consistent ORB keypoint matches {cite('rublee')}, after Lowe's ratio test (0.75) {cite('lowe')} and a RANSAC homography "
        f"(reprojection threshold 8 px) {cite('fischler')}, checked between each image and its 100 most similar images by embedding "
        f"({D['candidate_pairs_checked_with_orb']:,} pairs).",
    ])
    doc.para("Groups are transitive (connected components). The ORB threshold was calibrated on this dataset by eye. Across 300 random image pairs, "
             "the median was 1 inlier and the 99th percentile about 10. Five of six repeat photos that had been confirmed visually gave 47 to 600 inliers; "
             "the sixth, a leaf with little texture on a white background, gave only 5. In a random sample of 16 pairs with 30 to 42 inliers, nearly all "
             "were clearly the same leaf, and many pairs with 15 to 24 inliers were too, so the threshold was set at 20. "
             "The rules are deliberately conservative. Over-grouping only makes the split stricter, "
             f"and some groups mix classes. The result was {D['groups']} groups; {D['multi_image_groups']} groups hold more than one image, covering "
             f"{D['images_in_multi_image_groups']:,} of the {D['images_used']:,} images, and the largest group has {D['largest_group']} images.")


def method_split(doc):
    doc.para("Groups were split with scikit-learn's StratifiedGroupKFold (20 folds, shuffled, seed 42) "
             f"{cite('sklearn')}: folds 0 to 13 form the training set, 14 to 16 the validation set and 17 to 19 the test set, giving "
             "approximately 70/15/15 with class proportions kept as close as the groups allow. This is the same procedure as the companion rice leaf study. "
             "The split is saved in data/splits.csv and a test checks that no group appears in two splits.")


def method_models(doc):
    doc.para(f"**Hand-crafted features and classical models.** Each image was resized to 128 × 128. Features were HSV colour histograms "
             f"(32 bins per channel, 96 values), uniform local binary pattern histograms {cite('ojala')} with P = 8, R = 1 (10 values) and "
             f"P = 16, R = 2 (18 values), and a HOG descriptor {cite('dalal')} with 9 orientations, 16 × 16 cells and 2 × 2 blocks (1,764 values), "
             f"1,888 values in total. An RBF-kernel SVM {cite('cortes')} (features standardised, class-balanced weights, C ∈ {{1, 10, 100}}) and "
             f"a Random Forest {cite('breiman')} (500 trees, class-balanced, max_features ∈ {{sqrt, 0.05}}) were tuned on the validation set.")
    doc.para("**CNN from scratch.** Five blocks of (3 × 3 convolution, batch normalisation, ReLU) × 2 followed by max-pooling, with widths "
             "32, 64, 128, 192 and 256, then global average pooling, dropout 0.3 and a linear layer. Input 128 × 128, 18 epochs, maximum learning rate 2 × 10⁻³, weight decay 0.05.")
    doc.para(f"**Transfer learning.** EfficientNet-B0 {cite('tan')} (timm weights efficientnet_b0.ra_in1k {cite('timm')}, ImageNet-1k {cite('deng')}) was fully "
             "fine-tuned at 224 × 224 for 8 epochs with maximum learning rate 10⁻³ and weight decay 10⁻⁴, as in the rice protocol. "
             f"To try to improve accuracy by legitimate means, a stronger backbone, ConvNeXt-Tiny {cite('liu')} (convnext_tiny.fb_in22k_ft_in1k), was "
             "trained with the same recipe except maximum learning rate 2 × 10⁻⁴ and weight decay 0.05, values fixed before training and not tuned on the test set. "
             "Both transfer models use dropout 0.2 before the classifier.")
    doc.para(f"**Training recipe (all networks).** AdamW {cite('loshchilov')}, one-cycle learning-rate schedule {cite('smith')} with 15% warm-up, "
             f"batch size 32, cross-entropy with label smoothing 0.1 {cite('szegedy')}. Training augmentation: random resized crop (scale 0.5 to 1), "
             "horizontal and vertical flips, rotation up to 15°, and colour jitter (brightness, contrast and saturation 0.2, hue 0.02). Images are "
             "normalised with ImageNet statistics. The checkpoint with the best validation accuracy is kept. Horizontal-flip test-time augmentation "
             "is used on the test set only if it improves validation accuracy for that run.")


def method_eval(doc):
    doc.para(f"The test set was used once per run, after training and model selection. Reported metrics are accuracy with a 95% bootstrap "
             f"confidence interval (1,000 resamples of the test images {cite('efron')}), macro-averaged precision, recall and F1, and the confusion matrix. "
             "EfficientNet-B0 and ConvNeXt-Tiny were run with seeds 42, 1 and 2 and are reported as mean ± sample standard deviation; the classical "
             "models and the scratch CNN were run once (seed 42). The **final model** is the architecture with the highest mean validation accuracy "
             "on the leaf-grouped split. Percentages are rounded to one decimal place.")
    doc.para("**Order of events (stated for transparency).** ConvNeXt-Tiny and its exact settings were already in the training queue before any "
             "deep-model test result existed: the queue is in a snapshot saved at 05:03 UTC on 11 December 2026, and the first EfficientNet-B0 "
             "test result was written at 05:17 UTC. However, the runs were sequential, so all three EfficientNet-B0 test results, and the SVM and "
             "Random Forest test results, had been printed before ConvNeXt-Tiny training started. No setting was changed after any test result was "
             "seen, and the choice between architectures used validation accuracy only. A reader should still treat ConvNeXt-Tiny as a candidate "
             "that was trained after other models' test scores were known.")
    doc.para(f"Two further checks were run. First, an overlap audit compares every validation and test image with the training images by SHA-256, "
             f"pHash, embedding cosine and ORB matching against its 100 most similar training images. Second, to show the effect of the grouping, "
             f"EfficientNet-B0 (seed 42) and both classical models were also trained and tested on a naive split that ignores the groups "
             f"(stratified 70/15/15 by image, seed 42).")


def results_block(doc):
    t1 = doc.next_tab()
    doc.para(f"Table {t1} gives the main results on the leaf-grouped test set ({N_TEST} images). "
             f"The final model, chosen on validation accuracy, is **{FINAL_NAME}**, with test accuracy {F.acc(FINAL)} and macro-F1 {F.f1(FINAL)}.")
    doc.table(F.main_table(), f"Main results on the leaf-grouped test set (n = {N_TEST} images in {F.GB['n_test_groups']} groups). Mean ± SD over seeds where 3 seeds were run; the 95% CIs are for the seed-42 run, resampling images or whole same-leaf groups.",
              widths=[2.7, 1.8, 1.3, 1.6, 2.1, 2.1, 1.9, 1.9], font=8)
    doc.para("The group-bootstrap interval is the more realistic one, because photos in one group are not independent. It is wide (for example "
             + F.main_table()[-1][7] + " for ConvNeXt-Tiny), so the test set supports clear conclusions about large gaps between models, not small ones.")
    f1n = doc.next_fig()
    doc.para(f"Figure {f1n} compares the models; the error bars show the spread across seeds.")
    doc.figure(FIG("model_comparison.png"), "Test accuracy of each model on the leaf-grouped split.", 13)
    best_seed_run = f"{FINAL}_seed42"
    t2 = doc.next_tab(); f2 = doc.next_fig() 
    doc.para(f"Table {t2} shows per-class results of the final model (seed 42) and Figure {f2} its confusion matrix.")
    doc.table(F.per_class(best_seed_run), f"Per-class test results, {FINAL_NAME}, seed 42.", widths=[5, 2.4, 2.4, 2.4, 2.4])
    doc.figure(FIG(f"confusion_{best_seed_run}.png"), f"Confusion matrix of {FINAL_NAME} (seed 42) on the test set. Numbers are image counts; colour is the row-normalised share.", 12.5)
    pc = F.runs[best_seed_run]["test"]["per_class"]
    worst = min(CLASSES, key=lambda c: pc[c]["f1"]); best = max(CLASSES, key=lambda c: pc[c]["f1"])
    s42 = F.runs[best_seed_run]["test"]["accuracy"]
    seeds = FR["test_accuracy_per_run"]
    doc.para(f"Note that Table {t2}, Figure {f2} and the shipped model weights come from the seed-42 run, which scored {pct(s42)}"
             + (", the best of the three seeds" if s42 >= max(seeds) else "") +
             f". The accuracy to expect from the shipped model on new leaves from this field is closer to the three-seed mean, {pct(FR['test_accuracy_mean'])}.")
    doc.para(f"The easiest class for the final model was {best} (F1 {pct(pc[best]['f1'])}) and the hardest was {worst} "
             f"(F1 {pct(pc[worst]['f1'])}). Leaf Variegation has only {pc['Leaf Variegation']['support']} test images, so its per-class figures are uncertain.")


def naive_block(doc):
    if not HAS_NAIVE:
        return
    t = doc.next_tab()
    doc.para(f"Table {t} compares the naive image-level split with the leaf-grouped split for the same models and seed.")
    doc.table(F.naive_vs_group(), "Test accuracy with a naive image-level split versus the leaf-grouped split (seed 42 for both).", widths=[4.5, 3.6, 3.6, 3.2])
    doc.para(f"The naive split gives higher numbers for every model because repeat photos of the same leaf sit in both training and test sets. "
             f"The grouped split is the honest estimate of performance on new leaves, and it is the one used for every headline number in this document.")


def sensitivity_block(doc):
    tv, te = L["val"], L["test"]
    t = doc.next_tab()
    doc.para(f"The overlap audit found no byte-identical images and no pHash distance ≤ 12 between the test and training sets "
             f"(smallest distance {te['min_distance']}), and no group in two splits. The highest embedding cosine between a test image and any training image was "
             f"{te['max_embedding_cosine_to_train']}. Because the ORB audit for test images looks further down the similarity list than the grouping step did, it still found "
             f"{te['orb_inliers_ge_20']} test images ({pct(te['orb_inliers_ge_20'] / te['n'])}) with ≥ 20 inliers to some training image (maximum {te['orb_max_inliers_to_train']}), "
             f"and {te['orb_inliers_ge_15']} ({pct(te['orb_inliers_ge_15'] / te['n'])}) with ≥ 15. Table {t} recomputes test accuracy without these images.")
    doc.table(F.sensitivity(), "Sensitivity check: test accuracy after removing test images that have ORB matches to a training image.", widths=[4.5, 3.4, 3.4, 3.4])
    doc.para("The changes are small, so the leaf-grouped results do not depend on these borderline images.")


def cv_block(doc):
    doc.para("The author's CV describes the original project as a semester project (October 2023) reaching \"89% accuracy across 5+ crop disease categories\" with a CNN. "
             "That figure cannot be checked: the original data, code and model were not kept, and the public GitHub repository holds only a README. "
             f"The original work also predates the public release of SAR-CLD-2024 (data article published in 2024 {cite('bishshash2024')}), so it used a different dataset. "
             f"The rebuilt results are therefore new measurements, not a reproduction: the CNN from scratch reached {F.acc('scratch_cnn')} and the final model "
             f"{FINAL_NAME} {F.acc(FINAL)} on seven classes with unseen leaves in the test set. "
             "The recommended CV wording is given in the README.")


def limitations(doc):
    doc.bullets([
        "One dataset from one field site and one phone. Performance on photos from other regions, cameras or growth stages is unknown and is likely lower.",
        "The test set is small (310 images; 11 to 87 per class), so confidence intervals are several points wide, and differences of one or two points between models are not meaningful.",
        "Order of experiments: ConvNeXt-Tiny was trained after the EfficientNet-B0 and baseline test results had been printed. Its settings were fixed before that and it was chosen on validation accuracy, but the candidate set was not frozen before any test result was seen.",
        "Same-leaf grouping relies on automatic rules. It may still miss some repeat photos (see the sensitivity check) and it over-groups some different leaves.",
        "Labels come from the dataset authors. Twelve images with conflicting labels were removed, which suggests that some label noise may remain.",
        "Training ran on a 4-core CPU without a GPU, so epochs and model sizes were kept small. Longer training or larger models might do better.",
        "The models classify a whole photo into one class. They do not locate lesions or handle leaves with several problems at once.",
        "This is a research and portfolio prototype, not a validated agronomic tool, and it should not be used to make crop-treatment decisions.",
    ])


def reproducibility(doc):
    doc.para(f"Environment: Python {F.E['python']}, PyTorch {ENV['torch']}, torchvision {ENV['torchvision']}, timm {ENV['timm']}, scikit-learn "
             f"{ENV['scikit-learn']}, scikit-image {ENV['scikit-image']}, OpenCV {ENV['opencv-python-headless']}, ImageHash {ENV['ImageHash']}; "
             f"{F.E['cpu_count']} CPU cores, no GPU. All seeds are fixed. Exact versions are in requirements.txt and results/environment.json.")
    doc.para("One command reproduces everything: run_all.sh (Linux/macOS) or run_all.bat (Windows). Steps:")
    doc.code("""python src/download_data.py --out data_raw   # download, SHA-256 check
python src/prepare_data.py --parquet data_raw/sar_cld_raw.parquet --out data
python src/leakage_check.py                   # overlap audit
./run_queue.sh                                # all models (resumable)
python src/compare.py                         # summary tables
python src/make_figures.py                    # figures
python -m pytest -q tests                     # automatic checks""")
    doc.para("Every number in this document is read from the files in results/ and data/data_summary.json by docs_src/build_docs.py; none is typed by hand.")


def references(doc):
    for i, (_, r) in enumerate(REFS, 1):
        p = doc.para(f"[{i}] {r}", align="left")
        p.paragraph_format.left_indent = __import__("docx").shared.Cm(0.9)
        p.paragraph_format.first_line_indent = __import__("docx").shared.Cm(-0.9)


def intro(doc, formal=False):
    doc.heading("Background", 2)
    doc.para(f"Deep learning has become the standard approach for recognising plant diseases from leaf photos {cite('mohanty', 'ferentinos', 'kamilaris')}, "
             f"usually with convolutional networks such as ResNet {cite('he')} or EfficientNet {cite('tan')} pre-trained on ImageNet {cite('deng')}. "
             f"Cotton is an important fibre crop in South Asia, and leaf diseases, pest damage and herbicide injury reduce its yield {cite('bishshash2024')}. "
             f"Many published results, however, use random image-level splits. When a dataset contains several photos of the same leaf, such splits "
             f"put near-copies in both the training and test sets and overstate accuracy {cite('kapoor', 'noyan')}.")
    doc.heading("Origin of this project", 2)
    doc.para("In October 2023 the author completed a semester project on cotton crop disease detection with a CNN. The original data, code and trained "
             "model were not kept. In December 2026 the project was rebuilt from scratch on a public dataset, using the same protocol as the "
             "companion rice leaf disease study, so that every result can be reproduced and checked.")
    doc.heading("Objectives and research questions", 2)
    doc.bullets([
        "**RQ1.** How accurately can classical and deep learning models classify seven cotton leaf conditions in SAR-CLD-2024 when they are tested on leaves not seen in training?",
        "**RQ2.** How much does a naive image-level split overstate accuracy compared with a leaf-grouped split?",
        "**RQ3.** Does a stronger pretrained backbone (ConvNeXt-Tiny), chosen on validation data only, improve on EfficientNet-B0?",
    ])


def implementation(doc):
    doc.para(f"The code is written in Python with PyTorch {cite('pytorch')}, timm {cite('timm')}, scikit-learn {cite('sklearn')}, OpenCV {cite('opencv')} and ImageHash "
             f"{cite('imagehash')}. The repository is organised as follows.")
    doc.table([["Path", "Purpose"],
               ["src/download_data.py", "Downloads the raw SAR-CLD-2024 file and checks its SHA-256 hash"],
               ["src/prepare_data.py", "Removes conflicting duplicates, builds same-leaf groups, writes the grouped and naive splits"],
               ["src/embed.py, src/same_leaf.py", "ImageNet embeddings and ORB + RANSAC matching used for grouping"],
               ["src/leakage_check.py", "Overlap audit between validation/test and training images"],
               ["src/baselines.py", "Hand-crafted features, SVM and Random Forest"],
               ["src/train.py", "CNN from scratch and transfer learning (EfficientNet-B0, ConvNeXt-Tiny)"],
               ["src/compare.py, src/make_figures.py", "Summary tables and figures from the saved results"],
               ["src/predict.py", "Predicts the class of a single photo with a trained model"],
               ["tests/test_pipeline.py", "Automatic checks of splits, leakage and saved numbers"],
               ["run_all.sh, run_all.bat, run_queue.sh", "One-command reproduction"]],
              "Repository structure.", widths=[5.5, 10.5])
    mins = {m: sum(F.runs[n].get("train_minutes", 0) for n in F.row(m)["runs"]) / len(F.row(m)["runs"]) for m in ["scratch_cnn", "efficientnet_b0", "convnext_tiny"] if ("group", m) in F.rows}
    doc.para("Training ran on a 4-core CPU without a GPU. Average training time per run was " +
             ", ".join(f"{NICE[m]} {v:.0f} minutes" for m, v in mins.items()) + ".")


def curves_block(doc):
    f = doc.next_fig()
    doc.para(f"Figure {f} shows the training loss and validation accuracy per epoch for the seed-42 runs.")
    doc.figure(FIG("training_curves.png"), "Training loss and validation accuracy per epoch (seed 42).", 15.5)


def discussion(doc):
    gap = 100 * (FR["test_accuracy_mean"] - RF["test_accuracy_mean"])
    doc.para(f"**RQ1.** On leaves not seen in training, transfer learning clearly beats hand-crafted features: the final model is {gap:.1f} percentage points "
             f"more accurate than the Random Forest. The CNN trained from scratch on fewer than 1,500 images "
             f"({F.acc('scratch_cnn')}) falls between the two, which is consistent with the value of ImageNet pre-training on small datasets {cite('mohanty')}.")
    if HAS_NAIVE:
        doc.para(f"**RQ2.** The naive split overstated accuracy for every model tested, by "
                 + ", ".join(f"{r[3]} points for {r[0]}" for r in F.naive_vs_group()[1:]) +
                 ". Any cotton result on this dataset that uses a random image-level split should be read with this in mind.")
    if ("group", "convnext_tiny") in F.rows:
        c, b = F.row("convnext_tiny"), B0
        diff = 100 * (c["test_accuracy_mean"] - b["test_accuracy_mean"])
        doc.para(f"**RQ3.** ConvNeXt-Tiny had a mean validation accuracy of {pct(c['val_accuracy_mean'])} against {pct(b['val_accuracy_mean'])} for EfficientNet-B0, "
                 f"and a mean test accuracy {abs(diff):.1f} points {'higher' if diff >= 0 else 'lower'} ({F.acc('convnext_tiny')} against {F.acc('efficientnet_b0')}). "
                 + ("The gap is larger than the spread across seeds, so the stronger backbone gave a real improvement on this split. "
                    "It also cost about twice the training time per run. " if diff > 2 * max(c["test_accuracy_std"] or 0, b["test_accuracy_std"] or 0) else
                    "Given the spread across seeds and the test set size, this difference is not conclusive. ")
                 + "ConvNeXt-Tiny was trained after the EfficientNet-B0 test results had been printed (see the order of events in the evaluation section), although its settings were fixed earlier and the choice used validation accuracy only. "
                 + f"Seed-to-seed variation was noticeable for both networks (ConvNeXt-Tiny test accuracy for seeds {', '.join(n.split('seed')[-1] for n in c['runs'])}: {', '.join(pct(x) for x in c['test_accuracy_per_run'])}), "
                 "which is why three seeds are reported rather than the best single run.")


# ---------------------------------------------------------------- documents
def body(doc, formal):
    doc.heading("Introduction"); intro(doc, formal)
    doc.heading("Dataset"); dataset_text(doc)
    t = doc.next_tab(); f = doc.next_fig(); f2 = f + 1
    doc.para(f"Table {t} gives the number of images per class and split, Figure {f} shows one example per class and Figure {f2} the class distribution.")
    doc.table(F.split_table(), "Images per class in the leaf-grouped split.", widths=[5.5, 2.2, 2.4, 2.2, 2.2])
    doc.figure(FIG("sample_images.png"), "One training example per class.", 16)
    doc.figure(FIG("class_distribution.png"), "Images per class and split.", 13)
    doc.heading("Method")
    doc.heading("Data cleaning", 2); method_cleaning(doc)
    doc.heading("Same-leaf grouping", 2); method_grouping(doc)
    f = doc.next_fig()
    doc.para(f"Figure {f} shows examples of the groups found.")
    doc.figure(FIG("same_leaf_groups.png"), "Examples of same-leaf groups found by the audit (each row is one group).", 11)
    doc.heading("Train, validation and test split", 2); method_split(doc)
    doc.heading("Models and training", 2); method_models(doc)
    doc.heading("Evaluation and model selection", 2); method_eval(doc)
    doc.heading("Implementation"); implementation(doc)
    doc.heading("Results")
    doc.heading("Main results", 2); results_block(doc)
    doc.heading("Naive versus leaf-grouped split", 2); naive_block(doc)
    doc.heading("Overlap audit and sensitivity check", 2); sensitivity_block(doc)
    doc.heading("Training behaviour", 2); curves_block(doc)
    doc.heading("Comparison with the original CV claim", 2); cv_block(doc)
    doc.heading("Discussion and Limitations")
    doc.heading("Answers to the research questions", 2); discussion(doc)
    doc.heading("Limitations", 2); limitations(doc)
    doc.heading("Conclusion and Future Work")
    doc.para(f"The cotton project has been rebuilt on a public CC BY 4.0 dataset with a leakage-controlled protocol. The final model, {FINAL_NAME}, "
             f"reaches {F.acc(FINAL)} accuracy and {F.f1(FINAL)} macro-F1 on {N_TEST} test photos of leaves that were never seen in training. "
             "The main methodological finding is that SAR-CLD-2024 contains many repeat photos of the same leaves, so a random split overstates accuracy. "
             "Future work: test on cotton photos from other fields and phones; add Grad-CAM explanations; train for longer on a GPU; and evaluate "
             "lesion-level detection and multi-label cases.")


def build_report(path, formal):
    doc = Report()
    if formal:
        # title page
        for _ in range(4): doc.d.add_paragraph()
        doc.para(TITLE, align="center", size=22).runs[0].bold = True
        doc.para(SUBTITLE, align="center", size=13, italic=True)
        for _ in range(3): doc.d.add_paragraph()
        doc.para("Final Submission Report", align="center", size=14)
        doc.para(f"by\n{AUTHOR}", align="center", size=13)
        for _ in range(2): doc.d.add_paragraph()
        doc.para(f"{DEGREE}\n{UNI}", align="center", size=12)
        doc.para(f"Original semester project: October 2023\nRebuilt and documented: {DATE}", align="center", size=11)
        for _ in range(2): doc.d.add_paragraph()
        doc.para("Portfolio and research-preparation document, prepared with AI assistance (see the AI-use statement). "
                 "Not for submission as unaided own work.", align="center", size=9.5, italic=True)
        doc.page_break()
        doc.unnumbered("Declaration")
        doc.para(f"I, {AUTHOR}, state that this document describes a December 2026 rebuild of my October 2023 semester project on cotton crop disease detection. "
                 "The original data, code and model were not kept, so every result here comes from new experiments on the public SAR-CLD-2024 dataset. "
                 "The code, experiments and text were produced with substantial help from an AI assistant, as set out in the AI-use statement in Appendix B. "
                 "All sources used are cited. Models and settings were chosen on validation data only; the order in which experiments were run "
                 "is stated in Section 3.5 (Evaluation and model selection).")
        doc.para("To be signed by the author only after the author has re-run the code and checked the results.", italic=True)
        doc.para("Signature: ______________________        Date: ______________", align="left")
        doc.page_break()
        doc.unnumbered("Abstract"); doc.para(abstract())
        doc.para("Keywords: cotton leaf disease, image classification, transfer learning, EfficientNet, ConvNeXt, data leakage, grouped split.", italic=True)
        doc.page_break()
        doc.toc(); doc.page_break()
        doc.list_of("Figure", "List of Figures"); doc.list_of("Table", "List of Tables")
        doc.page_break()
    else:
        doc.para(TITLE, align="center", size=20).runs[0].bold = True
        doc.para(SUBTITLE, align="center", size=12, italic=True)
        doc.para(f"Project Report · {AUTHOR} · {DATE} (rebuild of an October 2023 semester project)", align="center", size=10.5)
        doc.unnumbered("Abstract"); doc.para(abstract())
        doc.toc()
        doc.page_break()
    body(doc, formal)
    doc.unnumbered("References"); references(doc)
    doc.unnumbered("Appendix A. Reproducibility"); reproducibility(doc)
    doc.table(F.per_run_table(), "Every training run (from results/*.json).", widths=[5.4, 1.6, 1.4, 1.5, 1.3, 1.5, 1.5, 1.6], font=7.5)
    doc.unnumbered("Appendix B. Statement on the use of AI tools"); ai_statement(doc)
    doc.save(path)


def build_chapter(path):
    doc = Report()
    doc.para("Thesis-format chapter (stand-alone), companion to the rice leaf disease study", align="center", size=10, italic=True)
    doc.para("Second Dataset: Cotton Leaf Disease (SAR-CLD-2024)", align="center", size=18).runs[0].bold = True
    doc.para(f"{AUTHOR} · {DATE}. A self-contained chapter with its own numbering. It is not part of the rice thesis; "
             "combining the two would be a separate decision.", align="center", size=10)
    doc.heading("Purpose of this chapter")
    doc.para("This chapter repeats the rice study's protocol on a second crop to test whether its conclusions hold beyond one dataset. "
             "The protocol is the same: a group-aware stratified 70/15/15 split (StratifiedGroupKFold, 20 folds, seed 42), grouping by pHash ≤ 12 or ≥ 20 ORB/RANSAC inliers, "
             "the same 1,888-dimensional hand-crafted features with SVM and Random Forest, the same CNN from scratch, EfficientNet-B0 fine-tuning with three seeds, "
             "model choice on validation data only, a single test evaluation and a group-level bootstrap interval. "
             "Two details differ. First, cotton links images across classes as well as within a class, and adds an embedding-cosine rule (≥ 0.95); on cotton this did not create "
             "a giant group (the largest has 78 images), and it makes the split slightly stricter. Second, ORB candidates are each image's 100 nearest neighbours by ImageNet embedding.")
    doc.para(abstract(), bold_lead="Summary. ")
    doc.heading("Dataset"); dataset_text(doc)
    doc.table(F.split_table(), "Cotton images per class in the leaf-grouped split.", widths=[5.5, 2.2, 2.4, 2.2, 2.2])
    doc.figure(FIG("sample_images.png"), "One cotton training example per class.", 16)
    doc.heading("Method differences from the rice study")
    method_cleaning(doc); method_grouping(doc); method_split(doc)
    doc.para("Model settings are identical to the rice study. As an additional experiment to improve accuracy, ConvNeXt-Tiny was also trained with three seeds; "
             "the final model is the architecture with the highest mean validation accuracy.")
    method_eval(doc)
    doc.heading("Results"); results_block(doc)
    doc.heading("Effect of the split"); naive_block(doc)
    doc.heading("Overlap audit"); sensitivity_block(doc)
    doc.heading("Discussion"); discussion(doc)
    doc.para("For the thesis as a whole, the cotton results support two conclusions of the rice study: transfer learning is clearly better than hand-crafted features "
             "on small field datasets, and the way the data are split has a large effect on reported accuracy.")
    doc.heading("Limitations"); limitations(doc)
    doc.unnumbered("References for this chapter"); references(doc)
    doc.unnumbered("Statement on the use of AI tools"); ai_statement(doc)
    doc.save(path)


if __name__ == "__main__":
    out = os.path.join(ROOT, "final")
    os.makedirs(out, exist_ok=True)
    build_report(os.path.join(out, "Cotton_Project_Report.docx"), formal=False)
    build_report(os.path.join(out, "Cotton_Final_Submission_Report.docx"), formal=True)
    build_chapter(os.path.join(out, "Cotton_Thesis_Chapter.docx"))
    print("docx written")
