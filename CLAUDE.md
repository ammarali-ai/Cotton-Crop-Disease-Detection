# CLAUDE.md

Notes for Claude Code (or any AI coding assistant) working in this repository.

## What this project is

Seven-class cotton leaf disease classification on the public SAR-CLD-2024 dataset (CC BY 4.0,
2,125 photos after cleaning). Most leaves were photographed several times, so photos of the same
leaf are grouped (702 groups) and whole groups go to train, validation or test. Models compared:
SVM and Random Forest on hand-crafted features, a CNN trained from scratch, and transfer learning
with EfficientNet-B0 and ConvNeXt-Tiny. A naive image-level split is kept only to show how much it
overstates accuracy.

Author: Muhammad Ammar Ali. Rebuilt in December 2026 from a 2023 semester project whose original
data and code were lost, with substantial AI assistance (see the README).

## Ground rules

- **Every number must come from `results/`** (`results/summary.json` and the per-run JSON files).
  The README and reports are generated from those files by `docs_src/`.
- **Do not edit `README.md` by hand.** Edit `docs_src/build_readme.py` (and `docs_src/facts.py` if
  needed), then run `python docs_src/build_readme.py`.
- **The final model is chosen on validation accuracy only.** Test results play no part. Keep the
  "order of experiments" note: ConvNeXt-Tiny was trained after the EfficientNet-B0 and baseline test
  results had been printed, although it was planned earlier.
- **No leaf group may appear in two splits.** `tests/test_pipeline.py::test_no_group_in_two_splits`
  must pass.
- Headline = 3-seed mean (93.5 ± 2.5%). The demo checkpoint is seed 42, the best seed (95.2%); say
  so wherever it is used.
- **Do not bring back the old "89%" CV figure.** It cannot be checked.
- Keep the "Use of AI tools" section and the academic-integrity line. Polishing must never soften
  limitations.

## Layout

| Path | What it holds |
|---|---|
| `src/download_data.py` | Downloads the raw SAR-CLD-2024 parquet (raw images only) |
| `src/prepare_data.py`, `src/same_leaf.py`, `src/embed.py` | Cleaning, same-leaf grouping, splits |
| `src/leakage_check.py` | Test-vs-train overlap audit |
| `src/baselines.py` | Hand-crafted features with SVM and Random Forest |
| `src/train.py` | Deep models (`--arch scratch_cnn|efficientnet_b0|convnext_tiny`) |
| `src/group_bootstrap.py`, `src/compare.py`, `src/make_figures.py` | Intervals, summary, figures |
| `src/predict.py` | Classify a photo with a saved checkpoint |
| `run_queue.sh` | Training queue; skips runs whose results already exist |
| `docs_src/` | Builds the README and the DOCX/PDF reports from the results |
| `tests/test_pipeline.py` | Split, leakage and results-consistency tests |

## Common commands

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
./run_all.sh                     # download, split, train, summarise, test
python -m pytest -q tests
python src/predict.py --image leaf.jpg --arch convnext_tiny --weights models/convnext_tiny_seed42.pt
```

## Practical limits

- CPU training works but takes hours for the transformer-sized models; the queue resumes after an
  interruption.
- Weights (`models/`) and downloaded data are not committed.
