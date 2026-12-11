#!/bin/bash
# Full training queue on CPU, in the order used for the reported results.
# Each step is skipped if its results file already exists, so the queue can be resumed.
cd "$(dirname "$0")"
mkdir -p results models
run() { local out="results/$1.json"; shift; [ -f "$out" ] && { echo "skip $out"; return; }; echo "run $*"; "$@" > "${out%.json}.log" 2>&1; [ -n "$BACKUP" ] && mkdir -p "$BACKUP" && cp -r results models "$BACKUP"/ ; }
[ -f results/svm.json ] && [ -f results/random_forest.json ] || python3 src/baselines.py > results/baselines.log 2>&1
for s in 42 1 2; do
  run efficientnet_b0_seed$s python3 src/train.py --arch efficientnet_b0 --img 224 --epochs 8 --lr 1e-3 --wd 1e-4 --seed $s
done
run scratch_cnn_seed42 python3 src/train.py --arch scratch_cnn --img 128 --epochs 18 --lr 2e-3 --wd 0.05 --seed 42
for s in 42 1 2; do
  run convnext_tiny_seed$s python3 src/train.py --arch convnext_tiny --img 224 --epochs 8 --lr 2e-4 --wd 0.05 --seed $s
done
# Experiment 1 (comparison only): naive image-level split that ignores same-leaf groups
run efficientnet_b0_naive_seed42 python3 src/train.py --arch efficientnet_b0 --img 224 --epochs 8 --lr 1e-3 --wd 1e-4 --seed 42 --splits splits_naive.csv --tag efficientnet_b0_naive_seed42
[ -f results/svm_naive.json ] || python3 src/baselines.py --splits splits_naive.csv --tag _naive > results/baselines_naive.log 2>&1
echo done > results/queue_done.txt
