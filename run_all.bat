@echo off
REM Reproduce every number and figure on Windows (CPU only).
REM Needs Python 3.11+ (Python Install Manager gives the 'py' command). Double-click this file, or run: run_all.bat
REM Roughly 3 to 6 hours on a typical laptop; if it stops, run it again and it continues where it left off.
cd /d "%~dp0"
set PY=py
where py >nul 2>nul || set PY=python
%PY% -m venv .venv || goto :err
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt || goto :err
if not exist results mkdir results
if not exist models mkdir models
python src\download_data.py --out data_raw || goto :err
if not exist data\splits.csv python src\prepare_data.py --parquet data_raw\sar_cld_raw.parquet --out data || goto :err
python src\leakage_check.py || goto :err
if not exist results\svm.json python src\baselines.py || goto :err
for %%s in (42 1 2) do if not exist results\efficientnet_b0_seed%%s.json python src\train.py --arch efficientnet_b0 --img 224 --epochs 8 --lr 1e-3 --wd 1e-4 --seed %%s || goto :err
if not exist results\scratch_cnn_seed42.json python src\train.py --arch scratch_cnn --img 128 --epochs 18 --lr 2e-3 --wd 0.05 --seed 42 || goto :err
for %%s in (42 1 2) do if not exist results\convnext_tiny_seed%%s.json python src\train.py --arch convnext_tiny --img 224 --epochs 8 --lr 2e-4 --wd 0.05 --seed %%s || goto :err
if not exist results\efficientnet_b0_naive_seed42.json python src\train.py --arch efficientnet_b0 --img 224 --epochs 8 --lr 1e-3 --wd 1e-4 --seed 42 --splits splits_naive.csv --tag efficientnet_b0_naive_seed42 || goto :err
if not exist results\svm_naive.json python src\baselines.py --splits splits_naive.csv --tag _naive || goto :err
python src\group_bootstrap.py || goto :err
python src\compare.py || goto :err
python src\make_figures.py || goto :err
python -m pytest -q tests || goto :err
echo All steps finished.
goto :eof
:err
echo A step failed. Read the message above.
exit /b 1
