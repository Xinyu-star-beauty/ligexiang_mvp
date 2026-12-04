@echo off
rem Portable launcher for gingiva color analysis scripts.
rem Usage examples:
rem   run_analysis.bat gingiva_color_roi.py --mesh scan.ply --labels scan.json --teeth 13,12,11,21,22,23 --patient C01 --out results
rem   run_analysis.bat gingiva_mask_apply.py --recolored gingiva.ply --original full.ply --patient C01 --out results
rem   run_analysis.bat gingiva_margin_band.py --painted margin.ply --color 00B050 --original full.ply --gingiva gingiva.ply --patient C01 --out results
rem   run_analysis.bat roi_transfer.py --ref roi_before.ply --target after_aligned.ply --patient C01 --out results
cd /d "%~dp0"
"%~dp0..\runtime\python\python.exe" %*
