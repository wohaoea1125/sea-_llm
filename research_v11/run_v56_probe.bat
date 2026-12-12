@echo off
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
cd /d D:\LLM_MAPPO-main\research_v11
D:\anaconda\python.exe scripts\run_train.py --config configs\v56_probe200_zone_seed0.json --output-dir D:\LLM_MAPPO-main\research_v11\runs\v56_probe200_zone_seed0 --seed 0 --stop-after 200 > D:\LLM_MAPPO-main\research_v11\runs\_v56_probe.log 2>&1
