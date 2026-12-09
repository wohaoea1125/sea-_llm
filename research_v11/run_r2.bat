@echo off
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
cd /d D:\LLM_MAPPO-main\research_v11
D:\anaconda\python.exe scripts\run_train.py --config configs\r2_nobeta_dly_opt.json --output-dir D:\LLM_MAPPO-main\research_v11\runs\r2_nobeta_dly_opt_2000_seed0 --seed 0 > D:\LLM_MAPPO-main\research_v11\runs\_r2.log 2>&1