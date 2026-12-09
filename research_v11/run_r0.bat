@echo off
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
cd /d D:\LLM_MAPPO-main\research_v11
D:\anaconda\python.exe scripts\run_train.py --config configs\r0_nobeta_nodly.json --output-dir D:\LLM_MAPPO-main\research_v11\runs\r0_nobeta_nodly_2000_seed0 --seed 0 > D:\LLM_MAPPO-main\research_v11\runs\_r0.log 2>&1