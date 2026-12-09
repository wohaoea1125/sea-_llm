@echo off
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
cd /d D:\LLM_MAPPO-main\research_v11
D:\anaconda\python.exe scripts\run_train.py --config configs\r3_free_k_dly.json --output-dir D:\LLM_MAPPO-main\research_v11\runs\r3_free_k_dly_2000_seed0 --seed 0 > D:\LLM_MAPPO-main\research_v11\runs\_r3.log 2>&1