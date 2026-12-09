@echo off
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
cd /d D:\LLM_MAPPO-main\research_v11
D:\anaconda\python.exe scripts\run_train.py --config configs\v48_efly_w05_1000_seed1.json --output-dir D:\LLM_MAPPO-main\research_v11\runs\v48_efly_w05_1000_seed1 --seed 1 --no-llm > D:\LLM_MAPPO-main\research_v11\runs\_v48_s1.log 2>&1
