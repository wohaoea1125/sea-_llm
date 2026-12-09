@echo off
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
cd /d D:\LLM_MAPPO-main\research_v11
D:\anaconda\python.exe scripts\run_train.py --config configs\v42_efly_w05_600_seed0.json --output-dir D:\LLM_MAPPO-main\research_v11\runs\v42_efly_w05_600_seed0 --seed 0 --no-llm > D:\LLM_MAPPO-main\research_v11\runs\_v42_w05.log 2>&1
