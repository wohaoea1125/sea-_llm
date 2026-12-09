@echo off
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
cd /d D:\LLM_MAPPO-main\research_v11
D:\anaconda\python.exe scripts\run_train.py --config configs\v50_entanneal_1000_seed0.json --output-dir D:\LLM_MAPPO-main\research_v11\runs\v50_entanneal_1000_seed0 --seed 0 --no-llm > D:\LLM_MAPPO-main\research_v11\runs\_v50_s0.log 2>&1
