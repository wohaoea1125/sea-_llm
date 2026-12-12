@echo off
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
cd /d D:\LLM_MAPPO-main\research_v11
D:\anaconda\python.exe scripts\run_train.py --config configs\v61_jam05w_2000_seed0.json --output-dir D:\LLM_MAPPO-main\research_v11\runs\v61_jam05w_2000_seed0 --seed 0 --no-llm > D:\LLM_MAPPO-main\research_v11\runs\_v61_s0.log 2>&1
