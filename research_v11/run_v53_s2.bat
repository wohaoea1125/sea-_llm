@echo off
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
cd /d D:\LLM_MAPPO-main\research_v11
D:\anaconda\python.exe scripts\run_train.py --config configs\v53_efly_w10_2000_seed2.json --output-dir D:\LLM_MAPPO-main\research_v11\runs\v53_efly_w10_2000_seed2 --seed 2 --no-llm > D:\LLM_MAPPO-main\research_v11\runs\_v53_s2.log 2>&1
