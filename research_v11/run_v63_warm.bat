@echo off
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
set PYTHONIOENCODING=utf-8
cd /d D:\LLM_MAPPO-main\research_v11
D:\anaconda\python.exe scripts\run_train.py --config configs\v63_llm_warm800_2000_seed0.json --output-dir D:\LLM_MAPPO-main\research_v11\runs\v63_llm_warm800_2000_seed0 --seed 0 > D:\LLM_MAPPO-main\research_v11\runs\_v63_s0.log 2>&1
