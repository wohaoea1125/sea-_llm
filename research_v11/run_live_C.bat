@echo off
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
set PYTHONIOENCODING=utf-8
cd /d D:/LLM_MAPPO-main/research_v11
D:/anaconda/python.exe scripts\run_train.py --config configs\live_c_rank042_warm800_seed0.json --output-dir D:/LLM_MAPPO-main/research_v11/runs/live_C_qwen_seed0 --seed 0 --checkpoint-every 10 > D:/LLM_MAPPO-main/research_v11/runs/_live_C.log 2>&1
