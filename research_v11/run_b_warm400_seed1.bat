@echo off
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
set PYTHONIOENCODING=utf-8
cd /d D:\LLM_MAPPO-main\research_v11
D:\anaconda\python.exe scripts\prior_audition.py --prior v55 --episodes 2000 --alpha 0.4 --alpha-end 0.15 --decay 800 --alpha-warmup 400 --alpha-ramp 200 --jammer-llm off --seed 1 --out runs/b_warm400_alpha040_seed1 > D:\LLM_MAPPO-main\research_v11\runs\_b_seed1.log 2>&1