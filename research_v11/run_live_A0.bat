@echo off
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
set PYTHONIOENCODING=utf-8
cd /d D:/LLM_MAPPO-main/research_v11
D:/anaconda/python.exe scripts\prior_audition.py --prior none --episodes 850 --jammer-llm off --ckpt-every 10 --seed 0 --out runs/live_A0_noprior_seed0 > D:/LLM_MAPPO-main/research_v11/runs/_live_A0.log 2>&1
