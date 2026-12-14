@echo off
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
set PYTHONIOENCODING=utf-8
cd /d D:\LLM_MAPPO-main\research_v11
D:\anaconda\python.exe scripts\prior_audition.py --prior v55 --alpha 0.6 --alpha-end 0.15 --decay 800 --alpha-warmup 800 --episodes 2000 --alpha-ramp 200 --jammer-llm off --out runs\r2_ramp200_uavonly > D:\LLM_MAPPO-main\research_v11\runs\_r2_uavonly.log 2>&1
