@echo off
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
cd /d D:\LLM_MAPPO-main\research_v11
D:\anaconda\python.exe scripts\prior_audition.py --prior zone --alpha 0.6 --alpha-end 0.15 --decay 800 --episodes 400 --out runs\a3_v55zone > D:\LLM_MAPPO-main\research_v11\runs\_a3_v55zone.log 2>&1
