@echo off
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
cd /d D:\LLM_MAPPO-main\research_v11
D:\anaconda\python.exe scripts\prior_audition.py --prior v55 --alpha 0.6 --alpha-end 0.0 --decay 400 --episodes 400 --out runs\a2_earlyonly > D:\LLM_MAPPO-main\research_v11\runs\_a2_earlyonly.log 2>&1
