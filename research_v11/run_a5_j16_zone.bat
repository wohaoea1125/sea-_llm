@echo off
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
cd /d D:\LLM_MAPPO-main\research_v11
D:\anaconda\python.exe scripts\prior_audition.py --prior zone --jammer-max-w 16 --alpha 0.6 --alpha-end 0.15 --decay 800 --episodes 400 --out runs\a5_j16_zone > D:\LLM_MAPPO-main\research_v11\runs\_a5_j16_zone.log 2>&1
