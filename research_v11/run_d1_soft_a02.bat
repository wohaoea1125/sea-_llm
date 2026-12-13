@echo off
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
cd /d D:\LLM_MAPPO-main\research_v11
D:\anaconda\python.exe scripts\prior_audition.py --prior zone_soft --alpha 0.2 --alpha-end 0.05 --decay 800 --episodes 400 --out runs\d1_soft_a02 > D:\LLM_MAPPO-main\research_v11\runs\_d1_soft_a02.log 2>&1
