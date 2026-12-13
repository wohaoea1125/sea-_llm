@echo off
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
cd /d D:\LLM_MAPPO-main\research_v11
D:\anaconda\python.exe scripts\prior_audition.py --prior zone_soft --num-users 50 --alpha 0.35 --alpha-end 0.08 --decay 800 --episodes 400 --out runs\d4_u50_soft > D:\LLM_MAPPO-main\research_v11\runs\_d4_u50_soft.log 2>&1
