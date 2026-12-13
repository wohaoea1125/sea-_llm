@echo off
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
cd /d D:\LLM_MAPPO-main\research_v11
D:\anaconda\python.exe scripts\prior_audition.py --prior zone_soft --alpha 0.6 --alpha-end 0.15 --decay 800 --episodes 400 --reward-set W_V4_EFLIGHT=0.5 --out runs\g1_w05_zone > D:\LLM_MAPPO-main\research_v11\runs\_g1_w05_zone.log 2>&1
