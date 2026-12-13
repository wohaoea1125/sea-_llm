@echo off
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
cd /d D:\LLM_MAPPO-main\research_v11
D:\anaconda\python.exe scripts\prior_audition.py --prior zone_soft --alpha 0.6 --alpha-end 0.15 --decay 800 --episodes 400 --out runs\b2_zonesoft > D:\LLM_MAPPO-main\research_v11\runs\_b2_zonesoft.log 2>&1
