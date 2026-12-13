@echo off
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
cd /d D:\LLM_MAPPO-main\research_v11
D:\anaconda\python.exe scripts\prior_audition.py --prior v55 --alpha 0.6 --alpha-end 0.15 --decay 800 --episodes 400 --out runs\a1_v55replay > D:\LLM_MAPPO-main\research_v11\runs\_a1_v55replay.log 2>&1
