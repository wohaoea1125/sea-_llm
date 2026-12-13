@echo off
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
set PYTHONIOENCODING=utf-8
cd /d D:\LLM_MAPPO-main\research_v11
D:\anaconda\python.exe scripts\prior_audition.py --prior v55 --alpha 0.15 --alpha-end 0.15 --decay 1 --alpha-warmup 800 --episodes 2000 --out runs\w4_warm800_a015 > D:\LLM_MAPPO-main\research_v11\runs\_w4_a015.log 2>&1
