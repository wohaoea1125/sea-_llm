@echo off
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
cd /d D:\LLM_MAPPO-main\research_v11
D:\anaconda\python.exe scripts\prior_audition.py --prior none --num-users 50 --episodes 400 --out runs\d3_u50_noprior > D:\LLM_MAPPO-main\research_v11\runs\_d3_u50_noprior.log 2>&1
