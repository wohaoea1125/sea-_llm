@echo off
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
cd /d D:\LLM_MAPPO-main\research_v11
D:\anaconda\python.exe scripts\prior_audition.py --prior none --jammer-max-w 16 --episodes 400 --out runs\a4_j16_noprior > D:\LLM_MAPPO-main\research_v11\runs\_a4_j16_noprior.log 2>&1
