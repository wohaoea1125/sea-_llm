@echo off
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
cd /d D:\LLM_MAPPO-main\research_v11
D:\anaconda\python.exe scripts\prior_audition.py --prior none --episodes 400 --reward-set W_V4_EFLIGHT=0.5 --out runs\g2_w05_none > D:\LLM_MAPPO-main\research_v11\runs\_g2_w05_none.log 2>&1
