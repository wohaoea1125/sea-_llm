@echo off
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
cd /d D:\LLM_MAPPO-main\research_v11
D:\anaconda\python.exe scripts\prior_audition.py --prior v55 --jammer-llm off --episodes 400 --out runs\k1_uavonly_llm > D:\LLM_MAPPO-main\research_v11\runs\_k1_uavonly_llm.log 2>&1
