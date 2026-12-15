@echo off
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
set PYTHONIOENCODING=utf-8
cd /d D:/LLM_MAPPO-main/research_v11
D:/anaconda/python.exe scripts\prior_audition.py --prior zone_soft --episodes 850 --alpha 0.4 --alpha-end 0.15 --decay 800 --alpha-warmup 800 --alpha-ramp 200 --rank-top1 0.42 --rank-topk 5 --jammer-llm off --ckpt-every 10 --seed 0 --out runs/live_B_zonesoft_seed0 > D:/LLM_MAPPO-main/research_v11/runs/_live_B.log 2>&1
