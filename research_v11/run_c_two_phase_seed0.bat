@echo off
REM C 臂（§72 预注册）：与 B 只差衰减形状 —— two_phase(knee=0.18, knee_frac=0.15)
REM 其余逐项对齐 b_warm400_alpha040_seed0：warm400 / ramp200 / peak0.4 / end0.15 / decay800 / v55 回放 / jammer off / seed0
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
set PYTHONIOENCODING=utf-8
cd /d D:\LLM_MAPPO-main\research_v11
D:\anaconda\python.exe scripts\prior_audition.py --prior v55 --episodes 2000 --alpha 0.4 --alpha-end 0.15 --decay 800 --alpha-warmup 400 --alpha-ramp 200 --alpha-shape two_phase --alpha-knee 0.18 --alpha-knee-frac 0.15 --jammer-llm off --seed 0 --out runs/c_two_phase_alpha040_seed0 > D:\LLM_MAPPO-main\research_v11\runs\_c_two_phase.log 2>&1