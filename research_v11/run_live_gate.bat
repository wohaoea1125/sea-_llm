@echo off
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
set PYTHONIOENCODING=utf-8
cd /d D:\LLM_MAPPO-main\research_v11
set /a N=0
:wait
if exist "D:\LLM_MAPPO-main\research_v11\runs\live_A0_noprior_seed0\ckpt\ckpt_ep00850.pt" if exist "D:\LLM_MAPPO-main\research_v11\runs\live_B_zonesoft_seed0\ckpt\ckpt_ep00850.pt" if exist "D:\LLM_MAPPO-main\research_v11\runs\live_C_qwen_seed0\ckpt\ckpt_ep00850.pt" goto ready
set /a N+=1
if %N% GEQ 360 goto timeout
ping -n 31 127.0.0.1 >nul
goto wait
:ready
D:\anaconda\python.exe scripts\eval_pilot_gate.py --workers 2 > D:\LLM_MAPPO-main\research_v11\runs\_pilot_gate.log 2>&1
goto end
:timeout
echo GATE_WAIT_TIMEOUT > D:\LLM_MAPPO-main\research_v11\runs\_pilot_gate.log
:end
