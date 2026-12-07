@echo off
cd /d D:\LLM_MAPPO-main\research_v11
D:\anaconda\python.exe scripts\run_train.py --config configs\v29_team_kpen.json --output-dir runs\v29_team_kpen_600_seed0 --seed 0 --episodes 600 --checkpoint-every 50 --save-initial-checkpoint --jammer-ckpt runs\v23_beta4_sim15_2000_seed0\ckpt\ckpt_ep02000.pt --no-llm > runs\v29_team_kpen_600_seed0.log 2> runs\v29_team_kpen_600_seed0.err
