@echo off
cd /d D:\LLM_MAPPO-main\research_v11
D:\anaconda\python.exe scripts\run_train.py --config configs\v30_hinge15_w05.json --output-dir runs\v30_hinge15_w05_700_seed0 --seed 0 --episodes 700 --checkpoint-every 50 --save-initial-checkpoint --jammer-ckpt runs\v23_beta4_sim15_2000_seed0\ckpt\ckpt_ep02000.pt --no-llm > runs\v30_hinge15_w05_700_seed0.log 2> runs\v30_hinge15_w05_700_seed0.err
