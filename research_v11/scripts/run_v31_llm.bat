@echo off
cd /d D:\LLM_MAPPO-main\research_v11
D:\anaconda\python.exe scripts\run_train.py --config configs\v31_llm_a30.json --output-dir runs\v31_llm_a30_1000_seed0 --seed 0 --episodes 1000 --checkpoint-every 50 --save-initial-checkpoint --jammer-ckpt runs\v23_beta4_sim15_2000_seed0\ckpt\ckpt_ep02000.pt > runs\v31_llm_a30_1000_seed0.log 2> runs\v31_llm_a30_1000_seed0.err
