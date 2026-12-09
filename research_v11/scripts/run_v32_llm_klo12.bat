@echo off
cd /d D:\LLM_MAPPO-main\research_v11
D:\anaconda\python.exe scripts\run_train.py --config configs\v32_llm_klo12.json --output-dir runs\v32_llm_klo12_1000_seed0 --seed 0 --episodes 1000 --checkpoint-every 50 --save-initial-checkpoint --jammer-ckpt runs\v23_beta4_sim15_2000_seed0\ckpt\ckpt_ep02000.pt > runs\v32_llm_klo12_1000_seed0.log 2> runs\v32_llm_klo12_1000_seed0.err
