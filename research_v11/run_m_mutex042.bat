@echo off
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
cd /d D:\LLM_MAPPO-main\research_v11
D:\anaconda\python.exe scripts\prior_audition.py --prior v55 --episodes 2000 --alpha 0.4 --alpha-end 0.15 --decay 800 --alpha-warmup 800 --alpha-ramp 200 --jammer-llm off --rank-top1 0.42 --rank-topk 5 --prior-jsonl runs/p2_alpha040_seed0/llm_priors.jsonl --mutex-dist --seed 0 --out runs/m_mutex042_seed0 > D:\LLM_MAPPO-main\research_v11\runs\_m_mutex042.log 2>&1
