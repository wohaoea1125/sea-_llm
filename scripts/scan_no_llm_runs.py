import json
import yaml
from pathlib import Path
import pandas as pd

ROOT = Path('D:/LLM_MAPPO-main/experiments')
rows = []

for run_dir in sorted(ROOT.glob('run_*')):
    run_id = run_dir.name
    config_file = run_dir / 'config_snapshot.yaml'
    metrics_file = run_dir / 'metrics.json'

    if not config_file.exists() or not metrics_file.exists():
        continue

    try:
        config = yaml.safe_load(config_file.read_text(encoding='utf-8')) or {}
        metrics = json.loads(metrics_file.read_text(encoding='utf-8'))
    except Exception as e:
        print(f'[SKIP] {run_id}: parse error {e}')
        continue

    use_llm = config.get('use_llm', False)

    # Check if real semantic table was used (similarity > 0.85 late mean)
    sim = metrics.get('key_performance', {}).get('similarity', {}).get('late_mean', 0)
    real_table = sim > 0.85

    uav = metrics.get('uav_total_reward', {})
    jammer = metrics.get('jammer_reward', {})

    row = {
        'run_id': run_id,
        'use_llm': use_llm,
        'real_table': real_table,
        'episodes': metrics.get('source', {}).get('episodes', 0),
        'uav_late_mean': uav.get('late_mean'),
        'uav_rel_imp': uav.get('relative_improvement'),
        'uav_converged': uav.get('roughly_converged'),
        'uav_has_trend': uav.get('has_upward_trend'),
        'jammer_late_mean': jammer.get('late_mean'),
        'jammer_converged': jammer.get('roughly_converged'),
        'delay_late': metrics.get('key_performance', {}).get('avg_delay', {}).get('late_mean'),
        'throughput_late': metrics.get('key_performance', {}).get('total_throughput', {}).get('late_mean'),
        'similarity_late': sim,
        'rsec_late': metrics.get('key_performance', {}).get('rsec', {}).get('late_mean'),
        'ssr_late': metrics.get('key_performance', {}).get('ssr', {}).get('late_mean'),
        'security_late': metrics.get('uav_reward_components', {}).get('security_reward', {}).get('late_mean'),
        'delay_reward_late': metrics.get('uav_reward_components', {}).get('delay_reward', {}).get('late_mean'),
        'throughput_reward_late': metrics.get('uav_reward_components', {}).get('throughput_reward', {}).get('late_mean'),
        'processed_reward_late': metrics.get('uav_reward_components', {}).get('processed_reward', {}).get('late_mean'),
        'completion_late': metrics.get('uav_reward_components', {}).get('completion_reward', {}).get('late_mean'),
        'status': metrics.get('status'),
    }
    rows.append(row)

df = pd.DataFrame(rows)
# Filter no-LLM + real table + success
no_llm_good = df[(df['use_llm'] == False) & (df['real_table'] == True) & (df['status'] == 'success')].copy()

print('=== 无 LLM + 真实语义表 + success 的运行汇总 ===')
print(no_llm_good[['run_id', 'episodes', 'uav_late_mean', 'uav_rel_imp', 'uav_converged', 'uav_has_trend',
                   'delay_late', 'throughput_late', 'similarity_late', 'rsec_late', 'ssr_late',
                   'security_late', 'delay_reward_late', 'throughput_reward_late', 'processed_reward_late',
                   'completion_late', 'jammer_late_mean', 'jammer_converged']].to_string(index=False))

print('\n=== 按 UAV 总奖励后段均值排序 Top 10 ===')
print(no_llm_good.sort_values('uav_late_mean', ascending=False)[['run_id', 'episodes', 'uav_late_mean', 'uav_rel_imp', 'uav_converged', 'uav_has_trend', 'delay_late', 'similarity_late', 'rsec_late']].head(10).to_string(index=False))

# Save full table for reference
df.to_csv(ROOT / 'no_llm_run_summary.csv', index=False, encoding='utf-8-sig')
print(f'\n[SAVE] 完整汇总已保存：{ROOT / "no_llm_run_summary.csv"}')
