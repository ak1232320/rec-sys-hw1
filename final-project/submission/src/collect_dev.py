"""Collect the team's development evidence (HW3, six test cutoffs 2021-06-01 ... 2022-09-01) from the
three members' committed outputs at pinned commits, and check that they share one baseline.

  Kosychev   main                 hw-module-2-3/outputs/main/main_metrics.json, outputs/team/team3.json
  Starchenko c224132 (session3)   hw-module-2-3/starchenko/results/dev_metrics.json
  Patrushev  d444c07 (session3)   hw-module-2-3/patrushev/evidence/eval_test.json
Metric: macro mean over the six cutoffs of nDCG@10 over all warm users (unlabelled users count as zero).
Run (from the repo root):  python final-project/submission/src/collect_dev.py  -> outputs/dev_summary.json
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / 'outputs' / 'dev_summary.json'
PINS = {'starchenko': 'c224132', 'patrushev': 'd444c07'}


def git_json(commit, path):
    text = subprocess.run(['git', 'show', f'{commit}:{path}'], cwd=REPO, check=True, capture_output=True,
                          text=True, encoding='utf-8').stdout
    return json.loads(text)


def main():
    k = json.loads((REPO / 'hw-module-2-3' / 'outputs' / 'main' / 'main_metrics.json').read_text(encoding='utf-8'))
    team = json.loads((REPO / 'hw-module-2-3' / 'outputs' / 'team' / 'team3.json').read_text(encoding='utf-8'))
    s = git_json(PINS['starchenko'], 'hw-module-2-3/starchenko/results/dev_metrics.json')
    p = git_json(PINS['patrushev'], 'hw-module-2-3/patrushev/evidence/eval_test.json')
    km, kp = k['splits']['test']['macro'], k['splits']['test']['paired_labelled']
    base = km['latest_buy']['all_warm']
    checks = {'starchenko_recency_equals_latest_buy': abs(s['macro_team_test_6']['recency'] - base),
              'patrushev_latest_buy_equals': abs(p['macro']['latest_buy']['all_warm'] - base),
              'patrushev_lr_e5_equals_team3': abs(p['team_lr_prefix']['lr_prefix_e5_blend'] - team['macro_all_warm']['lr']['e5_blend']),
              'starchenko_lr_equals_team3': abs(s['macro_team_test_6']['lr'] - team['macro_all_warm']['lr']['pop_fill'])}
    if any(v > 1e-12 for v in checks.values()):
        raise SystemExit(f'members do not share the baseline: {checks}')
    ci = lambda d, key='ci95_customer_bootstrap': [d[key][0], d[key][1]]
    out = {
        'cutoffs': k['test_cutoffs'], 'pins': dict(PINS, kosychev='main (hw-module-2-3, commit 2b711ad)'),
        'metric': 'macro over six test cutoffs of mean nDCG@10 over all warm users',
        'warm_user_windows': k['splits']['test']['warm_user_windows'],
        'labelled_user_windows': k['splits']['test']['labelled_user_windows'],
        'checks_max_abs_diff': max(checks.values()),
        'rows': {
            'popularity': km['popularity']['all_warm'], 'cbf': km['cbf']['all_warm'],
            'latest_buy': base, 'latest_buy_or_sell': km['latest_buy_or_sell']['all_warm'],
            'supplied_encoder': km['llmrec_encoder']['all_warm'], 'supplied_encoder_control': km['original_text_cbf']['all_warm'],
            'S_llm_prefix': s['macro_team_test_6']['llm_isin'], 'S_lr_prefix': s['macro_team_test_6']['lr'],
            'K_llm_fill_no_prior': km['llm_fill']['all_warm'], 'K_llm_fill': km['llm_blend']['all_warm'],
            'K_llm_fill_shuffled': km['shuffled_blend']['all_warm'], 'K_e5_fill': km['e5_blend']['all_warm'],
            'P_llm_ranker_on_llm_fill': p['macro']['R_llm']['all_warm'], 'P_llm_ranker_on_e5_fill': p['macro']['R_e5']['all_warm'],
            'team_lr_e5': team['macro_all_warm']['lr']['e5_blend'], 'team_lr_llm': team['macro_all_warm']['lr']['llm_blend'],
        },
        'paired_labelled': {
            'S_llm_prefix-latest_buy': {'mean_diff': s['paired']['llm_isin-recency']['mean_diff_labelled'],
                                        'ci95': ci(s['paired']['llm_isin-recency'], 'ci95_customer_bootstrap_labelled'), 'scope': 'nine cutoffs'},
            'S_lr_prefix-latest_buy': {'mean_diff': s['paired']['lr-recency']['mean_diff_labelled'],
                                       'ci95': ci(s['paired']['lr-recency'], 'ci95_customer_bootstrap_labelled'), 'scope': 'nine cutoffs'},
            'K_llm_fill-latest_buy': {'mean_diff': kp['llm_blend-pop_fill']['mean_diff'], 'ci95': ci(kp['llm_blend-pop_fill'], 'ci95_customer_bootstrap'), 'scope': 'six test cutoffs'},
            'K_llm_fill-shuffled': {'mean_diff': kp['llm_blend-shuffled_blend']['mean_diff'], 'ci95': ci(kp['llm_blend-shuffled_blend'], 'ci95_customer_bootstrap'), 'scope': 'six test cutoffs'},
            'K_e5_fill-latest_buy': {'mean_diff': kp['e5_blend-pop_fill']['mean_diff'], 'ci95': ci(kp['e5_blend-pop_fill'], 'ci95_customer_bootstrap'), 'scope': 'six test cutoffs'},
            'P_ranker_on_llm_fill-llm_fill': {'mean_diff': p['paired_labelled']['R_llm-llm_blend']['mean_diff'], 'ci95': ci(p['paired_labelled']['R_llm-llm_blend']), 'scope': 'six test cutoffs'},
            'P_ranker_on_e5_fill-e5_fill': {'mean_diff': p['paired_labelled']['R_e5-e5_blend']['mean_diff'], 'ci95': ci(p['paired_labelled']['R_e5-e5_blend']), 'scope': 'six test cutoffs'},
        },
        'llm_behaviour': {
            'S_answers_copy_listing_share': s['behaviour']['isin']['echo_listing_exact'] / s['behaviour']['isin']['valid'],
            'S_invalid_answers': s['behaviour']['isin']['calls'] - s['behaviour']['isin']['valid'],
            'S_calls': s['behaviour']['isin']['calls'],
            'P_answer_status_R_e5': p['answer_status']['R_e5'], 'P_answer_status_R_llm': p['answer_status']['R_llm'],
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
    for name, v in out['rows'].items():
        print(f'{name:<28}{v:.4f}')
    print('checks', checks)


if __name__ == '__main__':
    main()
