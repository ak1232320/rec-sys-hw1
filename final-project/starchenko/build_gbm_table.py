#!/usr/bin/env python3
"""Feature table for the boosted prefix ranker (one row per labelled customer x past asset).

Windows: the HW3 dev windows (build_dev.py) of the 3 tune and 6 test cutoffs; every labelled customer
(an unlabelled window scores 0 under every order); a customer with one past asset is written without
items (nothing to reorder), so the labelled means and paired rows match eval_ft_prefix.py.
Per customer: the recency prefix P, the Session 1 LR order, the popularity fill, the truth.
Per (customer, past asset):
  lr:  the 13 Session 1 LR features (pilot_prefix_lr.build, unchanged)
  llm: logit of P("Yes") of the Qwen3-4B LoRA ranker (TAG=ft; out of sample on tune and test,
       trained on 2019-03 ... 2020-06) and its rank inside the customer's prefix
  emb: cosine of the asset's mE5 vector with the buy-count-weighted profile of the customer's
       OTHER past assets (the team's frozen fill vectors)
Meta: per cutoff, warm windows and the labelled means of pop_fill and e5_blend from
outputs/llm_fill_metrics.json (for the team3 additivity with the mE5 fill).
Usage: python build_gbm_table.py DATA_DIR DEV_DIR SCORES_TUNE SCORES_TEST OUT_JSONL_GZ
"""
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
REPO = S.parent.parent
sys.path.insert(0, str(S))
sys.path.insert(0, str(REPO / 'hw-module-2-3' / 'starchenko' / 'experiments'))
sys.path.insert(0, str(REPO / 'hw-module-2-1' / 'experiments' / 'starchenko'))
sys.path.insert(0, str(REPO / 'hw-module-2-2' / 'src'))
from common_s3 import DEV_CUTOFFS, HORIZON_DAYS, K, TEAM_TEST_CUTOFFS, load_starter  # noqa: E402
from pilot_gate import load_all  # noqa: E402
from pilot_prefix_lr import build  # noqa: E402
from eval_ft_prefix import load_scores  # noqa: E402
from embeddings import load_tables, vectors_for  # noqa: E402
from common import EMBED_DIR  # noqa: E402

TUNE = DEV_CUTOFFS[:3]


def main():
    data_dir, dev, tune_p, test_p, out = map(Path, sys.argv[1:6])
    starter = load_starter()
    data = load_all(data_dir)
    score = {**load_scores(tune_p), **load_scores(test_p)}
    e5 = load_tables(EMBED_DIR)[0]['e5_fill']
    windows = {}
    with gzip.open(dev / 'windows.jsonl.gz', 'rt', encoding='utf-8') as f:
        for line in f:
            w = json.loads(line)
            windows[(w['cutoff'], w['user_id'])] = w
    fills = json.loads((S / 'outputs' / 'llm_fill_metrics.json').read_text(encoding='utf-8'))
    meta = {'per_cutoff': {}}
    n_rows = 0
    with open(out, 'wb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', mtime=0) as gz:
        for c in TUNE + TEAM_TEST_CUTOFFS:
            assets, _p, history, truth, _e, _x = starter.load_data(data_dir, c, HORIZON_DAYS)
            vec = vectors_for(assets, e5)
            warm = sum(1 for (cc, _u) in windows if cc == c)
            split = 'tune' if c in TUNE else 'test'
            pc = fills['splits'][split]['per_cutoff'][c]
            meta['per_cutoff'][c] = {'split': split, 'warm': warm,
                                     'pop_fill_labelled': pc['pop_fill']['labelled'],
                                     'e5_blend_labelled': pc['e5_blend']['labelled']}
            n_lab = 0
            for u, P_b, feats, t, _F in build(c, data):
                w = windows[(c, u)]
                P = w['prefix']
                if P_b != P:
                    raise SystemExit(f'{c} {u}: LR feature prefix differs from the dev window prefix')
                rel = sorted(truth.get(u, set()) & set(assets))
                if sorted(t & set(assets)) != rel:
                    raise SystemExit(f'{c} {u}: truth differs')
                n_lab += 1
                if len(P) < 2:   # nothing to reorder: written without items so every arm keeps P
                    gz.write((json.dumps({'cutoff': c, 'split': split, 'user_id': u, 'P': P,
                                          'lr_prefix': P, 'fill': w['fill'][:K], 'rel': rel,
                                          'items': []}) + '\n').encode('utf-8'))
                    continue
                key = f'{c}|{u}'
                p = [score[(key, i)] for i in P]
                rank = {i: r for r, i in enumerate(sorted(P, key=lambda i: (-score[(key, i)], P.index(i))))}
                counts = history[u]
                items = []
                for i, fd in zip(P, feats):
                    prof = sum(counts[j] * vec[j] for j in P if j != i)
                    nrm = float(np.linalg.norm(prof))
                    cos = float(vec[i] @ prof / nrm) if nrm else 0.0
                    pi = min(max(score[(key, i)], 1e-6), 1 - 1e-6)
                    items.append({'isin': i, 'label': int(i in t), 'lr': fd,
                                  'llm': {'llm_logit': math.log(pi / (1 - pi)), 'llm_log_rank': math.log1p(rank[i])},
                                  'emb': {'cos_e5_rest': cos}})
                rec = {'cutoff': c, 'split': split, 'user_id': u, 'P': P, 'lr_prefix': w['lr_prefix'],
                       'fill': w['fill'][:K], 'rel': rel, 'items': items}
                gz.write((json.dumps(rec) + '\n').encode('utf-8'))
                n_rows += len(items)
            meta['per_cutoff'][c]['labelled'] = n_lab
            print(c, split, 'warm', warm, 'labelled', n_lab, flush=True)
    meta['rows'] = n_rows
    Path(str(out).replace('.jsonl.gz', '_meta.json')).write_text(json.dumps(meta, indent=1), encoding='utf-8')
    print(json.dumps(meta, indent=1))


if __name__ == '__main__':
    main()
