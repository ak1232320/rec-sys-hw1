"""Final project (Starchenko): does a larger LLM make the fill better than the team's mE5 fill?

Same protocol and code as Kosychev's HW3 main experiment (hw-module-2-3/src/run_main.py, imported
unchanged): latest_buy prefix, fill score cos(profile, v) + lambda * log(1 + buyers), lambda per
space chosen on the three tune cutoffs, all claims on the six test cutoffs, paired differences on
labelled user-windows with a customer bootstrap. Only the vector spaces are new:

  e5    mE5-base, original text (the HW2 Kaggle vectors)           team's final fill = the twin
  llm   Qwen3-Embedding-0.6B, original text (HW2)                    Kosychev's LLM fill
  q8    Qwen3-Embedding-8B, original text                            bigger LLM encoder
  e5x   mE5-base, original text + Qwen3-32B description              LLM enrichment, same encoder
  e5s   mE5-base, original text + description of ANOTHER asset       ablation: content vs length
  q8x   Qwen3-Embedding-8B, enriched text                            both
  blb   BLaIR-roberta-base, original text                            recommendation-specific encoder
  bll   BLaIR-roberta-large, original text                           (Hou et al. 2024, Amazon Reviews
  bllx  BLaIR-roberta-large, enriched text                            2023; server/embed_blair.py)
  blftL BLaIR-large fine-tuned on FAR-Trans co-purchase pairs        domain-adapted RecSys LLM encoder
  blftB BLaIR-base, same fine-tune                                   (server/train_blair.py, pairs < 2020-07-01)
  cooc  PPMI co-purchase rows of the same pairs (no text, no model)  classical twin of the fine-tune
  e5ft  mE5-base, same fine-tune (server/train_emb_ft.py)            is it the fine-tune or the model?
  q8ft  Qwen3-Embedding-8B, same fine-tune with LoRA                 large LLM encoder, domain-adapted

The LR prefix is then combined with each fill by the exact additivity used in team3.py.
Run (from the repository root): python final-project/starchenko/eval_llm_fill.py [ROWS_OUT.jsonl.gz]
(the optional argument writes the per-window test values used by combine_final.py)
"""
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
REPO = S.parent.parent
sys.path.insert(0, str(REPO / 'hw-module-2-2' / 'src'))
sys.path.insert(0, str(REPO / 'hw-module-2-3' / 'src'))
import run_main as rm  # noqa: E402  (Kosychev's HW3 code, unchanged)
from common import TEXTS_FILE  # noqa: E402
from common3 import DEMO_USERS, DEV_CUTOFFS, HW2_EMBED_DIR, TEST_CUTOFFS  # noqa: E402
from embeddings import load_tables, vectors_for  # noqa: E402
from fill import DenseSpace  # noqa: E402

EMB = S / 'embeddings'
PILOT = REPO / 'hw-module-2-1' / 'experiments' / 'starchenko' / 'pilot_prefix_lr.json'
NEW = {'q8': 'q8_orig', 'e5x': 'e5_enr', 'e5s': 'e5_shuf', 'q8x': 'q8_enr'}
BLAIR = {'blb': 'blb_orig', 'bll': 'bll_orig', 'bllx': 'bll_enr'}
# fine-tuned BLaIR (embedded from the same asset_texts.json, sha256 2effcc3d...) and the co-purchase
# twin (build_blair_pairs.py, rows in the exported text order by construction)
TUNED = {'blftL': 'blftL_orig', 'blftB': 'blftB_orig', 'cooc': 'cooc_orig',
         'e5ft': 'e5ft_orig', 'q8ft': 'q8ft_orig'}
SPACES = ('e5', 'llm', 'q8', 'e5x', 'e5s', 'q8x', 'blb', 'bll', 'bllx', 'blftL', 'blftB', 'cooc',
          'e5ft', 'q8ft')
ARMS = ('pop_fill',) + tuple(f'{s}_blend' for s in SPACES)
PAIRS = (('e5x_blend', 'e5_blend'), ('q8_blend', 'e5_blend'), ('q8x_blend', 'e5_blend'),
         ('q8x_blend', 'q8_blend'), ('e5x_blend', 'e5s_blend'), ('q8x_blend', 'e5x_blend'),
         ('llm_blend', 'e5_blend'),
         ('blb_blend', 'e5_blend'), ('bll_blend', 'e5_blend'), ('bllx_blend', 'e5_blend'),
         ('bllx_blend', 'bll_blend'),
         ('blftL_blend', 'e5_blend'), ('blftB_blend', 'e5_blend'), ('cooc_blend', 'e5_blend'),
         ('blftL_blend', 'bll_blend'), ('blftB_blend', 'blb_blend'),
         ('blftL_blend', 'cooc_blend'), ('blftB_blend', 'cooc_blend'),
         ('e5ft_blend', 'e5_blend'), ('q8ft_blend', 'e5_blend'), ('q8ft_blend', 'q8_blend'),
         ('e5ft_blend', 'cooc_blend'), ('q8ft_blend', 'cooc_blend'), ('q8ft_blend', 'blftL_blend'),
         ('q8ft_blend', 'e5ft_blend'), ('e5ft_blend', 'blftL_blend'),
         ('e5ft_blend', 'pop_fill'), ('q8ft_blend', 'pop_fill'),
         ('e5_blend', 'pop_fill'), ('llm_blend', 'pop_fill'), ('q8_blend', 'pop_fill'),
         ('e5x_blend', 'pop_fill'), ('e5s_blend', 'pop_fill'), ('q8x_blend', 'pop_fill'),
         ('blb_blend', 'pop_fill'), ('bll_blend', 'pop_fill'), ('bllx_blend', 'pop_fill'),
         ('blftL_blend', 'pop_fill'), ('blftB_blend', 'pop_fill'), ('cooc_blend', 'pop_fill'))
TEXTS_SHA256 = '2effcc3d9d1ca6100eed1c5476d9c72a25f9141da314339d715f39ec9d26da6e'  # file used on the A100


def load_all_tables():
    hw2, _ = load_tables(HW2_EMBED_DIR)
    exported = [t['sha256'] for t in json.loads(TEXTS_FILE.read_text(encoding='utf-8'))['texts']]
    man = json.loads((EMB / 'manifest.json').read_text(encoding='utf-8'))
    if man['texts_sha256'] != exported:
        raise ValueError('new embeddings are not aligned with the exported asset texts')
    tables = {'e5': hw2['e5_fill'], 'llm': hw2['llm_fill']}
    for space, key in NEW.items():
        tables[space] = dict(zip(exported, np.load(EMB / f'{key}.npy')))
    man_b = json.loads((EMB / 'manifest_blair.json').read_text(encoding='utf-8'))
    if man_b['texts_sha256'] != exported or man_b['enriched_sha256'] != man['enriched_sha256']:
        raise ValueError('BLaIR embeddings are not aligned with the exported / enriched texts')
    for space, key in BLAIR.items():
        tables[space] = dict(zip(exported, np.load(EMB / f'{key}.npy')))
    if hashlib.sha256(TEXTS_FILE.read_bytes()).hexdigest() != TEXTS_SHA256:
        raise ValueError('asset_texts.json differs from the file the fine-tuned BLaIR was embedded from')
    for space, key in TUNED.items():
        M = np.load(EMB / f'{key}.npy')
        if M.shape[0] != len(exported):
            raise ValueError(f'{key}: {M.shape[0]} rows for {len(exported)} texts')
        tables[space] = dict(zip(exported, M))
    # sanity: mE5 recomputed on the A100 must equal the team's Kaggle vectors
    e5_server = dict(zip(exported, np.load(EMB / 'e5_orig.npy')))
    gap = max(float(np.abs(e5_server[k] - hw2['e5_fill'][k]).max()) for k in exported)
    cos_min = min(float(e5_server[k] @ hw2['e5_fill'][k]) for k in exported)
    return tables, {'e5_server_vs_kaggle_max_abs_diff': gap, 'e5_server_vs_kaggle_min_cosine': cos_min}


def build_spaces(cutoff_assets, ids, tables, _shuffled, _encoder, _generations):
    spaces = {}
    for name in SPACES:
        space = DenseSpace(vectors_for(cutoff_assets, tables[name]))
        if space.ids != ids:
            raise AssertionError('row order')
        spaces[name] = space.matrix
    return spaces, None, None


def main():
    started = time.perf_counter()
    rm.SPACES, rm.ARMS_FILL, rm.PAIRS, rm.build_spaces = SPACES, ARMS, PAIRS, build_spaces
    starter = rm.load_starter()
    tables, sanity = load_all_tables()
    print('sanity', sanity, flush=True)
    blocks, rows = [], []
    for cutoff in DEV_CUTOFFS:
        block, cut_rows, _ = rm.run_cutoff(starter, None, cutoff, tables, None, None)
        blocks.append(block)
        rows.extend(cut_rows)
        print(cutoff, block['warm_users'], block['labelled_users'], block['preparation_seconds'], flush=True)
    curves, chosen = rm.choose_lambdas(blocks, rows)
    lam_index = {f'{s}_blend': k for s, k in chosen.items()}
    arms = list(rm.BASELINES) + list(ARMS)
    summary = rm.summarise(blocks, rows, lam_index, arms)

    # LR prefix + each fill on the test cutoffs (team3.py additivity, checked against pop_fill)
    pilot = {b['cutoff']: b for b in json.loads(PILOT.read_text(encoding='utf-8'))['per_cutoff']}
    per = summary['test']['per_cutoff']
    warm = {b['cutoff']: b for b in blocks}
    team = {}
    for f in ARMS:
        vals = []
        for c in TEST_CUTOFFS:
            his, b = pilot[c], warm[c]
            if his['labelled'] != b['labelled_users'] or abs(
                    his['ndcg_labelled']['repeat_first'] - per[c]['pop_fill']['labelled']) > 1e-12:
                raise SystemExit(f'{c}: LR pilot baseline differs from pop_fill')
            lab = his['ndcg_labelled']['lr_prefix'] + per[c][f]['labelled'] - per[c]['pop_fill']['labelled']
            vals.append(lab * b['labelled_users'] / b['warm_users'])
        team[f'lr_prefix+{f}'] = sum(vals) / len(vals)
    result = {'spaces': SPACES, 'new_embedding_keys': dict(NEW, **BLAIR, **TUNED), 'sanity': sanity,
              'lambda_star': {a: rm.LAMBDAS[k] for a, k in lam_index.items()},
              'lambda_curves_all_warm_macro': curves, 'arms': arms,
              'demo_100': rm.demo_table(rows, lam_index, arms, DEMO_USERS),
              'splits': summary, 'team_lr_prefix_macro_test_all_warm': team,
              'per_cutoff_blocks': blocks, 'seconds': round(time.perf_counter() - started, 1)}
    out = S / 'outputs'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'llm_fill_metrics.json').write_text(json.dumps(result, indent=1) + '\n', encoding='utf-8')
    if len(sys.argv) > 1:   # optional: per labelled test window, for combine_final.py
        with gzip.open(sys.argv[1], 'wt', encoding='utf-8') as fh:
            for r in rows:
                if r['cutoff'] in TEST_CUTOFFS:
                    vals = {a: rm.arm_value(r, a, lam_index) for a in ARMS}
                    fh.write(json.dumps({'cutoff': r['cutoff'], 'u': r['u'], **vals}) + '\n')
    lb = summary['test']['macro']['pop_fill']['all_warm']
    print('lambda*:', result['lambda_star'])
    for a in arms:
        m = summary['test']['macro'][a]
        print(f"  {a:<20} test all-warm {m['all_warm']:.5f} ({(m['all_warm'] / lb - 1) * 100:+.1f}%)"
              f"  labelled {m['labelled']:.4f}  with-new {m['with_new']:.4f}")
    for k, v in summary['test']['paired_labelled'].items():
        print(f"  {k:<24} {v['mean_diff']:+.4f} [{v['ci95_customer_bootstrap'][0]:+.4f}, "
              f"{v['ci95_customer_bootstrap'][1]:+.4f}]  better {v['better']} worse {v['worse']}")
    for k, v in team.items():
        print(f"  {k:<28} {v:.5f} ({(v / lb - 1) * 100:+.1f}%)")
    print(f'done in {result["seconds"]} s')


if __name__ == '__main__':
    main()
