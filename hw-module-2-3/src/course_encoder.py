"""Reproduce the provided LLM encoder (course far-trans-llm/encoder.py) on the HW2 100 users.

encoder.main() is followed step by step with the course's own functions (data_adapter.load,
source_text, paraphrase_prompt, generate_views, tfidf, combine_views, predict, save_results),
with one difference: the model call. The paraphrases were generated on Kaggle by the course's
unchanged runtime.LocalGenerator (kaggle/paraphrase.py); a replay generator returns them here,
so no model is loaded locally. The result is compared with the course's published HW2_RESULTS.

Run (from hw-module-2-3/):  python src/course_encoder.py     -> outputs/course_encoder/
"""
from __future__ import annotations

import argparse
import json
import shutil
import time

from common3 import COURSE, DATA, GEN_DIR, OUT, PROMPTS_FILE, load_course_encoder, text_sha

PUBLISHED = {'original_text_cbf': {'ndcg_at_10': 0.0235, 'ndcg_at_10_nonempty': 0.2140},
             'llmrec_encoder': {'ndcg_at_10': 0.0254, 'ndcg_at_10_nonempty': 0.2306},
             'popularity': {'ndcg_at_10': 0.0286, 'ndcg_at_10_nonempty': 0.2599},
             'cbf': {'ndcg_at_10': 0.0201, 'ndcg_at_10_nonempty': 0.1827},
             'latest_buy': {'ndcg_at_10': 0.0277, 'ndcg_at_10_nonempty': 0.2520},
             'latest_buy_or_sell': {'ndcg_at_10': 0.0271, 'ndcg_at_10_nonempty': 0.2464}}


class ReplayGenerator:
    """Returns the Kaggle generation for a prompt; same interface as runtime.LoggedGenerator."""

    def __init__(self, output_dir):
        rows = [json.loads(x) for x in (GEN_DIR / 'generations.jsonl').read_text(encoding='utf-8').splitlines() if x]
        self.by_sha = {r['sha256']: r for r in rows}
        self.kaggle = json.loads((GEN_DIR / 'manifest.json').read_text(encoding='utf-8'))
        self.output_dir = output_dir
        self.calls = 0

    @property
    def metadata(self):
        return dict(self.kaggle['generator_metadata'], replayed_from='kaggle/output/generations.jsonl',
                    kaggle_environment=self.kaggle['environment'], replayed_calls=self.calls)

    def generate(self, prompt, max_new_tokens=160):
        if max_new_tokens != self.kaggle['max_new_tokens']:
            raise ValueError('max_new_tokens differs from the Kaggle run')
        self.calls += 1
        r = self.by_sha[text_sha(prompt)]
        return {k: r[k] for k in ('text', 'input_tokens', 'output_tokens', 'seconds')}


def echo_stats():
    """How often the 'paraphrase' just repeats the source JSON (all 736 prompts, nine cutoffs)."""
    import re
    prompts = json.loads(PROMPTS_FILE.read_text(encoding='utf-8'))['prompts']
    gens = {json.loads(x)['sha256']: json.loads(x)['text'].strip()
            for x in (GEN_DIR / 'generations.jsonl').read_text(encoding='utf-8').splitlines() if x}
    identical, jaccard = 0, []
    for p in prompts:
        source = p['prompt'].split('Source: ', 1)[1]
        gen = gens[p['sha256']]
        identical += gen == source
        a, b = set(re.findall(r'\w+', source.casefold())), set(re.findall(r'\w+', gen.casefold()))
        jaccard.append(len(a & b) / len(a | b))
    return {'prompts': len(prompts), 'identical_to_source_json': identical,
            'mean_token_jaccard_with_source': sum(jaccard) / len(jaccard)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    encoder = load_course_encoder()
    import data_adapter                                     # the course module, from its folder
    out = OUT / 'course_encoder'
    if out.exists():
        shutil.rmtree(out)
    args = argparse.Namespace(starter_dir=COURSE / 'far-trans', data_dir=DATA, output_dir=out,
                              cutoff='2021-06-01', horizon_days=30, max_users=100, candidate_count=50,
                              model='Qwen/Qwen3-1.7B', revision='70d244cc86ccca08cf5af4e1e306ecf908b1ad5e',
                              device='cuda', allow_download=False, on_invalid='fallback')
    bundle = data_adapter.load(args)
    _, assets, history, _, contexts, _, _, pop, manifest = bundle
    out.mkdir(parents=True)
    started = time.perf_counter()
    eligible = sorted({i for c in contexts.values() for i in c['eligible_asset_ids']})
    documents = {i: encoder.source_text(assets[i]) for i in eligible}
    with (out / 'encoder_prompts.jsonl').open('w', encoding='utf-8') as stream:
        for i, text in documents.items():
            stream.write(json.dumps({'asset_id': i, 'prompt': encoder.paraphrase_prompt(text)},
                                    ensure_ascii=False) + '\n')
    preparation_seconds = time.perf_counter() - started
    generator = ReplayGenerator(out)
    generated, failures = encoder.generate_views(documents, generator, args.on_invalid)
    started = time.perf_counter()
    original = encoder.tfidf(documents)
    combined = encoder.combine_views(original, encoder.tfidf(generated))
    feature_seconds = time.perf_counter() - started
    started = time.perf_counter()
    predictions = encoder.predict(contexts, history, original, combined, pop)
    scoring_seconds = time.perf_counter() - started
    kaggle = generator.kaggle
    metadata = dict(generator.metadata, preparation_seconds=preparation_seconds,
                    backend_load_seconds_kaggle=kaggle['load_seconds'],
                    inference_seconds_kaggle_all_736_prompts=kaggle['generation_seconds'],
                    kaggle_seconds_per_prompt=kaggle['seconds_per_prompt'],
                    feature_seconds=feature_seconds, scoring_seconds=scoring_seconds,
                    asset_count=len(documents), adapter='raw-count smoothed-IDF TF-IDF',
                    adaptation_limits='No trained MLP or paper text encoder; not a reproduction',
                    generated_facts_validated=False, invalid_policy=args.on_invalid)
    data_adapter.save_results(args, bundle, predictions, failures, 'llmrec_encoder', metadata)
    metrics = json.loads((out / 'metrics.json').read_text(encoding='utf-8'))
    compare = {m: {'ours': {k: metrics[m][k] for k in ('ndcg_at_10', 'ndcg_at_10_nonempty')},
                   'published': PUBLISHED[m],
                   'equal_at_4_decimals': all(round(metrics[m][k], 4) == PUBLISHED[m][k] for k in PUBLISHED[m])}
               for m in PUBLISHED}
    report = {'assets': len(documents), 'paraphrase_fallbacks': len(failures),
              'paraphrase_echo_all_prompts': echo_stats(),
              'published_source': 'course/far-trans-llm/HW2_RESULTS.md (RTX 5070 Ti, bfloat16)',
              'kaggle_gpu': kaggle['environment'].get('gpu'), 'comparison': compare}
    (out / 'reproduction.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
