"""Summarise the LLM descriptions: length, refusals, and words that could carry post-2018 facts."""
import json, re, sys
from collections import Counter

rows = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8')]
meta = json.load(open(sys.argv[2]))
print({k: meta[k] for k in ('texts', 'model_load_seconds', 'generation_seconds', 'output_tokens_total',
                            'finish_reasons')}, meta['model'])
words = [len(r['description'].split()) for r in rows]
print('words mean', round(sum(words) / len(words), 1), 'max', max(words))
risky = re.compile(r'\b(19[89]\d|20[0-3]\d)\b|renam|formerly|acquir|merg|delist|bankrupt|took over|rebrand', re.I)
flag = [r for r in rows if risky.search(r['description'])]
unknown = [r for r in rows if re.search(r'not (recogni|familiar|known)|unknown issuer|no (specific )?information', r['description'], re.I)]
print('descriptions with a year or an event word:', len(flag))
for r in flag[:12]:
    print('  !', r['text'][:50], '->', r['description'][:160])
print('descriptions saying the issuer is not recognised:', len(unknown))
for name in ('MYTILINEOS', 'OPAP', 'DELOS', 'DHLOS', 'KORRES', 'JUMBO', 'AEGEAN', 'COCA', 'EUROBANK'):
    for r in rows:
        if name in r['text'].upper():
            print(' *', r['text'][:60], '->', r['description'])
            break
