#!/usr/bin/env python3
"""Batch-split sensitivity check against a running llama-server on :8080 (FINDINGS.md, "Known issues").
Usage: python3 -I splitcheck.py <dir of OpenAI chat request bodies, 0*.json> <index K> <SPLIT token>

Forced-split test, no checkpoint restore: render request K, tokenize, then
A fresh full prefill | B prefill tokens[:SPLIT] (n_predict 0) then append the rest | C fresh again.
Greedy 16 tokens with top-20 logprobs; compare per position while the sampled tokens agree."""
import json, glob, sys, math, urllib.request
d, K, SPLIT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
U = 'http://127.0.0.1:8080'
def post(p, b):
    r = urllib.request.Request(U + p, data=json.dumps(b).encode(), headers={'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(r, timeout=1800))
fs = [f for f in sorted(glob.glob(d.rstrip('/') + '/0*.json')) if len(json.load(open(f)).get('messages', [])) >= 3]
b = json.load(open(fs[K]))
prompt = post('/apply-template', {k: b[k] for k in ('messages', 'tools', 'chat_template_kwargs') if k in b})['prompt']
toks = post('/tokenize', {'content': prompt, 'add_special': False, 'parse_special': True})['tokens']
print('prompt tokens', len(toks), flush=True)
def gen(t, cache):
    return post('/completion', {'prompt': t, 'n_predict': 16, 'temperature': 0, 'top_k': 1, 'n_probs': 20, 'cache_prompt': cache, 'samplers': ['top_k']})
def probs(r):
    return [{x['id']: x['logprob'] for x in p['top_logprobs']} | {'_tok': p['id']} for p in r['completion_probabilities']]
def cmp(label, a, b):
    pa, pb = probs(a), probs(b); worst = 0.0; kls = []; n = 0
    for x, y in zip(pa, pb):
        n += 1
        com = (set(x) & set(y)) - {'_tok'}
        worst = max(worst, max(abs(x[k] - y[k]) for k in com))
        fl = min(v for k, v in y.items() if k != '_tok')
        kls.append(sum(math.exp(v) * (v - y.get(k, fl)) for k, v in x.items() if k != '_tok'))
        if x['_tok'] != y['_tok']: break
    print(f"{label}: positions {n} | same tokens {'yes' if n == len(pa) and pa[-1]['_tok'] == pb[-1]['_tok'] else 'DIVERGE at ' + str(n)} | max|dlp| {worst:.4f} | max KL {max(kls):.2e} | cache_n {a['timings']['cache_n']}", flush=True)
A = gen(toks, False)
post('/completion', {'prompt': toks[:SPLIT], 'n_predict': 0, 'cache_prompt': True})
B = gen(toks, True)
C = gen(toks, False)
cmp('split vs fresh', B, A); cmp('fresh vs fresh', C, A)
