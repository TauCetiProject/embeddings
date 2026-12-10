#!/usr/bin/env python3
"""Semantic search over downloaded corpora.

usage: query.py <data_dir> <corpus/version> [<corpus/version> ...] -- "<query>" ["<query>" ...]
e.g.   query.py ./data mathlib/v4.36.0 tauceti/v4.36.0 -- "fundamental group of the circle"

Needs OPENROUTER_API_KEY: queries must be embedded with the same model as the corpus.
"""
import glob, json, os, sys, urllib.request
import numpy as np, pyarrow.parquet as pq

args = sys.argv[1:]
cut = args.index('--')
data, corpora, queries = args[0], args[1:cut], args[cut + 1:]
names, mods, mats, man = [], [], [], None
for cv in corpora:
    man = json.load(open(f'{data}/{cv}/manifest.json'))
    for f in sorted(glob.glob(f'{data}/{cv}/part-*.parquet')):
        t = pq.read_table(f, columns=['name', 'module', 'embedding'])
        names += t.column('name').to_pylist()
        mods += [f'{cv}:{m}' for m in t.column('module').to_pylist()]
        mats.append(np.asarray(t.column('embedding').combine_chunks().values).reshape(-1, man['dimensions']))
E = np.concatenate(mats).astype(np.float32)


def embed(q):
    body = json.dumps({'model': man['model'], 'dimensions': man['dimensions'],
                       'input': [man['query_instruction'].format(query=q)]}).encode()
    req = urllib.request.Request('https://openrouter.ai/api/v1/embeddings', body,
                                 {'Authorization': 'Bearer ' + os.environ['OPENROUTER_API_KEY'],
                                  'Content-Type': 'application/json'})
    v = np.array(json.load(urllib.request.urlopen(req))['data'][0]['embedding'], np.float32)
    return v / np.linalg.norm(v)


for q in queries:
    s = E @ embed(q)
    print('Q:', q)
    for i in np.argsort(-s)[:10]:
        print(f'  {s[i]:.3f}  {names[i] or "(module)"}  [{mods[i]}]')
