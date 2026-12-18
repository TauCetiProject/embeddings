#!/usr/bin/env python3
"""Candidate migration pairs for one or more external libraries.

usage: migration_candidates.py <libs.jsonl> <libs-cache.sqlite> <roadmap.jsonl> <roadmap-cache.sqlite>
                               <out_dir> <upstream parquet dir>...

<libs.jsonl> is extract_source.py output with an extra `lib` field per row (several libraries may
share one file; hubness statistics are computed over all of them). Each upstream directory is a
published `data/<corpus>/<version>` directory.

For every library writes <out_dir>/<lib with / replaced by __>.json with, per module:
  - the nearest upstream declarations of each library declaration (cosine),
  - the roadmap layers whose subsections best match the module (CSLS score, aggregated as the mean
    of the top M unit scores, with units that already have a close upstream match down-weighted),
and a library-level ranking of roadmap layers.
"""
import collections, glob, json, os, sqlite3, sys
import numpy as np, pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(__file__))
from embed import text, key, DIMS

K = 10        # neighbourhood size for hubness
M = 5         # units aggregated per (module, roadmap layer)
NN = 5        # upstream neighbours kept per declaration
DUP = 0.9     # upstream cosine above which a unit counts as already upstream


def load_jsonl(path, db_path):
    rows = [json.loads(l) for l in open(path)]
    db = sqlite3.connect(db_path)
    hs = [key(text(d)) for d in rows]
    found = {}
    for i in range(0, len(hs), 30000):
        ch = list(set(hs[i:i + 30000]))
        found.update(db.execute('SELECT h, v FROM vec WHERE h IN (%s)' % ','.join('?' * len(ch)), ch))
    keep = [i for i, h in enumerate(hs) if h in found]
    if len(keep) < len(rows):
        print(f'{path}: {len(rows) - len(keep)} rows without vectors skipped', file=sys.stderr)
    E = np.frombuffer(b''.join(found[hs[i]] for i in keep), dtype=np.float16).reshape(-1, DIMS)
    return [rows[i] for i in keep], E.astype(np.float32)


def load_upstream(dirs):
    meta, vecs = [], []
    for d in dirs:
        corpus = '/'.join(d.rstrip('/').split('/')[-2:])
        for p in sorted(glob.glob(os.path.join(d, 'part-*.parquet'))):
            t = pq.read_table(p, columns=['name', 'kind', 'module', 'statement', 'embedding'])
            vecs.append(np.asarray(t.column('embedding').combine_chunks().values)
                        .reshape(len(t), DIMS).astype(np.float32))
            for n, k, m, s in zip(*(t.column(c).to_pylist() for c in ('name', 'kind', 'module', 'statement'))):
                meta.append((corpus, n, k, m, (s or '')[:300]))
    return meta, np.concatenate(vecs)


def topk(Q, D, k, chunk=256):
    """Top-k cosine neighbours of each row of Q in D: (indices, sims), sorted descending."""
    from concurrent.futures import ThreadPoolExecutor
    I = np.empty((len(Q), k), dtype=np.int64)
    S = np.empty((len(Q), k), dtype=np.float32)

    def one(a):
        s = Q[a:a + chunk] @ D.T
        idx = np.argpartition(-s, k, axis=1)[:, :k]
        part = np.take_along_axis(s, idx, axis=1)
        o = np.argsort(-part, axis=1)
        I[a:a + chunk] = np.take_along_axis(idx, o, axis=1)
        S[a:a + chunk] = np.take_along_axis(part, o, axis=1)

    with ThreadPoolExecutor(16) as ex:
        list(ex.map(one, range(0, len(Q), chunk)))
    return I, S


def main():
    libs_path, libs_db, rm_path, rm_db, out = sys.argv[1:6]
    os.makedirs(out, exist_ok=True)
    L, EL = load_jsonl(libs_path, libs_db)
    R, ER = load_jsonl(rm_path, rm_db)
    U, EU = load_upstream(sys.argv[6:])
    print(f'{len(L)} library units, {len(R)} roadmap units, {len(U)} upstream units', file=sys.stderr)

    # Upstream declarations with the same full name (often missed by embeddings when the
    # variable headers differ).
    by_name = collections.defaultdict(list)
    for j, u in enumerate(U):
        if u[2] != 'module' and u[1]:  # anonymous instances have no name
            by_name[u[1]].append(j)
    # Nearest upstream declarations.
    UI, US = topk(EL, EU, max(NN, K))
    # Roadmap similarity with CSLS hub correction.
    S = EL @ ER.T
    rL = np.sort(S, axis=1)[:, -K:].mean(axis=1)
    rR = np.sort(S, axis=0)[-K:, :].mean(axis=0)
    C = 2 * S - rL[:, None] - rR[None, :]
    C -= np.where(US[:, 0] > DUP, 0.1, 0.0)[:, None]
    layer_of = [(r['roadmap'], r['layer']) for r in R]
    layers = sorted(set(layer_of))
    lidx = {l: i for i, l in enumerate(layers)}
    col_layer = np.array([lidx[l] for l in layer_of])
    # Best unit score per (library unit, layer), and the roadmap subsection achieving it.
    best = np.full((len(L), len(layers)), -9, dtype=np.float32)
    arg = np.zeros((len(L), len(layers)), dtype=np.int64)
    for j in range(len(R)):
        c = C[:, j]
        li = col_layer[j]
        better = c > best[:, li]
        best[better, li] = c[better]
        arg[better, li] = j
    linfo = {}
    for r in R:
        linfo[(r['roadmap'], r['layer'])] = dict(title=r['layer_title'], state=r['state'],
                                                 remaining=r['remaining'][:300])

    by_lib = collections.defaultdict(list)
    for i, d in enumerate(L):
        by_lib[d['lib']].append(i)
    for lib, idx in by_lib.items():
        mods = collections.defaultdict(list)
        for i in idx:
            mods[L[i]['module']].append(i)
        modules = []
        for mod, ii in sorted(mods.items()):
            ii = np.array(ii)
            decl = [i for i in ii if L[i]['kind'] != 'module']
            sc = np.sort(best[ii], axis=0)[-M:].mean(axis=0) if len(ii) else None
            top_layers = np.argsort(-sc)[:5]
            modules.append(dict(
                module=mod, file=L[ii[0]]['file'], units=len(decl),
                upstream_frac=float(np.mean([US[i, 0] > DUP for i in decl])) if decl else 0.0,
                upstream_mean=float(np.mean([US[i, 0] for i in decl])) if decl else 0.0,
                decls=[dict(name=L[i].get('name'), kind=L[i]['kind'], line=L[i].get('start'),
                            statement=(L[i].get('statement') or '')[:300],
                            upstream=[dict(corpus=U[u][0], name=U[u][1], module=U[u][3],
                                           statement=U[u][4], cos=round(float(s), 3))
                                      for u, s in zip(UI[i, :NN], US[i, :NN])],
                            same_name=[dict(corpus=U[u][0], module=U[u][3], statement=U[u][4])
                                       for u in (by_name.get(L[i]['name'], []) if L[i].get('name') else [])[:3]])
                       for i in sorted(decl, key=lambda i: -US[i, 0])],
                roadmap=[dict(roadmap=layers[l][0], layer=layers[l][1], score=round(float(sc[l]), 3),
                              **linfo[layers[l]],
                              subsections=sorted({R[arg[i, l]]['sub'] for i in ii
                                                  if best[i, l] >= np.sort(best[ii, l])[-M:].min()}))
                         for l in top_layers]))
        # Library-level ranking of layers: mean of the top M module scores for that layer.
        lib_layers = collections.defaultdict(list)
        for m in modules:
            for r in m['roadmap']:
                lib_layers[(r['roadmap'], r['layer'])].append((r['score'], m['module']))
        ranking = sorted(
            [dict(roadmap=k[0], layer=k[1], **linfo[k],
                  score=round(float(np.mean(sorted(s for s, _ in v)[-M:])), 3),
                  modules=[m for _, m in sorted(v, reverse=True)[:8]])
             for k, v in lib_layers.items()], key=lambda x: -x['score'])
        doc = dict(lib=lib, units=len(idx), modules=modules, roadmap_layers=ranking[:60],
                   upstream_frac=float(np.mean([US[i, 0] > DUP for i in idx])))
        p = os.path.join(out, lib.replace('/', '__') + '.json')
        json.dump(doc, open(p, 'w'), indent=1, ensure_ascii=False)
        print(p, len(idx), f"{doc['upstream_frac']:.0%} with upstream cos > {DUP}", file=sys.stderr)


if __name__ == '__main__':
    main()
