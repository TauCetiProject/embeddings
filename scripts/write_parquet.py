#!/usr/bin/env python3
"""Write publishable Parquet shards for one corpus version from the extracted JSONL and the cache.

usage: write_parquet.py <cache.sqlite> <corpus.jsonl> <out_dir> <manifest_extra.json>

Output: <out_dir>/part-NNNNN.parquet (float16 embeddings, ROWS rows per part) and manifest.json.
"""
import json, os, sqlite3, sys, datetime
import numpy as np, pyarrow as pa, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(__file__))
from embed import text, key, MODEL, DIMS, TEMPLATE

ROWS = int(os.environ.get('ROWS', '250000'))
COLS = ('name', 'kind', 'module', 'file', 'start', 'doc', 'statement', 'variables')


def main():
    db = sqlite3.connect(sys.argv[1])
    src, out = sys.argv[2], sys.argv[3]
    extra = json.load(open(sys.argv[4]))
    os.makedirs(out, exist_ok=True)
    part, buf, total = 0, [], 0

    def flush():
        nonlocal part, buf, total
        if not buf:
            return
        hs = [key(text(d)) for d in buf]
        found = {}
        for i in range(0, len(hs), 30000):
            ch = list(set(hs[i:i + 30000]))
            q = 'SELECT h, v FROM vec WHERE h IN (%s)' % ','.join('?' * len(ch))
            found.update(db.execute(q, ch))
        missing = sum(h not in found for h in hs)
        if missing:
            raise SystemExit(f'{missing} rows have no cached vector; run embed.py first')
        vec = np.frombuffer(b''.join(found[h] for h in hs), dtype=np.float16)
        cols = {c: [d.get(c) for d in buf] for c in COLS}
        cols['text_hash'] = [h.hex() for h in hs]
        cols['embedding'] = pa.FixedSizeListArray.from_arrays(pa.array(vec, type=pa.float16()), DIMS)
        if 'repo' in buf[0]:
            cols['repo'] = [d['repo'] for d in buf]
        pq.write_table(pa.table(cols), f'{out}/part-{part:05d}.parquet', compression='zstd',
                       row_group_size=50000)
        total += len(buf)
        part += 1
        buf = []

    for line in open(src):
        d = json.loads(line)
        if extra.get('repo_from_path'):
            d['repo'] = d['file'].split('/', 1)[0]
        buf.append(d)
        if len(buf) >= ROWS:
            flush()
    flush()
    man = {**{k: v for k, v in extra.items() if k != 'repo_from_path'},
           'rows': total, 'parts': part,
           'model': MODEL, 'dimensions': DIMS, 'normalized': True, 'dtype': 'float16',
           'template': TEMPLATE,
           'embedded_text': 'module line, then docstring (if any), then "variables <binders>" '
                            '(if any), then the declaration header up to := / where; truncated to '
                            '4000 characters. Module rows: module name and module docstring.',
           'query_instruction': 'Instruct: Given a mathematical statement or concept, retrieve '
                                'Lean declarations that state or define it\nQuery: {query}',
           'extraction': 'source-level (scripts/extract_source.py); no build',
           'generated': datetime.date.today().isoformat()}
    json.dump(man, open(f'{out}/manifest.json', 'w'), indent=1)
    print(out, total, 'rows', part, 'parts', flush=True)


if __name__ == '__main__':
    main()
