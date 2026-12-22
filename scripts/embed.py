#!/usr/bin/env python3
"""Embed extracted corpora (JSONL from extract_source.py) with a resumable content-hash cache.

usage: embed.py <cache.sqlite> <corpus.jsonl> [<corpus.jsonl> ...]

Vectors are cached in SQLite keyed by sha256(MODEL|DIMS|TEMPLATE|text), so re-running after an
interruption, or on a new version of a corpus, only embeds texts not seen before. Requests are
spread over several OpenRouter providers in parallel (each has its own rate limit); their
outputs agree to cosine >= 0.997.
"""
import hashlib, json, os, queue, random, sqlite3, sys, threading, time, urllib.request
import numpy as np

MODEL = 'qwen/qwen3-embedding-8b'
DIMS = 1024
TEMPLATE = 'src-v1'
BATCH = int(os.environ.get('BATCH', '64'))
PROVIDERS = os.environ.get('PROVIDERS', 'primeintellect,deepinfra,nebius').split(',')
WORKERS = int(os.environ.get('WORKERS_PER_PROVIDER', '12'))
KEY = os.environ['OPENROUTER_API_KEY']


def text(d):
    """Template src-v1: the string that is embedded for each unit."""
    if d['kind'] == 'roadmap':
        return d['text'][:8000]
    if d['kind'] == 'module':
        return (d['module'] + '\n' + d.get('doc', ''))[:4000]
    s = d['module'] + '\n'
    if d.get('doc'):
        s += d['doc'].strip() + '\n'
    if d.get('variables'):
        s += 'variables ' + d['variables'] + '\n'
    return (s + d['statement'])[:4000]


def key(t):
    return hashlib.sha256(f'{MODEL}|{DIMS}|{TEMPLATE}|{t}'.encode()).digest()


def main():
    db = sqlite3.connect(sys.argv[1], check_same_thread=False)
    db.execute('CREATE TABLE IF NOT EXISTS vec (h BLOB PRIMARY KEY, v BLOB)')
    db.execute('PRAGMA journal_mode=WAL')
    lock = threading.Lock()
    stats = {'done': 0, 'cost': 0.0, 'fail': 0}
    for path in sys.argv[2:]:
        todo = {}
        for line in open(path):
            t = text(json.loads(line))
            k = key(t)
            if k not in todo:
                todo[k] = t
        have = set()
        ks = list(todo)
        for i in range(0, len(ks), 30000):
            chunk = ks[i:i + 30000]
            q = 'SELECT h FROM vec WHERE h IN (%s)' % ','.join('?' * len(chunk))
            have.update(r[0] for r in db.execute(q, chunk))
        missing = [(k, todo[k]) for k in ks if k not in have]
        print(f'{path}: {len(todo)} unique texts, {len(have)} cached, {len(missing)} to embed',
              flush=True)
        if not missing:
            continue
        work = queue.Queue()
        for i in range(0, len(missing), BATCH):
            work.put(missing[i:i + BATCH])
        t0 = time.time()
        total = len(missing)
        stats['done'] = 0

        def worker(provider):
            while True:
                try:
                    batch = work.get_nowait()
                except queue.Empty:
                    return
                body = json.dumps({'model': MODEL, 'input': [t for _, t in batch], 'dimensions': DIMS,
                                   'provider': {'order': [provider], 'allow_fallbacks': True}}).encode()
                for attempt in range(30):
                    try:
                        req = urllib.request.Request(
                            'https://openrouter.ai/api/v1/embeddings', body,
                            {'Authorization': 'Bearer ' + KEY, 'Content-Type': 'application/json'})
                        d = json.load(urllib.request.urlopen(req, timeout=180))
                        E = np.array([x['embedding'] for x in sorted(d['data'], key=lambda x: x['index'])],
                                     dtype=np.float32)
                        assert E.shape == (len(batch), DIMS)
                        E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
                        rows = [(k, E[i].astype(np.float16).tobytes()) for i, (k, _) in enumerate(batch)]
                        with lock:
                            db.executemany('INSERT OR IGNORE INTO vec VALUES (?, ?)', rows)
                            stats['done'] += len(batch)
                            stats['cost'] += d.get('usage', {}).get('cost', 0) or 0
                        break
                    except Exception as e:
                        with lock:
                            stats['errors'] = stats.get('errors', 0) + 1
                            if stats['errors'] <= 5 or stats['errors'] % 100 == 0:
                                detail = getattr(e, 'read', lambda: b'')()[:200]
                                print(f'error {stats["errors"]} ({provider}): {e!r} {detail!r}',
                                      flush=True)
                        time.sleep(min(60, 2 ** min(attempt, 6)) * (0.5 + random.random()))
                else:
                    with lock:
                        stats['fail'] += len(batch)
                    print(f'giving up on a batch ({provider})', flush=True)

        threads = [threading.Thread(target=worker, args=(p,), daemon=True)
                   for p in PROVIDERS for _ in range(WORKERS)]
        for th in threads:
            th.start()
        while any(th.is_alive() for th in threads):
            time.sleep(60)
            with lock:
                db.commit()
                el = time.time() - t0
                rate = stats['done'] / el
                print(f'{os.path.basename(path)}: {stats["done"]}/{total} '
                      f'({rate:.0f}/s, eta {(total - stats["done"]) / max(rate, 1e-9) / 3600:.1f} h) '
                      f'${stats["cost"]:.2f} failed={stats["fail"]}', flush=True)
        db.commit()
    print('ALL DONE', f'${stats["cost"]:.2f}', flush=True)


if __name__ == '__main__':
    main()
