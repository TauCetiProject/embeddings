#!/usr/bin/env python3
"""Bring the published dataset up to date with corpora.json.

usage: update.py [--dry-run] [--only CORPUS ...]

For each corpus, determine its newest version under its policy; if that version is not yet in the
published index.json, clone the source at that version, extract declarations, embed only texts
that are not already cached, write Parquet shards and upload them, then update index.json.

State lives in the dataset itself: the cache is seeded from the `text_hash` and `embedding`
columns of the corpus's latest published version (one part at a time, only vectors still needed), so a fresh machine or CI runner only pays for
declarations whose text changed. Needs: git, hf (logged in, write access),
OPENROUTER_API_KEY, python with numpy and pyarrow.
"""
import datetime, fnmatch, shutil, glob, json, os, re, sqlite3, subprocess, sys, tempfile, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATASET = os.environ.get('DATASET', 'TauCetiProject/embeddings')
WORK = os.environ.get('WORK', os.path.join(tempfile.gettempdir(), 'tauceti-embeddings-work'))
PY = sys.executable


def sh(*cmd, **kw):
    return subprocess.run(cmd, check=True, text=True, capture_output=True, **kw).stdout


def vkey(v):
    return tuple(int(x) for x in re.findall(r'\d+', v))


def remote_refs(repo):
    out = sh('git', 'ls-remote', f'https://github.com/{repo}')
    refs = {}
    for line in out.splitlines():
        sha, ref = line.split('\t')
        refs[ref] = sha
    return refs


def newest(repo, policy, pattern=None):
    refs = remote_refs(repo)
    if policy == 'tag':
        tags = [r[len('refs/tags/'):] for r in refs
                if re.fullmatch(r'refs/tags/v\d+\.\d+\.\d+', r)]
        if not tags:
            return None
        t = max(tags, key=vkey)
        return t, t, refs.get(f'refs/tags/{t}^{{}}', refs[f'refs/tags/{t}'])
    if policy == 'branch':
        bs = [r[len('refs/heads/'):] for r in refs
              if r.startswith('refs/heads/') and fnmatch.fnmatch(r[len('refs/heads/'):], pattern)]
        if not bs:
            return None
        b = max(bs, key=vkey)
        return b, b, refs[f'refs/heads/{b}']
    if policy == 'snapshot':
        sha = refs['HEAD']
        return f'main-{sha[:7]}', 'HEAD', sha
    raise ValueError(policy)


def org_repos(org):
    names, page = [], 1
    while True:
        req = urllib.request.Request(
            f'https://api.github.com/orgs/{org}/repos?per_page=100&page={page}&type=public',
            headers={'Accept': 'application/vnd.github+json',
                     **({'Authorization': 'Bearer ' + os.environ['GH_TOKEN']}
                        if os.environ.get('GH_TOKEN') else {})})
        batch = json.load(urllib.request.urlopen(req))
        if not batch:
            return names
        names += [r['name'] for r in batch]
        page += 1


def published_index():
    try:
        url = f'https://huggingface.co/datasets/{DATASET}/resolve/main/index.json'
        return json.load(urllib.request.urlopen(url))
    except Exception:
        return {'corpora': {}}


def clone(repo, ref, sha, dest):
    if not os.path.isdir(dest):
        sh('git', 'init', '-q', dest)
        sh('git', '-C', dest, 'fetch', '-q', '--depth', '1', f'https://github.com/{repo}', sha)
        sh('git', '-C', dest, 'checkout', '-q', 'FETCH_HEAD')


def needed_hashes(jsonl):
    sys.path.insert(0, HERE)
    from embed import text, key
    return {key(text(json.loads(line))) for line in open(jsonl)}


def seed_cache(db_path, corpus, version, parts, needed):
    """Copy vectors of a published version that the new version still needs into the cache.

    Parts are downloaded one at a time and deleted after use, so the peak extra disk use is one
    part (about 0.5 GB)."""
    import shutil
    import numpy as np, pyarrow.parquet as pq
    db = sqlite3.connect(db_path)
    db.execute('PRAGMA page_size = 8192')
    db.execute('CREATE TABLE IF NOT EXISTS vec (h BLOB PRIMARY KEY, v BLOB)')
    dl = os.path.join(WORK, 'seed-dl')
    reused = 0
    for i in range(parts):
        rel = f'data/{corpus}/{version}/part-{i:05d}.parquet'
        subprocess.run(['hf', 'download', DATASET, rel, '--repo-type', 'dataset',
                        '--local-dir', dl, '--format', 'quiet'], check=True,
                       stdout=subprocess.DEVNULL)
        t = pq.read_table(os.path.join(dl, rel), columns=['text_hash', 'embedding'])
        vec = np.asarray(t.column('embedding').combine_chunks().values).astype(np.float16)
        vec = vec.reshape(len(t), -1)
        rows = []
        for j, h in enumerate(t.column('text_hash').to_pylist()):
            b = bytes.fromhex(h)
            if b in needed:
                rows.append((b, vec[j].tobytes()))
        db.executemany('INSERT OR IGNORE INTO vec VALUES (?, ?)', rows)
        db.commit()
        reused += len(rows)
        shutil.rmtree(dl)
    print(f'{corpus}: reused {reused} vectors from {version}', flush=True)


def update_card(index):
    """Point the dataset card's per-corpus configs at the latest version of every corpus."""
    d = os.path.join(WORK, 'card')
    subprocess.run(['hf', 'download', DATASET, 'README.md', '--repo-type', 'dataset',
                    '--local-dir', d, '--format', 'quiet'], check=True, stdout=subprocess.DEVNULL)
    path = os.path.join(d, 'README.md')
    card = open(path).read()
    configs = ''.join(f'- config_name: {n}\n  data_files: "data/{n}/{e["latest"]}/part-*.parquet"\n'
                      for n, e in sorted(index['corpora'].items()))
    new = re.sub(r'(?ms)^configs:\n.*?(?=^[a-z_]+:|^---)', 'configs:\n' + configs, card, count=1)
    if new != card:
        open(path, 'w').write(new)
        subprocess.run(['hf', 'upload', DATASET, path, 'README.md', '--repo-type', 'dataset',
                        '--commit-message', 'card: point configs at latest versions'], check=True)
    shutil.rmtree(d)


def main():
    dry = '--dry-run' in sys.argv
    only = sys.argv[sys.argv.index('--only') + 1:] if '--only' in sys.argv else None
    cfg = {k: v for k, v in json.load(open(os.path.join(ROOT, 'corpora.json'))).items()
           if not k.startswith('_')}
    index = published_index()
    os.makedirs(WORK, exist_ok=True)
    cache = os.path.join(WORK, 'cache.sqlite')
    today = datetime.date.today()
    for name, c in cfg.items():
        if only and name not in only:
            continue
        pub = index['corpora'].get(name, {})
        last = pub.get('latest')
        if last and c['policy'] in ('snapshot', 'org-snapshot'):
            age = (today - datetime.date.fromisoformat(pub['versions'][last]['generated'])).days
            if age < c.get('min_days', 0):
                print(f'{name}: latest {last} is {age} days old; skipping')
                continue
        src = os.path.join(WORK, 'src', name)
        meta = {'corpus': name, 'include': c['include']}
        if c['policy'] == 'org-snapshot':
            repos = [r for r in org_repos(c['org']) if r.startswith(c['prefix'])]
            commits = {f"{c['org']}/{r}": remote_refs(f"{c['org']}/{r}")['HEAD'] for r in sorted(repos)}
            if pub and pub['versions'][last].get('commits') == commits:
                print(f'{name}: unchanged')
                continue
            version = f'main-{today.isoformat()}'
            meta.update(version=version, repo=f"{c['org']}/{c['prefix']}*", commits=commits,
                        repo_from_path=True)
        else:
            got = newest(c['repo'], c['policy'], c.get('pattern'))
            if not got:
                print(f'{name}: no version found')
                continue
            version, ref, sha = got
            if version in pub.get('versions', {}):
                print(f'{name}: {version} already published')
                continue
            meta.update(version=version, repo=c['repo'], ref=ref, commit=sha)
        print(f'{name}: new version {version}')
        if dry:
            continue
        if c['policy'] == 'org-snapshot':
            for repo, sha in meta['commits'].items():
                clone(repo, 'HEAD', sha, os.path.join(src, repo.split('/')[1]))
        else:
            clone(c['repo'], meta['ref'], meta['commit'], src)
        jsonl = os.path.join(WORK, f'{name}.jsonl')
        subprocess.run([PY, os.path.join(HERE, 'extract_source.py'), src, jsonl, '--include',
                        *c['include']], check=True)
        shutil.rmtree(src)  # sources are no longer needed once extracted
        if os.path.exists(cache):
            os.remove(cache)  # one cache per corpus keeps disk use bounded
        if last:
            seed_cache(cache, name, last, index['corpora'][name]['versions'][last]['parts'],
                       needed_hashes(jsonl))
        subprocess.run([PY, os.path.join(HERE, 'embed.py'), cache, jsonl], check=True)
        out = os.path.join(WORK, 'out', name, version)
        mpath = os.path.join(WORK, f'{name}.meta.json')
        json.dump(meta, open(mpath, 'w'))
        subprocess.run([PY, os.path.join(HERE, 'write_parquet.py'), cache, jsonl, out, mpath],
                       check=True)
        subprocess.run(['hf', 'upload', DATASET, out, f'data/{name}/{version}', '--repo-type',
                        'dataset', '--commit-message', f'Add {name} {version}'], check=True)
        man = json.load(open(os.path.join(out, 'manifest.json')))
        shutil.rmtree(out)
        os.remove(jsonl)
        os.remove(cache)
        entry = index['corpora'].setdefault(name, {'versions': {}})
        entry['versions'][version] = {k: man[k] for k in
                                      ('rows', 'parts', 'generated', 'commit', 'commits', 'ref') if k in man}
        entry['latest'] = version
        ipath = os.path.join(WORK, 'index.json')
        json.dump(index, open(ipath, 'w'), indent=1)
        subprocess.run(['hf', 'upload', DATASET, ipath, 'index.json', '--repo-type', 'dataset',
                        '--commit-message', f'index: {name} {version}'], check=True)
    if not dry:
        update_card(index)


if __name__ == '__main__':
    main()
