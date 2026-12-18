#!/usr/bin/env python3
"""Split TauCetiRoadmap READMEs into embeddable units, one per `### N.M` subsection.

usage: roadmap_units.py <TauCetiRoadmap checkout> <out.jsonl>

Each unit records the roadmap, layer, the layer's state and "remaining" text from STATUS.md's
tauceti-coverage marker (unassessed when absent), the subsection title and its text.
"""
import glob, json, os, re, sys

root, outp = sys.argv[1], sys.argv[2]
n = 0
with open(outp, 'w') as f:
    for d in sorted(glob.glob(os.path.join(root, 'TauCetiRoadmap', '*', ''))):
        name = os.path.basename(d.rstrip('/'))
        readme = os.path.join(d, 'README.md')
        if not os.path.exists(readme):
            continue
        cov = {}
        st = os.path.join(d, 'STATUS.md')
        if os.path.exists(st):
            m = re.search(r'<!--tauceti-coverage:v1 (\{.*?\})-->', open(st).read())
            if m:
                cov = {l['id']: l for l in json.loads(m.group(1)).get('layers', [])}
        t = open(readme).read()
        parts = re.split(r'^## (Layer [0-9]+[A-Za-z]?)\b(.*)$', t, flags=re.M)
        for i in range(1, len(parts), 3):
            lid, ltitle = parts[i], parts[i + 1].strip(': ').strip()
            body = re.split(r'^## (?!Layer)', parts[i + 2], flags=re.M)[0]
            subs = re.split(r'^### (.*)$', body, flags=re.M)
            for j in range(1, len(subs), 2):
                sub = subs[j].strip()
                if sub in ('Examples', 'Dependencies'):
                    continue
                c = cov.get(lid, {})
                f.write(json.dumps(dict(kind='roadmap', roadmap=name, layer=lid, layer_title=ltitle,
                                        state=c.get('state', 'unassessed'),
                                        remaining=c.get('remaining', ''), sub=sub,
                                        text=f'{name} {lid}: {sub}\n' + subs[j + 1].strip()[:7000]),
                                   ensure_ascii=False) + '\n')
                n += 1
print(f'{n} roadmap units', file=sys.stderr)
