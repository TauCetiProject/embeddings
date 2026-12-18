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
    base = os.path.join(root, 'TauCetiRoadmap')
    # Coverage markers, keyed by roadmap path. A parent's STATUS.md may carry markers for its
    # nested roadmaps (each names its roadmap); otherwise a marker belongs to its own directory.
    markers = {}
    for st in glob.glob(os.path.join(base, '**', 'STATUS.md'), recursive=True):
        for m in re.finditer(r'<!--tauceti-coverage:v1 (\{.*?\})-->', open(st).read()):
            j = json.loads(m.group(1))
            markers.setdefault(j.get('roadmap') or os.path.relpath(os.path.dirname(st), base),
                               {l['id']: l for l in j.get('layers', [])})
    # Roadmaps may be nested (OperatorTheory/SelfAdjointSpectralTheory); name them by path.
    for d in sorted(os.path.dirname(p) for p in glob.glob(os.path.join(base, '**', 'README.md'),
                                                        recursive=True)):
        name = os.path.relpath(d, base)
        readme = os.path.join(d, 'README.md')
        if not os.path.exists(readme):
            continue
        cov = markers.get(name, {})
        t = open(readme).read()
        # Content sections: "## Layer 3: ...", "## Layer A0: ...", "## Layer R02.1 ...",
        # "## Milestone 2 ...", "## Part B ...". Other "## " headings (Scope, Conventions,
        # References, ...) end a section.
        parts = re.split(r'^## ((?:Layer|Milestone|Part|Stage)\s+[^\s:]+?):?(?=[\s:])(.*)$', t,
                         flags=re.M)
        for i in range(1, len(parts), 3):
            lid, ltitle = parts[i], parts[i + 1].strip(': ').strip()
            body = re.split(r'^## ', parts[i + 2], flags=re.M)[0]
            subs = re.split(r'^### (.*)$', body, flags=re.M)
            units = [(subs[j].strip(), subs[j + 1]) for j in range(1, len(subs), 2)]
            units = [(a, b) for a, b in units if a not in ('Examples', 'Dependencies')]
            if not units:  # a section without subsections is one unit
                units = [(ltitle, body)]
            c = cov.get(lid, {})
            for sub, text in units:
                f.write(json.dumps(dict(kind='roadmap', roadmap=name, layer=lid, layer_title=ltitle,
                                        state=c.get('state', 'unassessed'),
                                        remaining=c.get('remaining', ''), sub=sub,
                                        text=f'{name} {lid}: {sub}\n' + text.strip()[:7000]),
                                   ensure_ascii=False) + '\n')
                n += 1
print(f'{n} roadmap units', file=sys.stderr)
