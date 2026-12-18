#!/usr/bin/env python3
"""Render a migration_candidates.py JSON file as a compact Markdown digest for review.

usage: candidate_digest.py <candidates.json> <out.md> [max_modules]
"""
import json, sys

c = json.load(open(sys.argv[1]))
maxm = int(sys.argv[3]) if len(sys.argv) > 3 else 80
o = []
w = o.append
w(f"# Candidate digest: {c['lib']}\n")
w(f"{c['units']} units, {c['upstream_frac']:.0%} with an upstream declaration at cosine > 0.9.\n")
w("Upstream = Mathlib, TauCeti, cslib, cslib-frontier at v4.36.0. Cosine of the embedded "
  "declaration text (module, docstring, variables, header). Roughly: > 0.92 usually the same "
  "statement; 0.85 to 0.92 often a variant or generalisation; < 0.8 rarely related.\n")

w("## A. Modules by fraction of declarations with a close upstream match\n")
mods = sorted(c['modules'], key=lambda m: (-m['upstream_frac'], -m['units']))
for m in [m for m in mods if m['units']][:maxm]:
    w(f"### {m['module']} ({m['file']}): {m['units']} decls, {m['upstream_frac']:.0%} > 0.9, "
      f"mean nn {m['upstream_mean']:.2f}")
    for d in m['decls'][:6]:
        u = d['upstream'][0]
        w(f"- `{d['name']}` (l.{d['line']}) → {u['corpus'].split('/')[0]} `{u['name']}` "
          f"({u['module']}) cos {u['cos']}")
    w('')

same = [(m['module'], d) for m in c['modules'] for d in m['decls'] if d.get('same_name') and d.get('name')]
w(f"## A2. Declarations with the same full name upstream ({len(same)})\n")
for mod, d in same[:150]:
    u = d['same_name'][0]
    w(f"- `{d['name']}` (l.{d['line']}, {mod}) also in {u['corpus'].split('/')[0]} {u['module']}")
w('')

w("## B. Roadmap layers ranked for the whole library\n")
w("score is a hub-corrected similarity (CSLS); above about 0.25 usually related, the top of "
  "the list is most often right. state/remaining come from the roadmap's STATUS.md.\n")
for r in c['roadmap_layers'][:30]:
    w(f"- **{r['roadmap']} {r['layer']}** ({r['title']}) score {r['score']}, state "
      f"{r['state']}; modules: {', '.join(r['modules'][:5])}"
      + (f"; remaining: {r['remaining'][:160]}" if r['remaining'] else ''))
w('')

w("## C. Per-module best roadmap layers (modules with little upstream overlap)\n")
for m in sorted(c['modules'], key=lambda m: -m['roadmap'][0]['score'] if m['roadmap'] else 0)[:maxm]:
    if m['upstream_frac'] > 0.5 or not m['units']:
        continue
    top = '; '.join(f"{r['roadmap']} {r['layer']} {r['score']} [{', '.join(r['subsections'][:2])}]"
                    for r in m['roadmap'][:3])
    w(f"- {m['module']} ({m['units']}): {top}")
open(sys.argv[2], 'w').write('\n'.join(o) + '\n')
print(sys.argv[2], sum(len(x) for x in o), 'chars')
