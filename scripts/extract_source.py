#!/usr/bin/env python3
"""Source-level declaration extractor for Lean 4 repositories (no build needed).

usage: extract_source.py <repo_root> <out.jsonl> [--include GLOB ...] [--exclude GLOB ...]

Emits one JSON object per declaration with: name (namespace-qualified, best effort), kind,
module (dotted path relative to the package root that contains the file), file (repo-relative),
start/end lines, doc (docstring), statement (header up to `:=`/`where`/`|`, whitespace-collapsed),
variables (active `variable` binders in scope). Also one object per module with kind "module"
and the module docstring. Private declarations and `example`s are skipped.
"""
import fnmatch, json, os, re, sys

KINDS = ('theorem', 'lemma', 'def', 'abbrev', 'structure', 'class', 'instance', 'inductive',
         'opaque', 'axiom', 'irreducible_def', 'class inductive')
MODS = r'(?:(?:private|protected|noncomputable|nonrec|partial|unsafe|public|meta|scoped|local)\s+)*'
ATTRS = r'(?:@\[(?:[^\[\]]|\[[^\]]*\])*\]\s*)*'
DECL = re.compile(r'^' + ATTRS + r'(' + MODS + r')(class\s+inductive|' +
                  '|'.join(k for k in KINDS if ' ' not in k) + r')\b[ \t]*([^\s:({\[⦃]*)', re.M)
SCOPE = re.compile(r'^(namespace|section|end|noncomputable\s+section|public\s+section)\b[ \t]*([^\s-]*)', re.M)
VAR = re.compile(r'^variable\b(.*?)(?=\n\S|\Z)', re.M | re.S)
COMMENT = re.compile(r'/-.*?-/|--[^\n]*', re.S)
STOP = re.compile(r':=|\bwhere\b|\n\s*\|\s|\n\s*\n|\n(?=@\[|/--|theorem |lemma |def |instance )')


def find_package_root(path, cache={}):
    d = os.path.dirname(path)
    while d and d != '/':
        if d in cache:
            return cache[d]
        if any(os.path.exists(os.path.join(d, f)) for f in ('lakefile.toml', 'lakefile.lean')):
            cache[os.path.dirname(path)] = d
            return d
        d = os.path.dirname(d)
    return None


def blank_comments(text):
    # Replace comments and docstrings by spaces (keep newlines so line numbers stay correct).
    return COMMENT.sub(lambda m: re.sub(r'[^\n]', ' ', m.group(0)), text)


def extract(text, module):
    out = []
    clean = blank_comments(text)
    mdoc = re.search(r'/-!\s*(.*?)-/', text, re.S)
    out.append(dict(kind='module', module=module, name=module,
                    doc=' '.join(mdoc.group(1).split())[:3000] if mdoc else ''))
    # Scope events: (pos, kind, name) for namespaces/sections/ends and variable commands.
    events = [(m.start(), 'scope', m.group(1).split()[-1], m.group(2)) for m in SCOPE.finditer(clean)]
    events += [(m.start(), 'var', ' '.join(m.group(1).split()), '') for m in VAR.finditer(clean)]
    events += [(m.start(), 'decl', m, '') for m in DECL.finditer(clean)]
    events.sort(key=lambda e: e[0])
    stack = []  # entries: [kind, name, vars]
    top_vars = []
    for pos, ev, a, b in events:
        if ev == 'scope':
            if a == 'end':
                if stack:
                    stack.pop()
            else:
                stack.append([a, b if a == 'namespace' else '', []])
            continue
        if ev == 'var':
            (stack[-1][2] if stack else top_vars).append(a)
            continue
        m = a
        mods, kind, name = m.group(1), m.group(2), m.group(3)
        kind = 'class inductive' if kind.startswith('class') and 'inductive' in kind else kind
        if 'private' in mods:
            continue
        line = clean.count('\n', 0, pos) + 1
        rest = clean[pos:pos + 4000]
        stop = STOP.search(rest, m.end() - pos)
        stmt = ' '.join(rest[:stop.start() if stop else 1500].split())
        # Docstring immediately preceding (possibly before attributes).
        pre = text[max(0, pos - 3000):pos].rstrip()
        doc = ''
        if pre.endswith('-/'):
            i = pre.rfind('/--')
            if i >= 0 and '-/' not in pre[i:-2]:
                doc = pre[i + 3:-2].strip()
        ns = '.'.join(n for k, n, _ in stack if k == 'namespace' and n)
        if name.startswith('_root_.'):
            full = name[len('_root_.'):]
        elif name:
            full = f'{ns}.{name}' if ns else name
        else:
            full = ''
        variables = ' '.join(top_vars + [v for _, _, vs in stack for v in vs])
        end = line + stmt.count('\n')
        out.append(dict(kind=kind, module=module, name=full, start=line, doc=doc[:2000],
                        statement=stmt[:2500], variables=variables[:1000]))
    return out


def main():
    root, outp = sys.argv[1], sys.argv[2]
    inc, exc, mode = [], ['*/.lake/*', '.lake/*'], None
    for a in sys.argv[3:]:
        if a in ('--include', '--exclude'):
            mode = a
        else:
            (inc if mode == '--include' else exc).append(a)
    n = 0
    with open(outp, 'w') as f:
        for dp, dn, fn in os.walk(root):
            dn[:] = [d for d in dn if d not in ('.lake', '.git', 'node_modules')]
            for fl in sorted(fn):
                if not fl.endswith('.lean'):
                    continue
                p = os.path.join(dp, fl)
                rel = os.path.relpath(p, root)
                if inc and not any(fnmatch.fnmatch(rel, g) for g in inc):
                    continue
                if any(fnmatch.fnmatch(rel, g) for g in exc):
                    continue
                pkg = find_package_root(p) or root
                module = os.path.relpath(p, pkg)[:-5].replace(os.sep, '.')
                try:
                    text = open(p, encoding='utf-8', errors='replace').read()
                except OSError:
                    continue
                for d in extract(text, module):
                    d['file'] = rel
                    f.write(json.dumps(d, ensure_ascii=False) + '\n')
                    n += 1
    print(f'{root}: {n} units', file=sys.stderr)


if __name__ == '__main__':
    main()
