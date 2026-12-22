#!/usr/bin/env python3
"""Work out which source files of a Lake package are library code.

usage: lean_libs.py <repo_root>    prints one include glob per line

Lake packages can sit anywhere under the repository root (for example `lean/`). For every
lakefile found, the `lean_lib` targets are read (name, srcDir, roots); libraries whose names
look like tests, examples, scripts, benchmarks or docs are skipped. Each remaining root `R`
contributes `<pkg>/<srcDir>/<R as a path>/*` and `<pkg>/<srcDir>/<R as a path>.lean`. If no
lakefile declares a usable library, every `.lean` file outside the usual non-library directories
is included.
"""
import os, re, sys, tomllib

SKIP_WORDS = {'test', 'tests', 'testing', 'example', 'examples', 'script', 'scripts', 'bench',
              'benchmark', 'benchmarks', 'doc', 'docs', 'archive', 'counterexamples', 'blueprint',
              'manual', 'scratch', 'demo', 'verso', 'tutorial', 'exercises', 'challenge',
              'solution', 'palomar', 'comparator', 'generated', 'blog', 'web', 'site', 'python'}


def skipped(name):
    """True if a library name or source directory looks like tests, examples, docs etc.

    Matches whole CamelCase or path words, so `MathEconLibTest` and `test/` are skipped but
    `TestingLowerBounds` is not (`Testing` alone would be: it is a test library name)."""
    words = re.findall(r'[A-Z]+(?![a-z])|[A-Z]?[a-z0-9]+', name)
    if words and words[0].lower() == 'testing' and len(words) > 1:
        words = words[1:]
    return any(w.lower() in SKIP_WORDS for w in words)


SKIP_DIRS = ('test', 'tests', 'Test', 'Tests', 'scripts', 'examples', 'Examples', 'docs',
             'blueprint', 'website', 'Archive', 'Counterexamples', 'bench', 'benchmarks')


def libs_toml(path):
    try:
        d = tomllib.load(open(path, 'rb'))
    except Exception:
        return []
    out = []
    for lib in d.get('lean_lib', []):
        name = str(lib.get('name', ''))
        roots = list(lib.get('roots') or [])
        roots += [re.sub(r'\.[+*]$', '', str(g)) for g in lib.get('globs') or []]
        out.append((name, lib.get('srcDir', '.'), [str(r) for r in roots] or [name]))
    return out


def libs_lean(path):
    text = open(path, encoding='utf-8', errors='replace').read()
    out = []
    for m in re.finditer(r'^\s*(?:@\[[^\]]*\]\s*)?lean_lib\s+«?([\w.]+)»?(.*?)(?=^\S|\Z)', text,
                         re.M | re.S):
        name, body = m.group(1), m.group(2)
        src = re.search(r'srcDir\s*:=\s*"([^"]*)"', body)
        roots = re.search(r'roots\s*:=\s*#\[(.*?)\]', body, re.S)
        globs = re.search(r'globs\s*:=\s*#\[(.*?)\]', body, re.S)
        rs = re.findall(r'`«?([\w.]+)»?', roots.group(1)) if roots else []
        rs += re.findall(r'`«?([\w.]+)»?', globs.group(1)) if globs else []
        if not roots and not globs:
            rs = [name]
        out.append((name, src.group(1) if src else '.', rs))
    return out


def globs(root):
    found = []
    for dp, dn, fn in os.walk(root):
        dn[:] = [d for d in dn if not d.startswith('.') and d != 'node_modules']
        pkg = os.path.relpath(dp, root)
        if any(skipped(part) for part in pkg.split(os.sep) if part != '.'):
            continue
        if 'lakefile.toml' in fn:
            libs = libs_toml(os.path.join(dp, 'lakefile.toml'))
        elif 'lakefile.lean' in fn:
            libs = libs_lean(os.path.join(dp, 'lakefile.lean'))
        else:
            continue
        for name, src, roots in libs:
            if skipped(name) or skipped(src):
                continue
            for r in roots:
                if skipped(r):
                    continue
                base = os.path.normpath(os.path.join(pkg, src, r.replace('.', '/')))
                found += [base + '/*', base + '.lean']
    if not found:
        found = ['*']
    return sorted(set(g[2:] if g.startswith('./') else g for g in found))


def excludes():
    return [f'{d}/*' for d in SKIP_DIRS] + [f'*/{d}/*' for d in SKIP_DIRS]


if __name__ == '__main__':
    print('\n'.join(globs(sys.argv[1])))
