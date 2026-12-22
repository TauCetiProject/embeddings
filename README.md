# Tau Ceti embeddings

Semantic embeddings of the declarations in Lean libraries, for finding where a piece of
mathematics already exists: duplicates across libraries, material that could be reused or
upstreamed, and gaps. The embeddings are published as the Hugging Face dataset
[`TauCetiProject/embeddings`](https://huggingface.co/datasets/TauCetiProject/embeddings); this
repository holds the pipeline that builds and updates it.

## Corpora

`corpora.json` lists what is indexed and how each corpus is versioned:

| Corpus | Source | Versions |
|---|---|---|
| `mathlib` | leanprover-community/mathlib4, `Mathlib/` | stable tags `vX.Y.Z` |
| `tauceti` | TauCetiProject/TauCeti, `TauCeti/` | stable tags |
| `tauceti-main` | TauCetiProject/TauCeti, `TauCeti/` | snapshots of `main` (TauCeti moves fast between tags) |
| `cslib` | leanprover/cslib, `Cslib/` | stable tags |
| `cslib-frontier` | cslib-community/cslib-frontier, `CslibFrontier/` | `release-vX.Y.Z` branches |
| `paperlib` | google-deepmind/formal-papers, `PaperLib/` | stable tags |
| `formal-papers-works` | google-deepmind/formal-papers-* (per-period repositories), `Papers/` | snapshots of `main` |
| `openai-math` | openai/math, `lean/OAI/` | snapshots of `main` |
| `cfsg` | AxiomMath/CFSG, `CFSG/` | snapshots of `main` |
| `stacks` | AxiomMath/Stacks, `StacksCore/`, `StacksFrontier/` | snapshots of `main` |
| community libraries (`group: community` in `corpora.json`) | small external Lean libraries on recent toolchains, indexed for migration reports: brownian-motion, combinatorial-games, coxeter, domain-theory, gibbs-measure, kolmogorov-extension4, matheconlib, matrix-cookbook, matroid, ray, real-closed-field, spectral-theorem, testing-lower-bounds, value-distribution | snapshots of `main` |

| ecosystem libraries | every library, foundation and organisation on the [Tau Ceti library ecosystem](https://taucetiproject.org/ecosystem.html) page not listed above (PhysLib, FLT, PrimeNumberTheoremAnd, Foundation, formal-conjectures, ...), read from [`ecosystem/libraries.json`](https://github.com/TauCetiProject/TauCetiWebsite/blob/main/ecosystem/libraries.json) at every run; a library whose code is split over several repositories (`parts`, e.g. hex) or an organisation (e.g. FormalFrontier) is one corpus | snapshots of `main` |

Snapshot corpora are re-taken when the default branch has moved, at most weekly. A library added
to the ecosystem page is indexed by the next run. For ecosystem libraries, the indexed directories
are the library targets of the repository's lakefiles (`scripts/lean_libs.py`); test, example,
script, documentation and benchmark targets are left out. Only openly licensed, non-archived
repositories are indexed.

## What is embedded

Declarations are extracted from source (`scripts/extract_source.py`); nothing is built. For each
`theorem`, `lemma`, `def`, `abbrev`, `structure`, `class`, `instance`, `inductive`, `opaque` and
`axiom` that is not `private`, the extractor records the namespace-qualified name, the docstring,
the `variable` binders in scope and the header up to `:=` or `where`. Each module also gets a row
with its module docstring. On TauCeti, 99.9% of extracted names match the compiled
environment; auto-generated declarations (`@[simps]` lemmas, structure projections) are not
seen.

The embedded text is the module name, then the docstring, then `variables …`, then the header,
truncated to 4000 characters. The model is `qwen/qwen3-embedding-8b` (via OpenRouter) at 1024
dimensions (Matryoshka truncation), L2-normalized, stored as float16.

## Dataset layout

```
index.json                                   corpora, versions, latest version
data/<corpus>/<version>/manifest.json        source commits, model, template, row count
data/<corpus>/<version>/part-NNNNN.parquet   rows: name, kind, module, file, start, doc,
                                             statement, variables, text_hash, embedding
```

`embedding` is a fixed-size list of 1024 float16 values. In DuckDB or pandas, cast to float32
first, e.g. `np.asarray(t.column("embedding").combine_chunks().values).reshape(-1, 1024).astype("float32")`.

## Querying

Queries must be embedded with the same model, prefixed with the instruction recorded in each
manifest (`query_instruction`). `scripts/query.py` does this and a brute-force cosine search:

```
hf download TauCetiProject/embeddings --repo-type dataset --include 'data/mathlib/v4.36.0/*' --include 'data/tauceti/v4.36.0/*' --local-dir .
OPENROUTER_API_KEY=... python scripts/query.py data mathlib/v4.36.0 tauceti/v4.36.0 -- "the fundamental group of the circle"
```

## Updating

`scripts/update.py` checks every corpus for a new version, and for each one clones it at that
version, extracts, embeds, writes Parquet shards and uploads them with an updated `index.json`.
Vectors are cached by `sha256(model | dimensions | template | text)`, and the cache is seeded
from the previous published version, so an update only pays for declarations whose text
changed.

The workflow `.github/workflows/update.yml` runs the updater weekly (Mondays 03:17 UTC) and on
demand, on the TauCeti infra fleet (`TauCetiInfra` runner group). It needs the repository
secrets `OPENROUTER_API_KEY` and `HF_TOKEN` (write access to the dataset).

## Migration candidates

Scripts for finding where an external library's material already exists or could go:

- `scripts/roadmap_units.py` splits TauCetiRoadmap READMEs into one unit per `### N.M`
  subsection, with the layer's coverage state from `STATUS.md`; `embed.py` embeds them
  (the text of a roadmap unit is used as is, truncated to 8000 characters).
- `scripts/migration_candidates.py` takes extracted library declarations (with a `lib` field),
  the roadmap units and published upstream versions, and writes per library: the nearest
  upstream declarations of each declaration, and the roadmap layers matching each module,
  scored with a hub-corrected similarity (CSLS) and aggregated over the top 5 units.
- `scripts/candidate_digest.py` renders that as a Markdown digest for review.

The candidates are not verified: high cosine can be a different statement, and about 70% of
top roadmap matches were right in a test on probability theory.

## License

The pipeline is Apache-2.0. Each corpus keeps the license of its source repository (all
Apache-2.0 or MIT); the dataset records the source commit of every version.
