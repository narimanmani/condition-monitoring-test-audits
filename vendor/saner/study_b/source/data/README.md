# Health-style corpus

This folder contains a cleaned, legally cautious health/nutrition corpus suitable
for the case-study system.

Files were derived from U.S. government nutrition guidance and NIH ODS fact
sheets. Source metadata is recorded in:

- `data/corpus_manifest.json`
- `data/SOURCES.md`

## Paper-oriented index-evolution snapshots

The repository now includes three reproducible corpus snapshots for the CDM
index-drift experiment:

- `data/corpus_v1/` — baseline snapshot that overlays the committed `data/docs/`
  corpus without modifications.
- `data/corpus_v2/` — overlays `data/docs/` and intentionally updates
  `vitamin_d_consumer.txt` and `magnesium_consumer.txt`.
- `data/corpus_v3/` — overlays `data/docs/` and intentionally updates
  `potassium_consumer.txt` and `vitamin_b12_consumer.txt`.

Each snapshot uses a `corpus_overlay.json` manifest so the experiment can keep a
stable base corpus while changing only the files needed to demonstrate index
and retriever drift.

You can replace or expand this corpus with your own documents and regenerate the
test suite by running:

```bash
python scripts/index_docs.py
python scripts/generate_tests.py
python scripts/expand_tests.py
python scripts/label_tests.py
```


