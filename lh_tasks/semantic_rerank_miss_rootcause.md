# LHH Task: Semantic rerank MISS root cause audit

Workspace:
AI-Search-LH-LHH-run-auto

Cíl:
Analyzovat 6 acceptance případů, kde gold dokument nebyl nalezen v top20 po optimalizaci SEMANTIC_RERANK_MULTIPLIER=0.0.

Cases:
- nds-doc-05
- nds-qa-07
- nds-qa-08
- nds-status-03
- nds-cm-01
- nds-adv-01

Pro každý případ zjisti:

1. Existuje očekávaný dokument v indexu?
2. Kolik relevantních chunků existuje?
3. Nejlepší pozice:
   - FTS/BM25
   - vector search
   - RRF
4. Kde vzniká chyba:
   - ingestion
   - chunking
   - query understanding
   - retrieval pool
   - gold chyba

Výstup:
benchmark/runs/lhh_semantic_rerank_miss_rootcause_report.md

Tabulka:
case | gold exists | best rank | failure class | recommendation

Pravidla:
- pouze read-only analýza
- neměnit produkční kód
- nevytvářet commit
