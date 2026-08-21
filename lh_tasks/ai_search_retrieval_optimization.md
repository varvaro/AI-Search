# Goal

Autonomně zlepšuj AI Search retrieval pipeline.

# Current context

Projekt:
AI-Search-LH-overnight

Workspace (absolutní cesta):
`/Users/miroslavvarvarovsky/Documents/AI-Search-LH-overnight`

Git (stav při přípravě tasku):
- branch: `lh/czech-query-hardening`
- HEAD: `904bda3`
- worktree of main AI Search checkout (ne upravuj main checkout mimo tento workspace)

Aktuální schopnosti:
- hybrid retrieval FTS5 + LanceDB
- embeddings BGE-M3
- reranking
- acceptance dataset
- retrieval regression
- pipeline tracing

Stabilní validační entrypointy (už v repu):
- `./scripts/run_lhh_regression.sh` → `python -m benchmark.run_retrieval_regression`
- `./scripts/run_lhh_acceptance.sh` → `python -m benchmark.acceptance_run_nds`
- `./scripts/run_lhh_night.sh` → nightly orchestrace + `summary.md`
- `./scripts/run_lhh_report.sh` → `benchmark/runs/nightly/latest_report.md`
- unit testy: `PYTHONPATH=. python -m pytest tests/ -q` (použij project/shared `.venv`)

# Objective

Najdi a implementuj zlepšení:

- snížení latency
- zachování nebo zlepšení recall
- zachování acceptance kvality
- odstranění známých bottlenecků

# Constraints

Nikdy:
- neměň ground truth dataset
- neupravuj testy jen kvůli průchodu
- nesnižuj kvalitu retrieval kvůli rychlosti
- neobcházej benchmarky

Další pevná omezení tohoto workspace:
- žádný `git push` / force-push / merge do main
- nezasahuj do produkční SQLite/LanceDB mimo read-only search
- neupravuj `benchmark/dataset/*.jsonl` ground truth
- neupravuj checked-in baseline jen proto, aby regression „prošla“ — baseline update jen po explicitním KEEP rozhodnutí a auditovaném důkazu

# Required loop

Každá iterace:

1. Manager:
- analyzuje stav
- vybere další experiment

2. Executor:
- provede změnu
- spustí relevantní testy

3. Auditor:
ověří:
- git diff
- test výsledky
- regression
- latency
- kvalitu

Pouze auditované změny jsou považovány za hotové.

# Evidence required

Každý krok musí obsahovat:

- změněné soubory
- důvod změny
- benchmark před
- benchmark po
- rozhodnutí KEEP / REVERT / NEXT

Doporučené měření latency / kvality v tomto repu:
- warm `run_pipeline_trace` / stage timings (`embedding_encode`, `fts_retrieval`, `vector_retrieval`, `reranker`, `search_all`, `diversification`)
- `./scripts/run_lhh_regression.sh` (HIT/MISS, rank, latency vs baseline)
- `./scripts/run_lhh_acceptance.sh` (NDS FAT; Ollama required)
- po nočním běhu: `./scripts/run_lhh_report.sh` → verdict KEEP / REVIEW / FAIL

# First investigation targets

Prověř:

1. embedding latency
2. retrieval pool velikosti
3. FTS/Lance balance
4. reranking bottlenecky
5. answer evidence kvalitu

Neimplementuj změny při tvorbě tohoto task souboru — task je zadání pro LongHorizon-Harness běh.

# Operating notes for harness roles

- Pracuj pouze uvnitř `--workspace` (tento overnight worktree).
- Preferuj minimální, měřitelné experimenty (jedna hypotéza → jedna změna → měření).
- Při REVERT vrať diff a zdůvodni.
- Při KEEP zapiš důkazy (příkazy + čísla) do run artefaktů / reportu.
- Neukončuj po prvním KEEP, pokud zbývají nevyřešené investigation targets a zbývá budget kol.
