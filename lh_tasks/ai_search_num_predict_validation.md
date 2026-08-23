# LHH TASK: AI Search num_predict validation experiment

## Kontext projektu

Projekt:
AI-Search-LH-overnight

Architektura:
- Python + Streamlit
- Retrieval: SQLite FTS5 + LanceDB + hybrid RRF
- Embeddings: BGE-M3
- LLM backend: Ollama

Modely:
- qwen3:8b DEFAULT_MODEL
- qwen3:14b COMPLEX_MODEL

Existující audit:
benchmark/runs/lhh_answer_latency_rootcause_report.md

Root cause:
LLM generování je dominantní zdroj latence.

Podezření:
CONCISE_JSON_NUM_PREDICT je příliš vysoký.

Aktuální hodnoty:
- CONCISE_JSON_NUM_PREDICT = 768
- OLLAMA_NUM_PREDICT = 2048


# Cíl

Experimentálně ověř:

A) CONCISE_JSON_NUM_PREDICT=768

B) CONCISE_JSON_NUM_PREDICT=512

C) CONCISE_JSON_NUM_PREDICT=384


# Omezení

NESMÍŠ:

- měnit retrieval
- měnit index
- měnit embedding model
- měnit routing
- měnit produkční logiku
- mazat benchmarky
- dělat git reset
- instalovat nové modely

Pouze diagnostika a experimentální ověření.

Používej pouze jednu inference současně.

Mac:
M3 Pro 18 GB RAM.


# ROUND 1

Audit současného stavu:

Zjisti:
- kde se používá CONCISE_JSON_NUM_PREDICT
- kde se používá OLLAMA_NUM_PREDICT
- jaké cesty odpovědi používají jednotlivé limity
- dostupné acceptance datasety


# ROUND 2

Baseline:

Ověř současné nastavení:

CONCISE_JSON_NUM_PREDICT=768


Změř:

- čas odpovědi
- generation time
- tokeny pokud dostupné
- JSON validitu
- kvalitu odpovědi


# ROUND 3

Experiment:

CONCISE_JSON_NUM_PREDICT=512


Porovnej:

- rychlost
- kvalitu
- JSON chyby
- fallback použití


# ROUND 4

Experiment:

CONCISE_JSON_NUM_PREDICT=384


Stejné metriky.


# ROUND 5

Vyhodnocení:

Vytvoř tabulku:

| nastavení | čas | kvalita | JSON chyby | doporučení |
|---|---|---|---|---|


# Výstup

Vytvoř:

benchmark/runs/lhh_num_predict_validation_report.md


Report musí obsahovat:

1. Executive summary
2. Současný stav
3. Naměřené výsledky
4. Porovnání variant
5. Doporučené nastavení
6. Implementační plán

Nic neimplementuj bez potvrzení.


Po dokončení napiš:

"LHH experiment dokončen. Výsledek je v reportu."
