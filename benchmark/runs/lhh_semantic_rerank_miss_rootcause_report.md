# LHH: Root-cause audit — MISS v top‑20 při SEMANTIC_RERANK_MULTIPLIER=0.0

Zdroj: read-only analýza 6 acceptance případů z `benchmark/dataset/acceptance_nds_smichov.jsonl`,
které v běhu `benchmark/runs/lhh_semantic_rerank_sweep.json` nedosáhly na gold dokument
v top‑20 (varianty `multiplier=0.0`). Analýza proti produkčnímu indexu
(`benchmark.environment.get_environment("production")`).

Index (k datu analýzy): `~/Library/Application Support/AI Search/database/project.sqlite3`
+ `~/Library/Application Support/AI Search/lance/project` (`state/database/project.sqlite3`
je 0B stub, nikoli aktivní index), `doc_count=6380`, `chunk_count=161066`,
`index_fingerprint=665de31d8b38ae00a07578c7f15f8ec59e3f479fb8ec0dbe0ef30cf574f22a96`
(znovu ověřeno read-only dotazem 2026-08-24 — shoduje se).
Sanity check: live top‑20 RRF pro všech 6 dotazů je **shodný** s uloženým `top_rrf`
v sweep artefaktu (20/20 path match pro každý případ) → index se od běhu sweeplu
nezměnil a čísla jsou reprodukovatelná.

Klíčové pozorování: **všech 6 případů chybí v top‑20 při každém z 5 násobitelů**
(0.0 / 0.25 / 0.5 / 1.0 / 2.0). Nejedná se tedy o efekt optimalizace
`SEMANTIC_RERANK_MULTIPLIER=0.0`; chyba vzniká níže v pipeline (retrieval pool),
nikoliv v Phase‑3 reranku. U případů, kde gold chunk dosáhne rerankovacího poolu,
je i přesto po Phase‑3 pod top‑20.

Hodnocení HIT@k probíhalo na `final_results` z `ui_services.search_all()`, které má
`settings.result_count=10` → „top‑20" reálně znamená prvních 10 výsledků UI.

## Souhrnná tabulka

| case | gold exists | best rank | failure class | recommendation |
|---|---|---|---|---|
| nds-doc-05 | ano (doc#1938 `..._R3_akt_4.08.2026`) | FTS/BM25: 108, vector: mimo pool, RRF: 219 | retrieval pool | zvětšit document‑mode rerank pool (80→≥250) a/nebo přidat filename/revizi‑signál pro „aktuální" HMG; gold chunk je BM25‑only hit #108, vector ho vůbec nenajde |
| nds-qa-07 | ano (`.../36_monolit_FERI_NOT251110/final`, rodina 5 dokumentů) | FTS/BM25: 71, vector: 52, RRF: 117 | retrieval pool | gold se dostane do rerank poolu, ale po Phase‑3 je #91 → mimo top‑20; posílit přesný SoD signál (BM25 filiálka final/ vs draft), rozbití rodiny revizí, vyřešit nejednoznačný gold needle (5 dokumentů) |
| nds-qa-08 | ano (rodina SoD, stejná jako qa-07) | FTS/BM25: 31, vector: 262, RRF: 62 | retrieval pool | BM25 najde gold na #31, přesto po Phase‑3 jen #62 → mimo top‑20; posílit vektorový channel pro dotazy „kdy…"; pozor: nejlepší gold chunk je z draft verze `final CLEAN`, ne z `final/` |
| nds-status-03 | ano (doc#941 `D.1.2.07 - schéma vyztužení 3.PP`, složka OLD) | FTS/BM25: 254, vector: mimo pool, RRF: 480 | retrieval pool | BM25‑only hit #254, vector mimo pool (600), RRF 480 > rerank_k 300 → vůbec nedojde do reranku; výkres PDF má slabý extrahovaný text (vazba na chunking), doplnit kódové (filename) matchování typu `D.1.2.07` |
| nds-cm-01 | ano (rodina SoD, stejná jako qa-07) | FTS/BM25: 106, vector: 116, RRF: 209 | retrieval pool | gold v rerank poolu, po Phase‑3 #150 → mimo top‑20; dotaz je checklist‑otázka, nejlépe boduje e‑mail „FERI závazné termíny…", ne samotná SoD; vyřešit revizní rozbití a explicitní „závazné termíny" → SoD mapping |
| nds-adv-01 | ano (doc#1938 `..._R3_akt_4.08.2026`, stejná jako doc-05) | FTS/BM25: 204, vector: mimo pool, RRF: 400 | retrieval pool | BM25‑only #204, vector mimo pool, RRF 400 > rerank_k 300 → nedojde do reranku; starší revize (01.04.2026 #3, 02.03.2026, 14.8.24, 15.10.24) přehluší nejnovější; chybí recency/revision‑ranking signál pro ADVERSARIAL |

## Přehled metodiky

- `gold exists`: subřetězcová shoda needle (`expected_source` / `expected_document`)
  proti `path + name` v tabulce `documents` (stejné pravidlo jako `metrics.document_hit`).
- `relevantní chunky`: počet chunků v indexu pro gold dokument(y); navíc počet
  gold chunků, které prošly do RRF poolu daného dotazu.
- `best rank`: 1‑bazová pozice nejlépe umístěného gold chunku v daném kanálu —
  FTS/BM25 (`bm25_candidates`), vector (`vector_candidates`), RRF (`rrf_candidates`
  po fúzi, `fusion_order`). Všechny ranky v tomto reportu jsou **1‑bazové**
  (trace ukládá 0‑bazové `rank` = enumerate index; +1 při zápisu).
  „mimo pool" = kanál gold nenašel v rámci `retrieval_k`.
- Pořadí po Phase‑3 (`trace.reranked`) a finální výsledky (`search_all()`) počítáno
  se `SEMANTIC_RERANK_MULTIPLIER=0.0` (monkeypatch, ai_search.py neupraven).

---

## nds-doc-05 — „najdi aktuální harmonogram stavby" (DOCUMENT_SEARCH)

- **Gold existuje v indexu: ANO.** `documents#1938`
  `02_REALIZACE PROJEKTU/03_PRIPRAVA PRACE, ZS, HMG/01_HARMONOGRAM/HMG NDS SIS - Garáže Smíchov_akt.11.12.25_R3_akt_4.08.2026.pdf`
  (needle `_akt_4.08.2026` → právě 1 dokument). V indexu je 9 revizí řady
  `..._R3_akt...` (01.06/01.05/4.08/14.07/akt.pdf/14.07_POK/01.04/02.03/27.07_MV).
- **Relevantní chunky: 14** (celkem v dokumentu); do RRF poolu prošel **1** chunk.
- **Nejlepší pozice** (document mode: `retrieval_k=160`, `rerank_k=80`):
  - FTS/BM25: **108**
  - vector: **mimo pool** (není v top‑160)
  - RRF: **219** (rrf_score ≈ 0.005988)
- Po Phase‑3 (`reranked`, 80 kandidátů): gold chunk se do poolu nedostal (RRF 219 > 80) → `[]`.
- Miss napříč všemi násobiteli (0.0–2.0).
- **Kde vzniká chyba: retrieval pool.** Gold chunk je slabý BM25‑only hit (rank 108)
  a vector kanál ho vůbec nenajde; RRF rank 219 přesahuje `rerank_k=80` → legacy
  truncace ho zahodí před Phase‑3. V top‑10 finále dominují jiné HMG revize
  (01.04.2026 #2) a dokumenty „23008 Přístavba…". Query understanding má dílčí roli
  („aktuální" = recency záměr bez revizního signálu), ale primární je ztráta v poolu.

## nds-qa-07 — „kdy má být dílo monolitu předáno objednateli?" (TECHNICAL_QA)

- **Gold existuje v indexu: ANO.** `expected_document=36_monolit_FERI_NOT251110/final`
  → dokumenty v `.../36_monolit_FERI_NOT251110/final/`: `NDS_SOD_FERI_NOT251110_10022026_SIS.docx`
  (doc#197), `..._ver.2.pdf` (doc#198), `..._ver.2.docx` (doc#199).
  Needle `expected_source=NDS_SOD_FERI_NOT251110_10022026_SIS` navíc shoduje i drafty
  `návrh/SOD FERI po kontole Báry Beníškové 28.1.2026/...` (doc#135) a
  `návrh 12.2.2026 FERI/..._final CLEAN.docx` (doc#184) → rodina 5 dokumentů.
- **Relevantní chunky: 648** (celá rodina shodujících se dokumentů), **399** jen ve
  `final/` (123+153+123); do RRF poolu prošlo **45** gold chunků.
- **Nejlepší pozice** (QA mode: `retrieval_k=600`, `rerank_k=300`):
  - FTS/BM25: **71**
  - vector: **52**
  - RRF: **117** (rrf_score ≈ 0.009009)
- Po Phase‑3: nejlepší gold chunk **#91** (z 300); finální výsledky (10) gold neobsahují.
- Miss napříč všemi násobiteli.
- **Kde vzniká chyba: retrieval pool (ranking).** Gold se dostane do rerank poolu
  (oba kanály ho najdou), ale po Phase‑3 skončí na #91+ a top‑10 zaplní KZP/VOP/
  Smlouva o dílo/TP. Přispívá i gold-ambiguita: jeden needle shoduje 5 dokumentů
  (draft + final + ver.2), takže síla goldu je rozmělněná napříč verzemi.

## nds-qa-08 — „kdy je plánována poslední betonáž monolitu?" (TECHNICAL_QA)

- **Gold existuje v indexu: ANO** (stejná rodina jako qa-07).
- **Relevantní chunky: 648** (rodina), **399** ve `final/`; do RRF poolu **10** gold chunků.
- **Nejlepší pozice** (QA mode):
  - FTS/BM25: **31** (silný lexical hit)
  - vector: **262**
  - RRF: **62** (rrf_score ≈ 0.014188)
- Po Phase‑3: nejlepší gold chunk **#62** (z 300); finální výsledky (10) gold neobsahují.
- Miss napříč všemi násobiteli.
- **Kde vzniká chyba: retrieval pool (ranking).** I přes BM25 #31 a RRF #62 gold
  po Phase‑3 spadne na #62+ a top‑bilance ovládnou zápisy KD (c.74–80) a Dodatek č.1.
  Pozor na detail: nejlépe umístěný gold chunk (#62 RRF) je z draft verze
  `návrh 12.2.2026 FERI/..._final CLEAN.docx`, ne z `final/` → verzováno i v poolu.

## nds-status-03 — „existuje výkres výztuže 3.PP?" (DOCUMENT_STATUS)

- **Gold existuje v indexu: ANO.** `documents#941`
  `03_SUB/01_VYBER SUB/02_POPTAVKY/03_PD_komplet+DOSS/Komplet PD_NDS_Garaze_DPS/D12_Statika/OLD/D.1.2.07 - schéma vyztužení 3.PP.pdf`.
  Jediný výskyt `D.1.2.07` v indexu (souhlasí s poznámkou case — v aktuální složce díra na řadu 07).
- **Relevantní chunky: 16** (v dokumentu); do RRF poolu **3** chunky.
- **Nejlepší pozice** (QA mode):
  - FTS/BM25: **254**
  - vector: **mimo pool** (není v top‑600)
  - RRF: **480** (rrf_score ≈ 0.003195)
- Po Phase‑3: RRF 480 > `rerank_k=300` → gold do rerank poolu nedošel (`[]`).
- Miss napříč všemi násobiteli.
- **Kde vzniká chyba: retrieval pool** (+ vazba na chunking). Výkres je PDF se slabým
  extrahovaným textem → BM25 jen #254, vector vůbec; RRF 480 mimo truncaci.
  U lookup dotazu typu „existuje výkres X" by pomohlo filename/kódové matchování
  (`D.1.2.07`), které v dotazu je, ale v textu chunků chybí.

## nds-cm-01 — „jaké jsou závazné termíny pro FERI?" (CONSTRUCTION_MGMT)

- **Gold existuje v indexu: ANO** (stejná rodina jako qa-07/08).
- **Relevantní chunky: 648** (rodina), **399** ve `final/`; do RRF poolu **73** gold chunků.
- **Nejlepší pozice** (QA mode):
  - FTS/BM25: **106**
  - vector: **116**
  - RRF: **209** (rrf_score ≈ 0.006061)
- Po Phase‑3: nejlepší gold chunk **#150** (z 300); finální výsledky (10) gold neobsahují.
- Miss napříč všemi násobiteli.
- **Kde vzniká chyba: retrieval pool (ranking).** Gold je v rerank poolu (oba kanály),
  ale po Phase‑3 #150. Top‑10 ovládá e‑mail „RE_ NDS - FERI závazné termíny do SoD
  monolit.eml" a ostatní SoD dokumenty → checklist‑dotaz míří na samotnou smlouvu,
  ale retrieval body dává příbuzným dokumentům.

## nds-adv-01 — „jaký harmonogram platí pro monolit?" (ADVERSARIAL)

- **Gold existuje v indexu: ANO** — tentýž `documents#1938` jako nds-doc-05
  (`..._R3_akt_4.08.2026`, nejnovější datum v rodině; 14 chunků).
- **Relevantní chunky: 14** (v dokumentu); do RRF poolu **3** chunky.
- **Nejlepší pozice** (QA mode):
  - FTS/BM25: **204**
  - vector: **mimo pool** (není v top‑600)
  - RRF: **400** (rrf_score ≈ 0.003802)
- Po Phase‑3: RRF 400 > `rerank_k=300` → gold do rerank poolu nedošel (`[]`).
- Miss napříč všemi násobiteli.
- **Kde vzniká chyba: retrieval pool.** Gold (4.08.2026) je BM25‑only #204, vector
  mimo pool; starší revize (01.04.2026 #3, 02.03.2026, 14.8.24, 15.10.24, akt.pdf #6)
  přehluší nejnovější. ADVERSARIAL kontrakt (nesmí se opřít o starou revizi z `old/`)
  je proto nesplnitelný, dokud gold nedorazí do poolu — chybí recency/revision signál.

---

## Doporučení (souhrn)

1. **Zvětšit rerank pool pro dokument‑mode** (`RERANK_POOL_SIZE=80` → např. 250+):
   nds-doc-05 gold byl na RRF #219 a pro QA případy platí jiné okno (300). Legacy
   truncace před Phase‑3 zahazuje reálné goldy, které oba kanály našly jen slabě.
2. **Posílit vektorový channel pro nízko‑textové dokumenty** (harmonogramy, výkresy):
   u doc-05/status-03/adv-01 je gold chunk čistě BM25‑only hit; vector ho vůbec
   nenajde. Zvážit query expansion o revizní/kódové termíny (`HMG`, `D.1.2.07`, datum).
3. **Revizní rodiny SoD/HMG:** 5 dokumentů sdílí jeden gold needle; síla goldu je
   rozmělněná (qa-07/08/cm-01). Zvážit family‑dedup nebo rollup do jednoho
   kandidáta a recency/revision‑ranking pro „aktuální"/„platný".
4. **Filename/kódové matchování pro lookup dotazy** (nds-status-03 `D.1.2.07`,
   nds-doc-05/adv-01 `_R3_akt_4.08.2026`): přesná shoda v názvu dokumentu má vyšší
   důkazní sílu než obecná sémantika PDF výkresu.
5. **Gold needle kvalita:** pro SoD rodinu uvažovat přesnější needle (celá cesta
   `36_monolit_FERI_NOT251110/final/...`), aby byl gold jednoznačný; poznámky case
   navíc upozorňují, že fakt pro qa-07 pochází z nepodepsané verze — revidovat gold.

## Evidence / jak si fakta ověřit (reprodukce 2026‑08‑24)

- Index: `production_environment()` z `benchmark/environment.py`; existence dokumentů
  a počty chunků přes `SELECT ... FROM documents JOIN chunks ...` (viz výše uvedené id).
  Read‑only — index se nemodifikoval. Ověřeno `index_identity()`:
  `doc_count=6380`, `chunk_count=161066`,
  `index_fingerprint=665de31d8b38ae00a07578c7f15f8ec59e3f479fb8ec0dbe0ef30cf574f22a96`
  — identický s hodnotou v hlavičce reportu.
- Sweep artefakt: `benchmark/runs/lhh_semantic_rerank_sweep.json` → `cases[*].variants["0.0"]`
  (`expected_source_rank=None`, `top_rrf` bez gold). Reprodukce: živý běh
  `run_pipeline_trace(..., candidate_strategy="legacy")` s `SEMANTIC_RERANK_MULTIPLIER=0.0`
  vrátil top‑20 RRF **20/20 shodných path** s uloženým `top_rrf` pro všech 6 případů
  (index se od běhu sweeplu nezměnil). Ranky kanálů byly deterministické napříč
  3 opakovanými běhy (FTS/vector/RRF identické každý běh).
- Ranky kanálů: `benchmark.pipeline_trace.run_pipeline_trace(..., candidate_strategy="legacy")`
  → `fusion_candidates` (`bm25_rank`/`vector_rank`/`rank`), `reranked`, `final_results`.
  FTS/vector/RRF ranky zde uvedené jsou **1‑bazové** (trace ukládá 0‑bazové
  `enumerate` indexy; +1). `rrf_score` je RRF fúzní skóre `Σ 1/(60+rank)` per channel.
- Zápis tohoto běhu: jediný upravený soubor = tento report (`git status`/`git diff`
  potvrzují žádnou změnu produkčního kódu a žádný commit); produkční index nezměněn.
