# Stage C scorecard (2026-12-31)

## Retrieval (Qdrant v2: 10M chunks, bge-m3 CLS 1024d, BQ always_ram + rescore os=3, HNSW RAM)

- Rare-entity in-corpus set (n=53, FTS df<=8): **hit@1 67.9% · hit@5 83.0% · answer-in-top1 73.6%** (BM25 lex hit@1 67.9%, dense-only 1.9%; 6.9s/53 queries = ~130ms/q)
- Generic-entity in-corpus set (n=100): hit@5 0-6% (dense-only 0%) -> query ambiguity/lexical need; fallback hybrid
- DocQA dev200 (wiki docs not in 10M corpus): hit@5 overlap>=0.7 = 2.5% -> corpus mismatch (expected)

## Reader / ELIZA (53 in-corpus queries)

| run | context | raw answer_ok | raw cite_ok | raw joint | verified joint | ELIZA accepted |
|---|---|---|---|---|---|---|
| 2.4B v9 (`sft_2p4b_cantool_v9`) | hybrid top-1 | 4/53 (7.5%) | 17/53 (32.1%) | 2/53 (3.8%) | 3/53 (5.7%) | 17/53 |
| 2.4B rag v3 | hybrid top-1 | 6/53 (11.3%) | 20/53 (37.7%) | 2/53 (3.8%) | 4/53 (7.5%) | 20/53 |
| **2.4B reader v10** (`sft_2p4b_reader_v10`) | **hybrid top-1** | 6/53 (11.3%) | **48/53 (90.6%)** | **6/53 (11.3%)** | **5/53 (9.4%)** | **45/53** |
| 2.4B v9 | oracle gold chunk | 6/53 | 20/53 | 3/53 (5.7%) | 4/53 (7.5%) | 20/53 |
| 2.4B rag v3 | oracle gold chunk | 8/53 | 23/53 | 3/53 (5.7%) | 5/53 (9.4%) | 23/53 |
| **2.4B reader v10** | **oracle gold chunk** | 7/53 (13.2%) | **50/53 (94.4%)** | **7/53 (13.2%)** | **6/53 (11.3%)** | **47/53** |

Napomena: 'answer_ok' je strog exact substring gold recenice; pitanje 'Sta se prema tekstu navodi o pojmu X?' je viseznacno pa model cesto izvuce drugu validnu recenicu iz istog chunka (grounded). ELIZA acceptance (overlap>=0.5) je bolji pokazatelj groundinga.

## Best model (chat/agent, heldout 360)

| model | run | heldout micro/macro | TOOL | grounded |
|---|---|---|---|---|
| 2.4B v9 | canonical-tool SFT | **52.2 / 53.8** | **12/20 (60%)** | 255/300 85.0/90.9 |
| 2.4B v3 | distil v3 | 51.9 / 50.2 | 5/20 | 255/300 85.0/90.9 |
| 1.2B v4 | +q4_chat2k | 55.6 / 57.5 | 9/20 (45%) | 176/300 58.7/45.8 |

## Artefakti
- retrieval: `/root/work/stage_c/incorpus_retrieval_v5_hybrid.jsonl`, `/root/work/rag_massive/bhs_fts5.db` (FTS5 10M)
- e2e: `/root/work/stage_c/incorpus_results_v5_v10_summary.json`, `/root/work/stage_c/oracle_results_v10.json`
- ELIZA: `/root/work/stage_c/agents/eliza_pkg/eliza_box/` (fuzzy cite repair, 17/17 tests)
- gama-lite: `/root/work/gama-lite/` (24/24 tests)

## Additional grounded/F1 metrics (e2e hybrid top-1, n=53)
- v9 e2e: mean F1 0.146, F1>=0.5: 5/53, ELIZA accepted 32/53, verified exact joint 3/53
- ragv3 e2e: mean F1 0.158, F1>=0.5: 7/53, ELIZA accepted 32/53, verified exact joint 4/53
- reader v10 e2e: cite 48/53 (90.6%), ELIZA accepted 46/53, strict exact joint 5/53 (gold sentence ambiguous; model extracts other valid sentence from same chunk)
